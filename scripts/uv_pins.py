#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = ["pyyaml>=6.0.4"]
# ///
"""Verify and refresh pinned upstream ``uv`` release digests in ``uv_pins.json``."""

import argparse
import hashlib
import http.client
import json
import math
import os
import re
import stat
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Protocol, Self, cast

import yaml

DEFAULT_PINS_PATH: Final[Path] = Path("src/containerspec/uv_pins.json")
_MISE_PIN_PATH: Final[Path] = Path("mise.toml")
_WORKFLOW_DIR: Final[Path] = Path(".github/workflows")
_WORKFLOW_SUFFIXES: Final[frozenset[str]] = frozenset({".yml", ".yaml"})
_SETUP_UV_ACTION: Final[str] = "astral-sh/setup-uv"
UV_TARGETS: Final[tuple[str, ...]] = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 30
DEFAULT_MIN_RELEASE_AGE_HOURS: Final[float] = 72.0
_MAX_FUTURE_CLOCK_SKEW: Final[timedelta] = timedelta(minutes=5)
_STREAM_CHUNK_BYTES: Final[int] = 65_536
_MAX_HTTP_BODY_BYTES: Final[int] = 10 * 1024 * 1024
_USER_AGENT: Final[str] = "containerspec-uv-pins"
_GHCR_AUTH_URL: Final[str] = (
    "https://ghcr.io/token?service=ghcr.io&scope=repository:astral-sh/uv:pull"
)
_INDEX_MEDIA_TYPES: Final[frozenset[str]] = frozenset(
    {
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    }
)
MANIFEST_ACCEPT: Final[str] = ", ".join(sorted(_INDEX_MEDIA_TYPES))
_REQUIRED_PLATFORMS: Final[frozenset[tuple[str, str]]] = frozenset(
    {("linux", "amd64"), ("linux", "arm64")}
)
_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<major>[0-9]+)\.(?P<minor>[0-9]+)\.(?P<patch>[0-9]+)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[0-9a-f]{64}$")
_PIN_JSON_KEYS: Final[frozenset[str]] = frozenset({"version", "image_digest", "tarball_sha256"})

type _SemVerKey = tuple[int, int, int, bool, tuple[tuple[int, int, str], ...]]


class PinError(RuntimeError):
    """Raised when reading, resolving, validating, or updating uv pins fails."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UvPins:
    version: str
    image_digest: str
    tarball_sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class UvRelease:
    version: str
    published_at: datetime


class _HTTPResponse(Protocol):
    headers: Mapping[str, str]

    def read(self, amt: int | None = None) -> bytes: ...
    def __enter__(self) -> Self: ...
    def __exit__(self, *exc: object) -> object: ...


def _semver_key(version: str) -> _SemVerKey:
    match = _VERSION_RE.fullmatch(version)
    if match is None:
        raise PinError(f"Invalid uv version format: {version!r}")
    raw_pre = match.group("pre")
    pre = (
        ()
        if raw_pre is None
        else tuple(
            (0, int(part), "") if part.isascii() and part.isdigit() else (1, 0, part)
            for part in raw_pre.split(".")
        )
    )
    return (
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        raw_pre is None,
        pre,
    )


def _validate_version(version: str) -> str:
    if not _VERSION_RE.fullmatch(version):
        raise PinError(f"Invalid uv version format: {version!r}")
    return version


def _validate_digest(digest: str, *, label: str) -> str:
    if not _DIGEST_RE.fullmatch(digest):
        raise PinError(f"Invalid SHA-256 digest for {label}: {digest!r}")
    return digest


def _validate_sha256_hex(value: str, *, label: str) -> str:
    if not _SHA256_HEX_RE.fullmatch(value):
        raise PinError(f"Invalid SHA-256 hex digest for {label}: {value!r}")
    return value


def validate_pins(pins: UvPins) -> UvPins:
    _validate_version(pins.version)
    _validate_digest(pins.image_digest, label="image_digest")
    expected, actual = set(UV_TARGETS), set(pins.tarball_sha256)
    if actual != expected:
        raise PinError(
            f"tarball_sha256 targets mismatch: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )
    for target in UV_TARGETS:
        _validate_sha256_hex(pins.tarball_sha256[target], label=f"tarball_sha256[{target!r}]")
    return pins


def _as_dict(value: object, *, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PinError(f"Expected JSON object from {context}")
    raw = cast("dict[object, object]", value)
    if any(not isinstance(k, str) for k in raw):
        raise PinError(f"Expected string keys from {context}")
    return cast("dict[str, object]", raw)


def _as_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise PinError(f"Expected JSON array from {context}")
    return cast("list[object]", value)


def _parse_json_object(body: bytes, *, context: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PinError(f"Invalid JSON from {context}: {exc}") from exc
    return _as_dict(parsed, context=context)


def read_committed_pins(path: Path) -> UvPins:
    """Read and validate committed ``uv`` pins from ``uv_pins.json``."""
    try:
        doc = _parse_json_object(path.read_bytes(), context=str(path))
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc
    if frozenset(doc) != _PIN_JSON_KEYS:
        raise PinError(
            f"{path} schema mismatch: missing={sorted(_PIN_JSON_KEYS - doc.keys())}, "
            f"extra={sorted(doc.keys() - _PIN_JSON_KEYS)}"
        )
    version, image_digest = doc["version"], doc["image_digest"]
    if not isinstance(version, str) or not isinstance(image_digest, str):
        raise PinError(f"{path} fields 'version' and 'image_digest' must be strings")
    raw_tarballs = _as_dict(doc["tarball_sha256"], context=f"{path} 'tarball_sha256'")
    tarball_sha256: dict[str, str] = {}
    for target, digest in raw_tarballs.items():
        if not isinstance(digest, str):
            raise PinError(f"{path} field 'tarball_sha256[{target!r}]' must be a string")
        tarball_sha256[target] = digest
    return validate_pins(
        UvPins(version=version, image_digest=image_digest, tarball_sha256=tarball_sha256)
    )


def write_committed_pins(path: Path, target: UvPins) -> bool:
    """Atomically write ``target`` to ``path``. Return ``True`` if file bytes changed."""
    validate_pins(target)
    payload = {
        "version": target.version,
        "image_digest": target.image_digest,
        "tarball_sha256": {t: target.tarball_sha256[t] for t in UV_TARGETS},
    }
    rendered = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    try:
        if path.exists() and path.read_bytes() == rendered:
            return False
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".uv-pins-", suffix=".tmp", delete=False
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(rendered)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise PinError(f"Unable to write {path}: {exc}") from exc
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return True


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc


def _read_mise_pins(path: Path) -> list[tuple[Path, str, str]]:
    try:
        doc = tomllib.loads(_read_text(path))
    except tomllib.TOMLDecodeError as exc:
        raise PinError(f"Invalid TOML in {path}: {exc}") from exc
    tools = doc.get("tools")
    pinned: object = cast("dict[str, object]", tools).get("uv") if isinstance(tools, dict) else None
    if not isinstance(pinned, str) or not pinned.strip():
        raise PinError(f"{path} does not pin [tools].uv as a non-empty string")
    return [(path, "[tools].uv", pinned)]


def _read_workflow_pins(path: Path) -> list[tuple[Path, str, str]]:
    try:
        loaded: object = yaml.safe_load(_read_text(path))
    except yaml.YAMLError as exc:
        raise PinError(f"Invalid YAML in {path}: {exc}") from exc
    if loaded is None:
        return []
    if not isinstance(loaded, dict):
        raise PinError(f"Expected YAML mapping in {path}")
    raw_jobs = cast("dict[object, object]", loaded).get("jobs")
    if raw_jobs is None:
        return []
    if not isinstance(raw_jobs, dict):
        raise PinError(f"Expected mapping for 'jobs' in {path}")

    pins: list[tuple[Path, str, str]] = []
    for job_id, raw_job in cast("dict[object, object]", raw_jobs).items():
        if not isinstance(raw_job, dict):
            raise PinError(f"Expected mapping for jobs.{job_id} in {path}")
        raw_steps = cast("dict[object, object]", raw_job).get("steps")
        if raw_steps is None:
            continue
        for idx, raw_step in enumerate(
            _as_list(raw_steps, context=f"{path} jobs.{job_id}.steps"), 1
        ):
            if not isinstance(raw_step, dict):
                raise PinError(f"Expected mapping for jobs.{job_id}.steps[{idx}] in {path}")
            step = cast("dict[object, object]", raw_step)
            uses = step.get("uses")
            if not isinstance(uses, str) or (
                uses != _SETUP_UV_ACTION and not uses.startswith(f"{_SETUP_UV_ACTION}@")
            ):
                continue
            with_raw = step.get("with")
            if not isinstance(with_raw, dict):
                raise PinError(
                    f"{path}: jobs.{job_id}.steps[{idx}] uses {_SETUP_UV_ACTION} "
                    "without a 'with.version' pin"
                )
            version = cast("dict[object, object]", with_raw).get("version")
            if not isinstance(version, str) or not version.strip():
                raise PinError(
                    f"{path}: jobs.{job_id}.steps[{idx}] uses {_SETUP_UV_ACTION} "
                    "without a string 'with.version' pin"
                )
            pins.append((path, f"jobs.{job_id}.steps[{idx}].with.version", version))
    return pins


def check_companion_pins(
    paths: tuple[Path, ...], *, pins_file: Path, expected_version: str
) -> list[str]:
    """Verify companion ``uv`` version pins in ``mise.toml`` and GitHub workflows."""
    mismatches: list[str] = []
    for path in paths:
        entries = (
            _read_workflow_pins(path)
            if path.suffix in _WORKFLOW_SUFFIXES
            else _read_mise_pins(path)
        )
        for pin_path, location, value in entries:
            if value != expected_version:
                mismatches.append(
                    f"{pin_path}: {location}={value!r} does not match "
                    f"{pins_file} version={expected_version!r}"
                )
    return mismatches


def _open_https(
    url: str, *, headers: dict[str, str] | None = None, timeout: int = REQUEST_TIMEOUT_SECONDS
) -> _HTTPResponse:
    if not url.startswith("https://"):
        raise PinError(f"Refusing non-HTTPS URL: {url!r}")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, **(headers or {})})  # noqa: S310  # scheme verified https:// above
    resp: _HTTPResponse = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310  # scheme verified https:// above
    return resp


def _http_get(
    url: str, *, headers: dict[str, str] | None = None, timeout: int = REQUEST_TIMEOUT_SECONDS
) -> tuple[bytes, dict[str, str]]:
    try:
        with _open_https(url, headers=headers, timeout=timeout) as resp:
            chunks: list[bytes] = []
            total = 0
            while chunk := resp.read(_STREAM_CHUNK_BYTES):
                total += len(chunk)
                if total > _MAX_HTTP_BODY_BYTES:
                    raise PinError(
                        f"Response body from {url} exceeded {_MAX_HTTP_BODY_BYTES} bytes limit"
                    )
                chunks.append(chunk)
            return b"".join(chunks), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise PinError(f"Network error fetching {url}: {exc}") from exc


def _stream_sha256(url: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    hasher = hashlib.sha256()
    try:
        with _open_https(url, timeout=timeout) as resp:
            while chunk := resp.read(_STREAM_CHUNK_BYTES):
                hasher.update(chunk)
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise PinError(f"Network error downloading {url}: {exc}") from exc
    return hasher.hexdigest()


def _github_headers(token: str | None) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_ghcr_digest(version: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    """Resolve and verify the GHCR multi-arch manifest index digest for ``uv:{version}``."""
    _validate_version(version)
    auth_body, _ = _http_get(_GHCR_AUTH_URL, timeout=timeout)
    bearer = _parse_json_object(auth_body, context=_GHCR_AUTH_URL).get("token")
    if not isinstance(bearer, str) or not bearer:
        raise PinError("GHCR token endpoint returned no bearer token")

    url = f"https://ghcr.io/v2/astral-sh/uv/manifests/{version}"
    body, headers = _http_get(
        url,
        headers={"Accept": MANIFEST_ACCEPT, "Authorization": f"Bearer {bearer}"},
        timeout=timeout,
    )
    raw_header = (headers.get("docker-content-digest") or "").strip()
    if not raw_header:
        raise PinError(f"GHCR response for {url} missing Docker-Content-Digest header")
    header_digest = _validate_digest(raw_header, label="Docker-Content-Digest header")
    computed = _validate_digest(f"sha256:{hashlib.sha256(body).hexdigest()}", label="GHCR body")
    if header_digest != computed:
        raise PinError(
            f"GHCR Docker-Content-Digest disagrees with body: header={header_digest} computed={computed}"
        )

    doc = _parse_json_object(body, context=url)
    schema = doc.get("schemaVersion")
    if type(schema) is not int or schema != 2:
        raise PinError(f"GHCR manifest for {version} has unsupported schemaVersion: {schema!r}")
    if "mediaType" in doc:
        raw_media = doc["mediaType"]
        if not isinstance(raw_media, str):
            raise PinError(f"GHCR manifest for {version} has non-string mediaType")
        media_type = raw_media.strip().lower()
    else:
        media_type = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in _INDEX_MEDIA_TYPES:
        raise PinError(
            f"GHCR manifest for {version} is not a multi-arch image index ({media_type!r})"
        )

    manifests = _as_list(doc.get("manifests"), context=f"{url} 'manifests'")
    if not manifests:
        raise PinError(f"GHCR manifest index for {version} has an empty 'manifests' list")

    found: set[tuple[str, str]] = set()
    for idx, raw_desc in enumerate(manifests):
        desc = _as_dict(raw_desc, context=f"{url} manifests[{idx}]")
        ann = desc.get("annotations")
        if (
            ann is not None
            and _as_dict(ann, context="annotations").get("vnd.docker.reference.type")
            == "attestation-manifest"
        ):
            continue
        raw_plat = desc.get("platform")
        if raw_plat is None:
            continue
        plat = _as_dict(raw_plat, context=f"{url} manifests[{idx}].platform")
        os_name, arch = plat.get("os"), plat.get("architecture")
        if not isinstance(os_name, str) or not isinstance(arch, str):
            raise PinError(f"GHCR manifest descriptor[{idx}] for {version} has invalid platform")
        if os_name == "unknown" or arch == "unknown":
            continue
        raw_digest = desc.get("digest")
        if not isinstance(raw_digest, str):
            raise PinError(f"GHCR manifest descriptor[{idx}] ({os_name}/{arch}) missing digest")
        _validate_digest(raw_digest.strip(), label=f"GHCR descriptor ({os_name}/{arch})")
        found.add((os_name, arch))

    missing = sorted(_REQUIRED_PLATFORMS - found)
    if missing:
        raise PinError(
            f"GHCR manifest index for {version} missing platform(s): "
            + ", ".join(f"{o}/{a}" for o, a in missing)
        )
    return computed


def fetch_release_asset_digests(
    version: str, *, github_token: str | None = None, timeout: int = REQUEST_TIMEOUT_SECONDS
) -> dict[str, str]:
    _validate_version(version)
    url = f"https://api.github.com/repos/astral-sh/uv/releases/tags/{version}"
    body, _ = _http_get(url, headers=_github_headers(github_token), timeout=timeout)
    assets = _as_list(_parse_json_object(body, context=url).get("assets"), context="release assets")
    asset_to_target = {f"uv-{t}.tar.gz": t for t in UV_TARGETS}
    digests: dict[str, str] = {}
    for idx, raw in enumerate(assets):
        asset = _as_dict(raw, context=f"assets[{idx}]")
        name = asset.get("name")
        if not isinstance(name, str) or name not in asset_to_target:
            continue
        raw_digest = asset.get("digest")
        if raw_digest is None:
            continue
        if not isinstance(raw_digest, str) or not raw_digest.strip():
            raise PinError(f"Malformed GitHub API digest for {name}: {raw_digest!r}")
        validated = _validate_digest(raw_digest.strip(), label=f"GitHub API digest for {name}")
        digests[asset_to_target[name]] = validated.removeprefix("sha256:")
    return digests


def fetch_tarball_sha256(
    version: str, target: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS
) -> str:
    _validate_version(version)
    filename = f"uv-{target}.tar.gz"
    url = f"https://github.com/astral-sh/uv/releases/download/{version}/{filename}.sha256"
    body, _ = _http_get(url, timeout=timeout)
    try:
        parts = body.decode("utf-8").strip().split()
    except UnicodeDecodeError as exc:
        raise PinError(f"Non-UTF-8 checksum file at {url}") from exc
    if not parts:
        raise PinError(f"Empty checksum file at {url}")
    digest_hex = _validate_sha256_hex(parts[0].lower(), label=f"{filename}.sha256")
    if len(parts) >= 2 and Path(parts[1].lstrip("*")).name != filename:
        raise PinError(f"Checksum file {url} references unexpected filename {parts[1]!r}")
    return digest_hex


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _fmt_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def fetch_release(
    version: str | None = None,
    *,
    github_token: str | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    now: datetime | None = None,
) -> UvRelease:
    url = (
        f"https://api.github.com/repos/astral-sh/uv/releases/tags/{_validate_version(version)}"
        if version is not None
        else "https://api.github.com/repos/astral-sh/uv/releases/latest"
    )
    body, _ = _http_get(url, headers=_github_headers(github_token), timeout=timeout)
    payload = _parse_json_object(body, context=url)
    tag = payload.get("tag_name")
    if not isinstance(tag, str) or not tag.strip():
        raise PinError(f"GitHub release response from {url} missing 'tag_name'")
    parsed_ver = _validate_version(tag.strip().lstrip("v"))
    if version is not None and parsed_ver != version:
        raise PinError(f"GitHub release returned tag_name {parsed_ver!r} (expected {version!r})")
    raw_pub = payload.get("published_at")
    if not isinstance(raw_pub, str) or not raw_pub.strip():
        raise PinError(f"GitHub release response from {url} missing 'published_at'")
    try:
        pub = datetime.fromisoformat(raw_pub.strip())
    except ValueError as exc:
        raise PinError(f"Malformed 'published_at' from {url}: {raw_pub!r}") from exc
    if pub.tzinfo is None or pub.utcoffset() is None:
        raise PinError(f"GitHub release 'published_at' from {url} must include a timezone")
    published_at = pub.astimezone(UTC)
    ref_now = (now or _utc_now()).astimezone(UTC)
    if published_at > ref_now + _MAX_FUTURE_CLOCK_SKEW:
        raise PinError(f"GitHub release 'published_at' is in the future: {_fmt_utc(published_at)}")
    return UvRelease(version=parsed_ver, published_at=published_at)


def resolve_upstream_pins(
    version: str,
    *,
    github_token: str | None = None,
    verify_tarballs: bool = False,
    allow_missing_api_digests: bool = False,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> tuple[UvPins, frozenset[str]]:
    _validate_version(version)
    image_digest = fetch_ghcr_digest(version, timeout=timeout)
    api_digests = fetch_release_asset_digests(version, github_token=github_token, timeout=timeout)
    missing_api = [t for t in UV_TARGETS if t not in api_digests]
    if missing_api and not allow_missing_api_digests:
        raise PinError(
            f"GitHub Releases API omitted asset digests for uv {version}: {', '.join(missing_api)}. "
            "Re-run with --allow-missing-api-digests to fall back to .sha256 files."
        )
    sha256_map: dict[str, str] = {}
    for target in UV_TARGETS:
        file_digest = fetch_tarball_sha256(version, target, timeout=timeout)
        api_digest = api_digests.get(target)
        if api_digest is not None and api_digest != file_digest:
            raise PinError(
                f"GitHub API digest disagrees with .sha256 for {target}: "
                f"api={api_digest} file={file_digest}"
            )
        if verify_tarballs:
            url = f"https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
            actual = _stream_sha256(url, timeout=timeout)
            if actual != file_digest:
                raise PinError(
                    f"Tarball SHA-256 mismatch for {target}: expected={file_digest} actual={actual}"
                )
        sha256_map[target] = file_digest
    pins = validate_pins(
        UvPins(version=version, image_digest=image_digest, tarball_sha256=sha256_map)
    )
    return pins, frozenset(api_digests)


def compare_pins(committed: UvPins, upstream: UvPins) -> list[str]:
    mismatches: list[str] = []
    if committed.version != upstream.version:
        mismatches.append(f"version: committed={committed.version} upstream={upstream.version}")
    if committed.image_digest != upstream.image_digest:
        mismatches.append(
            f"image_digest: committed={committed.image_digest} upstream={upstream.image_digest}"
        )
    for t in UV_TARGETS:
        if committed.tarball_sha256[t] != upstream.tarball_sha256[t]:
            mismatches.append(
                f"tarball_sha256[{t!r}]: committed={committed.tarball_sha256[t]} "
                f"upstream={upstream.tarball_sha256[t]}"
            )
    return mismatches


def _discover_companions(root: Path) -> tuple[Path, ...]:
    wf_dir = root / _WORKFLOW_DIR
    workflows = (
        sorted(
            (p for p in wf_dir.iterdir() if p.suffix in _WORKFLOW_SUFFIXES and p.is_file()),
            key=lambda p: p.name,
        )
        if wf_dir.is_dir()
        else []
    )
    return (root / _MISE_PIN_PATH, *workflows)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify or refresh upstream uv digests in src/containerspec/uv_pins.json."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify committed pins (default).")
    mode.add_argument("--update", action="store_true", help="Resolve and rewrite uv_pins.json.")
    parser.add_argument("--check-latest", action="store_true", help="Fail on eligible newer uv.")
    parser.add_argument("--version", help="Target uv version for --update.")
    parser.add_argument(
        "--min-age-hours",
        type=float,
        default=DEFAULT_MIN_RELEASE_AGE_HOURS,
        help=f"Minimum release age in hours (default: {DEFAULT_MIN_RELEASE_AGE_HOURS:g}).",
    )
    parser.add_argument(
        "--allow-recent-release", action="store_true", help="Allow adopting release in cooldown."
    )
    parser.add_argument(
        "--verify-tarballs", action="store_true", help="Stream and hash each release .tar.gz."
    )
    parser.add_argument(
        "--allow-missing-api-digests", action="store_true", help="Allow missing GitHub API digests."
    )
    parser.add_argument("--pins", type=Path, default=None, help="Path to uv_pins.json.")
    parser.add_argument("--root", type=Path, default=None, help="Repository root directory.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(argv)
    update, check_latest = bool(ns.update), bool(ns.check_latest)
    version = ns.version if isinstance(ns.version, str) else None
    allow_recent, min_age = bool(ns.allow_recent_release), float(ns.min_age_hours)
    if update and check_latest:
        parser.error("--check-latest cannot be combined with --update")
    if not update and (version is not None or allow_recent):
        parser.error("--version and --allow-recent-release require --update")
    if not math.isfinite(min_age) or min_age < 0:
        parser.error("--min-age-hours must be a finite non-negative number")
    try:
        timedelta(hours=min_age)
    except OverflowError:
        parser.error("--min-age-hours value is too large")

    pins_arg = ns.pins if isinstance(ns.pins, Path) else None
    root_arg = ns.root if isinstance(ns.root, Path) else None
    if root_arg is None and pins_arg is not None:
        pins_file, companions = pins_arg, ()
    else:
        repo_root = root_arg if root_arg is not None else Path()
        pins_file = pins_arg if pins_arg is not None else repo_root / DEFAULT_PINS_PATH
        companions = _discover_companions(repo_root)
    token = os.environ.get("GITHUB_TOKEN") or None

    try:
        committed = read_committed_pins(pins_file)
        if update:
            now = _utc_now()
            release = fetch_release(version, github_token=token, now=now)
            if (
                version is None
                and release.version != committed.version
                and _semver_key(release.version) <= _semver_key(committed.version)
            ):
                raise PinError(
                    f"Refusing to downgrade uv from {committed.version} to {release.version}. "
                    f"Pass --update --version {release.version} explicitly."
                )
            eligible_at = release.published_at + timedelta(hours=min_age)
            if release.version != committed.version and min_age > 0 and now < eligible_at:
                if not allow_recent:
                    raise PinError(
                        f"Refusing to pin uv {release.version}: younger than {min_age:g}h cooldown "
                        f"(published {_fmt_utc(release.published_at)}; eligible {_fmt_utc(eligible_at)})."
                    )
                print(
                    f"WARNING: uv {release.version} is in cooldown (eligible {_fmt_utc(eligible_at)}); "
                    "proceeding due to --allow-recent-release.",
                    file=sys.stderr,
                )
            upstream, api_verified = resolve_upstream_pins(
                release.version,
                github_token=token,
                verify_tarballs=bool(ns.verify_tarballs),
                allow_missing_api_digests=bool(ns.allow_missing_api_digests),
            )
            if sha256_only := [t for t in UV_TARGETS if t not in api_verified]:
                print(
                    f"WARNING: GitHub API omitted digests; .sha256 only for: {', '.join(sha256_only)}",
                    file=sys.stderr,
                )
            if write_committed_pins(pins_file, upstream):
                print(f"Updated {pins_file} to uv {upstream.version} ({upstream.image_digest})")
                print("Reminder: review golden fixtures (tests/test_hash.py, tests/golden/*.txt).")
            else:
                print(f"{pins_file} is already up to date with uv {upstream.version}")
            if companions and (
                drifting := check_companion_pins(
                    companions, pins_file=pins_file, expected_version=upstream.version
                )
            ):
                print(f"Companion files needing uv version bump to {upstream.version}:")
                for line in drifting:
                    print(f"  - {line}")
            return 0

        if companion_mismatches := check_companion_pins(
            companions, pins_file=pins_file, expected_version=committed.version
        ):
            print(
                f"uv version pins disagree with {pins_file} version {committed.version}:",
                file=sys.stderr,
            )
            for line in companion_mismatches:
                print(f"  - {line}", file=sys.stderr)
            return 1

        upstream, api_verified = resolve_upstream_pins(
            committed.version,
            github_token=token,
            verify_tarballs=bool(ns.verify_tarballs),
            allow_missing_api_digests=bool(ns.allow_missing_api_digests),
        )
        sha256_only = [t for t in UV_TARGETS if t not in api_verified]
        if sha256_only:
            print(
                f"WARNING: GitHub API omitted digests; .sha256 only for: {', '.join(sha256_only)}",
                file=sys.stderr,
            )
        if mismatches := compare_pins(committed, upstream):
            print(f"uv pin verification failed for uv {committed.version}:", file=sys.stderr)
            for line in mismatches:
                print(f"  - {line}", file=sys.stderr)
            return 1

        latest_note: str | None = None
        if check_latest:
            now = _utc_now()
            latest = fetch_release(github_token=token, now=now)
            if latest.version != committed.version:
                if _semver_key(latest.version) <= _semver_key(committed.version):
                    latest_note = (
                        f"INFO: committed uv {committed.version} is already ahead of "
                        f"latest stable {latest.version}."
                    )
                else:
                    eligible_at = latest.published_at + timedelta(hours=min_age)
                    if min_age > 0 and now < eligible_at:
                        latest_note = (
                            f"Note: newer uv {latest.version} is in cooldown "
                            f"(published {_fmt_utc(latest.published_at)}; "
                            f"eligible {_fmt_utc(eligible_at)})."
                        )
                    else:
                        print(
                            f"A newer uv release is available: committed={committed.version}, "
                            f"latest={latest.version}. Run `uv run scripts/uv_pins.py --update`.",
                            file=sys.stderr,
                        )
                        return 1

        details = ["tarballs verified"] if ns.verify_tarballs else []
        api_summary = f"GitHub Releases API cross-checked: {len(api_verified)}/{len(UV_TARGETS)}"
        if sha256_only:
            api_summary += f"; .sha256 only for: {', '.join(sha256_only)}"
        details.append(api_summary)
        print(
            f"OK: uv {committed.version} image digest and all {len(UV_TARGETS)} tarball checksums "
            f"match upstream ({'; '.join(details)})."
        )
        if latest_note:
            print(latest_note)
        return 0
    except PinError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
