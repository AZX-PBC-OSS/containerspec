#!/usr/bin/env python3
"""Verify and refresh pinned upstream ``uv`` release digests in ``renderers.py``.

Uses only the Python 3.12+ standard library so it can run in minimal CI runners
without installing project dependencies. Literal rewrites use stdlib ``ast`` byte
spans rather than a third-party CST library (such as ``libcst`` or ``asttokens``)
to preserve that zero-dependency CI workflow.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import http.client
import json
import math
import os
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final, Protocol, Self, cast

DEFAULT_RENDERERS_PATH: Final[Path] = Path("src/containerspec/renderers.py")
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
MANIFEST_ACCEPT: Final[str] = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json"
)
_REQUIRED_IMAGE_PLATFORMS: Final[frozenset[tuple[str, str]]] = frozenset(
    {
        ("linux", "amd64"),
        ("linux", "arm64"),
    }
)

_VERSION_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?P<major>[0-9]+)\.(?P<minor>[0-9]+)\.(?P<patch>[0-9]+)"
    r"(?:-(?P<pre>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[0-9a-f]{64}$")
_UTF8_BOM: Final[bytes] = b"\xef\xbb\xbf"


class PinError(RuntimeError):
    """Raised when reading, resolving, validating, or updating uv pins fails."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UvPins:
    """Complete set of upstream ``uv`` pins stored in ``renderers.py``."""

    version: str
    image_digest: str
    sha256: dict[str, str]


@dataclass(frozen=True, slots=True)
class UvRelease:
    """Upstream ``uv`` release version and publication timestamp from GitHub Releases."""

    version: str
    published_at: datetime


@dataclass(frozen=True, slots=True)
class ResolvedPins:
    """Resolved upstream pins and which targets were cross-checked via GitHub Releases API."""

    pins: UvPins
    api_verified_targets: frozenset[str]


@dataclass(frozen=True, slots=True, kw_only=True)
class _CliArgs:
    update: bool
    check_latest: bool
    version: str | None
    verify_tarballs: bool
    allow_missing_api_digests: bool
    min_age_hours: float
    allow_recent_release: bool
    renderers: Path


type _PreIdentifier = tuple[int, int, str]


@dataclass(frozen=True, slots=True, order=True)
class _SemVer:
    """SemVer 2.0 precedence key (ignoring ``+build`` metadata)."""

    major: int
    minor: int
    patch: int
    is_final: bool
    prerelease: tuple[_PreIdentifier, ...]


def _parse_semver(version: str) -> _SemVer:
    match = _VERSION_RE.fullmatch(version)
    if match is None:
        raise PinError(f"Invalid uv version format: {version!r}")
    raw_pre = match.group("pre")
    if raw_pre is None:
        prerelease: tuple[_PreIdentifier, ...] = ()
        is_final = True
    else:
        prerelease = tuple(
            (0, int(ident), "") if ident.isascii() and ident.isdigit() else (1, 0, ident)
            for ident in raw_pre.split(".")
        )
        is_final = False
    return _SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        is_final=is_final,
        prerelease=prerelease,
    )


def _is_newer_version(candidate: str, current: str) -> bool:
    """Return ``True`` when ``candidate`` has strictly higher SemVer 2.0 precedence than ``current``."""
    return _parse_semver(candidate) > _parse_semver(current)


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
    """Validate version, GHCR digest, and all four target tarball SHA-256 hashes."""
    _validate_version(pins.version)
    _validate_digest(pins.image_digest, label="UV_IMAGE_DIGEST")
    expected_targets = set(UV_TARGETS)
    actual_targets = set(pins.sha256.keys())
    if actual_targets != expected_targets:
        missing = sorted(expected_targets - actual_targets)
        extra = sorted(actual_targets - expected_targets)
        raise PinError(f"UV_SHA256 targets mismatch: missing={missing}, extra={extra}")
    for target in UV_TARGETS:
        _validate_sha256_hex(pins.sha256[target], label=f"UV_SHA256[{target!r}]")
    return pins


def _line_start_offsets(source_bytes: bytes) -> list[int]:
    has_bom = source_bytes.startswith(_UTF8_BOM)
    starts: list[int] = []
    offset = 0
    for idx, line in enumerate(source_bytes.splitlines(keepends=True)):
        starts.append(offset + (len(_UTF8_BOM) if idx == 0 and has_bom else 0))
        offset += len(line)
    return starts


def _node_byte_span(
    node: ast.AST,
    line_starts: list[int],
    source_length: int,
    *,
    label: str,
    filename: str,
) -> tuple[int, int]:
    lineno = getattr(node, "lineno", None)
    col_offset = getattr(node, "col_offset", None)
    end_lineno = getattr(node, "end_lineno", None)
    end_col_offset = getattr(node, "end_col_offset", None)
    if (
        not isinstance(lineno, int)
        or not isinstance(col_offset, int)
        or not isinstance(end_lineno, int)
        or not isinstance(end_col_offset, int)
    ):
        raise PinError(f"Missing AST span information for {label} in {filename}")
    if lineno < 1 or end_lineno < 1 or lineno > len(line_starts) or end_lineno > len(line_starts):
        raise PinError(f"AST line span out of range for {label} in {filename}")
    start = line_starts[lineno - 1] + col_offset
    end = line_starts[end_lineno - 1] + end_col_offset
    if not (0 <= start < end <= source_length):
        raise PinError(f"Invalid byte span ({start}, {end}) for {label} in {filename}")
    return start, end


def _extract_str_literal(
    node: ast.expr,
    line_starts: list[int],
    source_length: int,
    *,
    label: str,
    filename: str,
) -> tuple[str, tuple[int, int]]:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise PinError(f"{label} in {filename} must be a string literal")
    span = _node_byte_span(node, line_starts, source_length, label=label, filename=filename)
    return node.value, span


def _locate_pin_nodes(
    source_bytes: bytes,
    *,
    filename: str,
) -> tuple[UvPins, dict[str, tuple[int, int]]]:
    try:
        source_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PinError(f"Failed to decode {filename} as UTF-8: {exc}") from exc

    try:
        tree = ast.parse(source_bytes, filename=filename)
    except SyntaxError as exc:
        raise PinError(f"Failed to parse {filename}: {exc}") from exc

    line_starts = _line_start_offsets(source_bytes)
    source_length = len(source_bytes)
    wanted = frozenset({"UV_VERSION", "UV_IMAGE_DIGEST", "UV_SHA256"})
    value_nodes: dict[str, ast.expr] = {}

    for node in tree.body:
        name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.Assign):
            matching = [
                target.id
                for target in node.targets
                if isinstance(target, ast.Name) and target.id in wanted
            ]
            if matching:
                if len(node.targets) != 1:
                    raise PinError(
                        f"{matching[0]} in {filename} must be a single-target assignment"
                    )
                name = matching[0]
                value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in wanted:
                if node.value is None:
                    raise PinError(f"{node.target.id} in {filename} must have an assigned value")
                name = node.target.id
                value_node = node.value

        if name is None or value_node is None:
            continue
        if name in value_nodes:
            raise PinError(f"Duplicate definition of {name} in {filename}")
        value_nodes[name] = value_node

    missing = sorted(wanted - value_nodes.keys())
    if missing:
        raise PinError(f"Missing required constant(s) in {filename}: {', '.join(missing)}")

    spans: dict[str, tuple[int, int]] = {}
    version, spans["UV_VERSION"] = _extract_str_literal(
        value_nodes["UV_VERSION"],
        line_starts,
        source_length,
        label="UV_VERSION",
        filename=filename,
    )
    image_digest, spans["UV_IMAGE_DIGEST"] = _extract_str_literal(
        value_nodes["UV_IMAGE_DIGEST"],
        line_starts,
        source_length,
        label="UV_IMAGE_DIGEST",
        filename=filename,
    )

    sha256_node = value_nodes["UV_SHA256"]
    if not isinstance(sha256_node, ast.Dict):
        raise PinError(f"UV_SHA256 in {filename} must be a dict literal")

    sha256_map: dict[str, str] = {}
    for key_node, val_node in zip(sha256_node.keys, sha256_node.values, strict=True):
        if key_node is None:
            raise PinError(f"UV_SHA256 in {filename} cannot use dict unpacking")
        key_str, _ = _extract_str_literal(
            key_node,
            line_starts,
            source_length,
            label="UV_SHA256 key",
            filename=filename,
        )
        if key_str in sha256_map:
            raise PinError(f"Duplicate key {key_str!r} in UV_SHA256 in {filename}")
        val_str, val_span = _extract_str_literal(
            val_node,
            line_starts,
            source_length,
            label=f"UV_SHA256[{key_str!r}]",
            filename=filename,
        )
        sha256_map[key_str] = val_str
        spans[f"UV_SHA256[{key_str}]"] = val_span

    pins = validate_pins(
        UvPins(
            version=version,
            image_digest=image_digest,
            sha256=sha256_map,
        )
    )
    return pins, spans


def read_committed_pins(path: Path) -> UvPins:
    """Read and validate committed ``uv`` pin constants from ``renderers.py``."""
    try:
        source_bytes = path.read_bytes()
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc
    pins, _ = _locate_pin_nodes(source_bytes, filename=str(path))
    return pins


def _ensure_https(url: str) -> str:
    if not url.startswith("https://"):
        raise PinError(f"Refusing non-HTTPS URL: {url!r}")
    return url


class _HTTPResponse(Protocol):
    headers: Mapping[str, str]

    def read(self, amt: int | None = None) -> bytes: ...

    def __enter__(self) -> Self: ...

    def __exit__(self, *exc: object) -> object: ...


def _open_https(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> _HTTPResponse:
    safe_url = _ensure_https(url)
    req_headers = {"User-Agent": _USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(safe_url, headers=req_headers)  # noqa: S310  # scheme validated as https:// above
    resp: _HTTPResponse = urllib.request.urlopen(req, timeout=timeout)  # noqa: S310  # scheme validated as https:// above
    return resp


def _read_bounded(resp: _HTTPResponse, *, max_bytes: int, url: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = resp.read(_STREAM_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PinError(f"Response body from {url} exceeded {max_bytes} bytes limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> tuple[bytes, dict[str, str]]:
    try:
        with _open_https(url, headers=headers, timeout=timeout) as resp:
            body = _read_bounded(resp, max_bytes=_MAX_HTTP_BODY_BYTES, url=url)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return body, resp_headers
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise PinError(f"Network error fetching {url}: {exc}") from exc


def _stream_sha256(url: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    hasher = hashlib.sha256()
    try:
        with _open_https(url, timeout=timeout) as resp:
            while True:
                chunk = resp.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, OSError) as exc:
        raise PinError(f"Network error downloading {url}: {exc}") from exc
    return hasher.hexdigest()


def _as_object_dict(value: object, *, context: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise PinError(f"Expected JSON object from {context}")
    raw = cast("dict[object, object]", value)
    result: dict[str, object] = {}
    for key, item in raw.items():
        if not isinstance(key, str):
            raise PinError(f"Expected string keys in JSON object from {context}")
        result[key] = item
    return result


def _as_object_list(value: object, *, context: str) -> list[object]:
    if not isinstance(value, list):
        raise PinError(f"Expected JSON array from {context}")
    return list(cast("list[object]", value))


def _parse_json_object(body: bytes, *, context: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PinError(f"Invalid JSON response from {context}: {exc}") from exc
    return _as_object_dict(parsed, context=context)


def _github_api_headers(github_token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    return headers


def fetch_ghcr_digest(version: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    """Resolve and verify the GHCR multi-arch manifest index digest for ``ghcr.io/astral-sh/uv:{version}``."""
    _validate_version(version)
    auth_body, _ = _http_get(_GHCR_AUTH_URL, timeout=timeout)
    auth_doc = _parse_json_object(auth_body, context=_GHCR_AUTH_URL)
    bearer = auth_doc.get("token")
    if not isinstance(bearer, str) or not bearer:
        raise PinError("GHCR token endpoint returned no bearer token")

    manifest_url = f"https://ghcr.io/v2/astral-sh/uv/manifests/{version}"
    manifest_body, headers = _http_get(
        manifest_url,
        headers={
            "Accept": MANIFEST_ACCEPT,
            "Authorization": f"Bearer {bearer}",
        },
        timeout=timeout,
    )

    raw_header_digest = headers.get("docker-content-digest")
    if raw_header_digest is None or not raw_header_digest.strip():
        raise PinError(f"GHCR response for {manifest_url} missing Docker-Content-Digest header")
    normalized_header = _validate_digest(
        raw_header_digest.strip(),
        label="Docker-Content-Digest header",
    )
    computed = _validate_digest(
        f"sha256:{hashlib.sha256(manifest_body).hexdigest()}",
        label="GHCR manifest body",
    )
    if normalized_header != computed:
        raise PinError(
            "GHCR Docker-Content-Digest header disagrees with manifest body SHA-256: "
            f"header={normalized_header} computed={computed}"
        )

    manifest_doc = _parse_json_object(manifest_body, context=manifest_url)

    schema_version = manifest_doc.get("schemaVersion")
    if type(schema_version) is not int or schema_version != 2:
        raise PinError(
            f"GHCR manifest for {version} has unsupported schemaVersion: {schema_version!r}"
        )

    if "mediaType" in manifest_doc:
        raw_media_type = manifest_doc["mediaType"]
        if not isinstance(raw_media_type, str):
            raise PinError(f"GHCR manifest for {version} has non-string mediaType")
        media_type = raw_media_type.strip().lower()
    else:
        raw_content_type = headers.get("content-type", "")
        media_type = raw_content_type.split(";", 1)[0].strip().lower()

    if media_type not in _INDEX_MEDIA_TYPES:
        raise PinError(
            f"GHCR manifest for {version} is not a multi-arch image index (mediaType={media_type!r})"
        )

    raw_manifests = _as_object_list(
        manifest_doc.get("manifests"),
        context=f"{manifest_url} 'manifests'",
    )
    if not raw_manifests:
        raise PinError(f"GHCR manifest index for {version} has an empty 'manifests' list")

    found_platforms: set[tuple[str, str]] = set()
    for idx, raw_desc in enumerate(raw_manifests):
        desc = _as_object_dict(raw_desc, context=f"{manifest_url} manifests[{idx}]")
        raw_annotations = desc.get("annotations")
        if raw_annotations is not None:
            annotations = _as_object_dict(
                raw_annotations,
                context=f"{manifest_url} manifests[{idx}].annotations",
            )
            if annotations.get("vnd.docker.reference.type") == "attestation-manifest":
                continue

        raw_platform = desc.get("platform")
        if raw_platform is None:
            continue
        platform = _as_object_dict(
            raw_platform,
            context=f"{manifest_url} manifests[{idx}].platform",
        )
        os_name = platform.get("os")
        arch = platform.get("architecture")
        if not isinstance(os_name, str) or not isinstance(arch, str):
            raise PinError(
                f"GHCR manifest descriptor[{idx}] for {version} has invalid platform fields"
            )
        if os_name == "unknown" or arch == "unknown":
            continue

        raw_desc_digest = desc.get("digest")
        if not isinstance(raw_desc_digest, str):
            raise PinError(
                f"GHCR manifest descriptor[{idx}] ({os_name}/{arch}) for {version} missing digest"
            )
        _validate_digest(
            raw_desc_digest.strip(),
            label=f"GHCR manifest descriptor ({os_name}/{arch})",
        )
        found_platforms.add((os_name, arch))

    missing_platforms = sorted(_REQUIRED_IMAGE_PLATFORMS - found_platforms)
    if missing_platforms:
        formatted = ", ".join(f"{os_name}/{arch}" for os_name, arch in missing_platforms)
        raise PinError(
            f"GHCR manifest index for {version} missing required platform(s): {formatted}"
        )

    return computed


def fetch_release_asset_digests(
    version: str,
    *,
    github_token: str | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> dict[str, str]:
    """Fetch per-target SHA-256 digests exposed by the GitHub Releases API, if present."""
    _validate_version(version)
    url = f"https://api.github.com/repos/astral-sh/uv/releases/tags/{version}"
    body, _ = _http_get(url, headers=_github_api_headers(github_token), timeout=timeout)
    release = _parse_json_object(body, context=url)
    assets = _as_object_list(release.get("assets"), context=f"GitHub release {version} 'assets'")

    asset_to_target = {f"uv-{target}.tar.gz": target for target in UV_TARGETS}
    digests: dict[str, str] = {}
    for idx, raw_asset in enumerate(assets):
        asset = _as_object_dict(raw_asset, context=f"GitHub release {version} assets[{idx}]")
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
    version: str,
    target: str,
    *,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> str:
    """Fetch and parse a ``.tar.gz.sha256`` checksum file from GitHub Releases."""
    _validate_version(version)
    filename = f"uv-{target}.tar.gz"
    url = f"https://github.com/astral-sh/uv/releases/download/{version}/{filename}.sha256"
    body, _ = _http_get(url, timeout=timeout)
    try:
        text = body.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise PinError(f"Non-UTF-8 checksum file at {url}") from exc
    parts = text.split()
    if not parts:
        raise PinError(f"Empty checksum file at {url}")
    digest_hex = _validate_sha256_hex(parts[0].lower(), label=f"{filename}.sha256")
    if len(parts) >= 2:
        listed_name = parts[1].lstrip("*")
        if Path(listed_name).name != filename:
            raise PinError(
                f"Checksum file {url} references unexpected filename {parts[1]!r} "
                f"(expected {filename!r})"
            )
    return digest_hex


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _format_utc(dt: datetime) -> str:
    return dt.astimezone(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _parse_published_at(
    raw: object,
    *,
    context: str,
    now: datetime | None = None,
) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise PinError(f"GitHub release response from {context} missing valid 'published_at'")
    try:
        parsed = datetime.fromisoformat(raw.strip())
    except ValueError as exc:
        raise PinError(f"Malformed GitHub release 'published_at' from {context}: {raw!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PinError(
            f"GitHub release 'published_at' from {context} must include a timezone: {raw!r}"
        )
    published_at = parsed.astimezone(UTC)
    current_time = (now if now is not None else _utc_now()).astimezone(UTC)
    if published_at > current_time + _MAX_FUTURE_CLOCK_SKEW:
        raise PinError(
            f"GitHub release 'published_at' from {context} is in the future: "
            f"{_format_utc(published_at)}"
        )
    return published_at


def _parse_release(
    payload: dict[str, object],
    *,
    context: str,
    expected_version: str | None = None,
    now: datetime | None = None,
) -> UvRelease:
    tag_name = payload.get("tag_name")
    if not isinstance(tag_name, str) or not tag_name.strip():
        raise PinError(f"GitHub release response from {context} missing 'tag_name'")
    version = _validate_version(tag_name.strip().lstrip("v"))
    if expected_version is not None and version != expected_version:
        raise PinError(
            f"GitHub release from {context} returned unexpected tag_name {version!r} "
            f"(expected {expected_version!r})"
        )
    published_at = _parse_published_at(
        payload.get("published_at"),
        context=context,
        now=now,
    )
    return UvRelease(version=version, published_at=published_at)


def fetch_latest_release(
    *,
    github_token: str | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    now: datetime | None = None,
) -> UvRelease:
    """Return the latest stable ``uv`` release metadata from GitHub Releases."""
    url = "https://api.github.com/repos/astral-sh/uv/releases/latest"
    body, _ = _http_get(url, headers=_github_api_headers(github_token), timeout=timeout)
    payload = _parse_json_object(body, context=url)
    return _parse_release(payload, context=url, now=now)


def fetch_release_by_version(
    version: str,
    *,
    github_token: str | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
    now: datetime | None = None,
) -> UvRelease:
    """Return GitHub Releases metadata for a specific ``uv`` release version."""
    _validate_version(version)
    url = f"https://api.github.com/repos/astral-sh/uv/releases/tags/{version}"
    body, _ = _http_get(url, headers=_github_api_headers(github_token), timeout=timeout)
    payload = _parse_json_object(body, context=url)
    return _parse_release(payload, context=url, expected_version=version, now=now)


def _release_eligible_at(release: UvRelease, *, min_age_hours: float) -> datetime:
    return release.published_at + timedelta(hours=min_age_hours)


def resolve_upstream_pins(
    version: str,
    *,
    github_token: str | None = None,
    verify_tarballs: bool = False,
    allow_missing_api_digests: bool = False,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> ResolvedPins:
    """Resolve and cross-check all 5 upstream pins for ``version``."""
    _validate_version(version)
    image_digest = fetch_ghcr_digest(version, timeout=timeout)
    api_digests = fetch_release_asset_digests(
        version,
        github_token=github_token,
        timeout=timeout,
    )

    missing_api_targets = [target for target in UV_TARGETS if target not in api_digests]
    if missing_api_targets and not allow_missing_api_digests:
        raise PinError(
            f"GitHub Releases API did not provide asset digests for uv {version} target(s): "
            f"{', '.join(missing_api_targets)}. Re-run with --allow-missing-api-digests to "
            "fall back to .sha256 checksum files for older releases."
        )

    sha256_map: dict[str, str] = {}
    for target in UV_TARGETS:
        file_digest = fetch_tarball_sha256(version, target, timeout=timeout)
        api_digest = api_digests.get(target)
        if api_digest is not None and api_digest != file_digest:
            raise PinError(
                f"GitHub release API digest disagrees with .sha256 file for {target}: "
                f"api={api_digest} file={file_digest}"
            )
        if verify_tarballs:
            tarball_url = (
                f"https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
            )
            actual_digest = _stream_sha256(tarball_url, timeout=timeout)
            if actual_digest != file_digest:
                raise PinError(
                    f"Tarball SHA-256 mismatch for {target}: "
                    f"expected={file_digest} actual={actual_digest}"
                )
        sha256_map[target] = file_digest

    pins = validate_pins(UvPins(version=version, image_digest=image_digest, sha256=sha256_map))
    api_verified = frozenset(target for target in UV_TARGETS if target in api_digests)
    return ResolvedPins(pins=pins, api_verified_targets=api_verified)


def compare_pins(committed: UvPins, upstream: UvPins) -> list[str]:
    """Return human-readable mismatch lines between committed and upstream pins."""
    mismatches: list[str] = []
    if committed.version != upstream.version:
        mismatches.append(f"UV_VERSION: committed={committed.version} upstream={upstream.version}")
    if committed.image_digest != upstream.image_digest:
        mismatches.append(
            f"UV_IMAGE_DIGEST: committed={committed.image_digest} upstream={upstream.image_digest}"
        )
    for target in UV_TARGETS:
        if committed.sha256[target] != upstream.sha256[target]:
            mismatches.append(
                f"UV_SHA256[{target!r}]: "
                f"committed={committed.sha256[target]} upstream={upstream.sha256[target]}"
            )
    return mismatches


def update_renderers_file(path: Path, current: UvPins, target: UvPins) -> bool:
    """Atomically rewrite the pinned ``uv`` literals in ``path``.

    Returns ``True`` when the file content changed and was replaced, ``False``
    when the file already contained the exact target pins.
    """
    validate_pins(current)
    validate_pins(target)

    try:
        original_bytes = path.read_bytes()
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc

    parsed_current, spans = _locate_pin_nodes(original_bytes, filename=str(path))
    if parsed_current != current:
        mismatches = "; ".join(compare_pins(parsed_current, current))
        raise PinError(f"Committed pins in {path} do not match expected current pins: {mismatches}")

    if parsed_current == target:
        return False

    replacements: list[tuple[int, int, bytes]] = [
        (*spans["UV_VERSION"], f'"{target.version}"'.encode()),
        (*spans["UV_IMAGE_DIGEST"], f'"{target.image_digest}"'.encode()),
    ]
    for target_triple in UV_TARGETS:
        replacements.append(
            (
                *spans[f"UV_SHA256[{target_triple}]"],
                f'"{target.sha256[target_triple]}"'.encode(),
            )
        )

    replacements.sort(key=lambda item: item[0], reverse=True)
    updated = bytearray(original_bytes)
    prev_start: int | None = None
    for start, end, replacement in replacements:
        if prev_start is not None and end > prev_start:
            raise PinError(f"Overlapping pin literal spans in {path}")
        updated[start:end] = replacement
        prev_start = start

    updated_bytes = bytes(updated)
    parsed_after, _ = _locate_pin_nodes(updated_bytes, filename=str(path))
    if parsed_after != target:
        raise PinError("Rewritten file failed post-update pin verification")

    if updated_bytes == original_bytes:
        return False

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=".uv-pins-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(updated_bytes)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return True


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify or atomically refresh pinned upstream uv digests in renderers.py."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify committed pins match upstream (default mode).",
    )
    mode.add_argument(
        "--update",
        action="store_true",
        help="Resolve upstream pins and atomically update renderers.py.",
    )
    parser.add_argument(
        "--check-latest",
        action="store_true",
        help=(
            "With --check, also fail if a newer stable uv release older than "
            "--min-age-hours exists upstream."
        ),
    )
    parser.add_argument(
        "--version",
        help="Target uv version for --update (defaults to latest stable release).",
    )
    parser.add_argument(
        "--min-age-hours",
        type=float,
        default=DEFAULT_MIN_RELEASE_AGE_HOURS,
        help=(
            "Minimum release age in hours before adopting or failing on a newer uv release "
            f"(default: {DEFAULT_MIN_RELEASE_AGE_HOURS:g})."
        ),
    )
    parser.add_argument(
        "--allow-recent-release",
        action="store_true",
        help=(
            "With --update, allow adopting a release younger than --min-age-hours "
            "(for emergency security updates; emits a warning to stderr)."
        ),
    )
    parser.add_argument(
        "--verify-tarballs",
        action="store_true",
        help="Additionally stream each release .tar.gz archive and verify its SHA-256.",
    )
    parser.add_argument(
        "--allow-missing-api-digests",
        action="store_true",
        help=(
            "Allow older uv releases that omit GitHub Releases API asset digests and "
            "fall back to .sha256 files only."
        ),
    )
    parser.add_argument(
        "--renderers",
        type=Path,
        default=DEFAULT_RENDERERS_PATH,
        help=f"Path to renderers.py (default: {DEFAULT_RENDERERS_PATH}).",
    )
    return parser


def _parse_cli_args(argv: list[str] | None) -> _CliArgs:
    parser = _build_parser()
    ns = parser.parse_args(argv)
    update = bool(ns.update)
    check_latest = bool(ns.check_latest)
    version = ns.version if isinstance(ns.version, str) else None
    allow_recent_release = bool(ns.allow_recent_release)
    min_age_hours = float(ns.min_age_hours)
    if update and check_latest:
        parser.error("--check-latest cannot be combined with --update")
    if not update and version is not None:
        parser.error("--version is only valid with --update")
    if not update and allow_recent_release:
        parser.error("--allow-recent-release is only valid with --update")
    if not math.isfinite(min_age_hours) or min_age_hours < 0:
        parser.error("--min-age-hours must be a finite non-negative number")
    try:
        timedelta(hours=min_age_hours)
    except OverflowError:
        parser.error("--min-age-hours value is too large")
    renderers = ns.renderers if isinstance(ns.renderers, Path) else Path(str(ns.renderers))
    return _CliArgs(
        update=update,
        check_latest=check_latest,
        version=version,
        verify_tarballs=bool(ns.verify_tarballs),
        allow_missing_api_digests=bool(ns.allow_missing_api_digests),
        min_age_hours=min_age_hours,
        allow_recent_release=allow_recent_release,
        renderers=renderers,
    )


def _warn_missing_api_digests(resolved: ResolvedPins) -> list[str]:
    sha256_only = [target for target in UV_TARGETS if target not in resolved.api_verified_targets]
    if sha256_only:
        print(
            "WARNING: GitHub Releases API omitted asset digests; verified via .sha256 file only "
            f"for: {', '.join(sha256_only)}",
            file=sys.stderr,
        )
    return sha256_only


def main(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    github_token = os.environ.get("GITHUB_TOKEN") or None

    try:
        committed = read_committed_pins(args.renderers)

        if args.update:
            now = _utc_now()
            target_release = (
                fetch_release_by_version(
                    _validate_version(args.version),
                    github_token=github_token,
                    now=now,
                )
                if args.version is not None
                else fetch_latest_release(github_token=github_token, now=now)
            )
            if (
                args.version is None
                and target_release.version != committed.version
                and not _is_newer_version(target_release.version, committed.version)
            ):
                raise PinError(
                    f"Refusing to downgrade uv from committed {committed.version} to "
                    f"latest stable {target_release.version}. Pass "
                    f"--update --version {target_release.version} to pin an older or "
                    "non-newer release explicitly."
                )
            # Re-resolving the already-committed version repairs a stale digest; it
            # does not adopt a newly published release, so the age cooldown (which
            # exists to let fresh releases age) must not block the repair.
            repairing_committed = target_release.version == committed.version
            eligible_at = _release_eligible_at(
                target_release,
                min_age_hours=args.min_age_hours,
            )
            if not repairing_committed and args.min_age_hours > 0 and now < eligible_at:
                if args.allow_recent_release:
                    print(
                        f"WARNING: uv {target_release.version} was published at "
                        f"{_format_utc(target_release.published_at)} (eligible at "
                        f"{_format_utc(eligible_at)} under {args.min_age_hours:g}h cooldown); "
                        "proceeding because --allow-recent-release was specified.",
                        file=sys.stderr,
                    )
                else:
                    raise PinError(
                        f"Refusing to pin uv {target_release.version}: release is younger than "
                        f"minimum age {args.min_age_hours:g}h "
                        f"(published {_format_utc(target_release.published_at)}; "
                        f"eligible at {_format_utc(eligible_at)}). "
                        "Wait for the cooldown to elapse or pass --allow-recent-release for an "
                        "emergency security update."
                    )

            resolved = resolve_upstream_pins(
                target_release.version,
                github_token=github_token,
                verify_tarballs=args.verify_tarballs,
                allow_missing_api_digests=args.allow_missing_api_digests,
            )
            _warn_missing_api_digests(resolved)
            upstream = resolved.pins
            changed = update_renderers_file(args.renderers, committed, upstream)
            if changed:
                print(
                    f"Updated {args.renderers} to uv {upstream.version} ({upstream.image_digest})"
                )
                print(
                    "Reminder: review and update the golden fixtures that embed uv pins:\n"
                    "  - tests/test_hash.py::_GOLDEN_CANONICAL_JSON\n"
                    "  - tests/test_hash.py::_GOLDEN_HASH (re-derived from canonical JSON)\n"
                    "  - tests/golden/root_dockerfile.txt\n"
                    "  - tests/golden/rootless_apt_dockerfile.txt"
                )
            else:
                print(f"{args.renderers} is already up to date with uv {upstream.version}")
            return 0

        resolved = resolve_upstream_pins(
            committed.version,
            github_token=github_token,
            verify_tarballs=args.verify_tarballs,
            allow_missing_api_digests=args.allow_missing_api_digests,
        )
        sha256_only = _warn_missing_api_digests(resolved)
        upstream = resolved.pins
        mismatches = compare_pins(committed, upstream)
        if mismatches:
            print(
                f"uv pin verification failed for uv {committed.version}:",
                file=sys.stderr,
            )
            for line in mismatches:
                print(f"  - {line}", file=sys.stderr)
            return 1

        latest_note: str | None = None
        if args.check_latest:
            now = _utc_now()
            latest = fetch_latest_release(github_token=github_token, now=now)
            if latest.version != committed.version:
                if not _is_newer_version(latest.version, committed.version):
                    latest_note = (
                        f"INFO: committed uv {committed.version} is already ahead of "
                        f"latest stable {latest.version}; no upgrade needed."
                    )
                else:
                    eligible_at = _release_eligible_at(
                        latest,
                        min_age_hours=args.min_age_hours,
                    )
                    if args.min_age_hours > 0 and now < eligible_at:
                        latest_note = (
                            f"Note: newer uv release {latest.version} is in cooldown "
                            f"(published {_format_utc(latest.published_at)}; "
                            f"eligible at {_format_utc(eligible_at)}, "
                            f"min age {args.min_age_hours:g}h)."
                        )
                    else:
                        print(
                            f"A newer uv release is available: committed={committed.version}, "
                            f"latest={latest.version}. Run `python3 scripts/uv_pins.py --update` to refresh pins.",
                            file=sys.stderr,
                        )
                        return 1

        api_count = len(resolved.api_verified_targets)
        total_targets = len(UV_TARGETS)
        details: list[str] = []
        if args.verify_tarballs:
            details.append("tarballs verified")
        api_summary = f"GitHub Releases API cross-checked: {api_count}/{total_targets}"
        if sha256_only:
            api_summary += f"; .sha256 file only for: {', '.join(sha256_only)}"
        details.append(api_summary)
        print(
            f"OK: uv {committed.version} image digest and all {total_targets} "
            f"tarball checksums match upstream ({'; '.join(details)})."
        )
        if latest_note is not None:
            print(latest_note)
        return 0
    except PinError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
