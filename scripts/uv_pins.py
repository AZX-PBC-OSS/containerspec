#!/usr/bin/env python3
"""Verify and refresh pinned upstream ``uv`` release digests in ``renderers.py``.

Uses only the Python 3.12+ standard library so it can run in minimal CI runners
without installing project dependencies.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import stat
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol, Self

DEFAULT_RENDERERS_PATH: Final[Path] = Path("src/containerspec/renderers.py")
UV_TARGETS: Final[tuple[str, ...]] = (
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
)
REQUEST_TIMEOUT_SECONDS: Final[int] = 30
_STREAM_CHUNK_BYTES: Final[int] = 65_536
_USER_AGENT: Final[str] = "containerspec-uv-pins"
_GHCR_AUTH_URL: Final[str] = (
    "https://ghcr.io/token?service=ghcr.io&scope=repository:astral-sh/uv:pull"
)

MANIFEST_ACCEPT: Final[str] = (
    "application/vnd.oci.image.index.v1+json, "
    "application/vnd.docker.distribution.manifest.list.v2+json, "
    "application/vnd.oci.image.manifest.v1+json, "
    "application/vnd.docker.distribution.manifest.v2+json"
)

_VERSION_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+(?:[-+][0-9A-Za-z.-]+)?$")
_SHA256_HEX_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9a-f]{64}$")
_DIGEST_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[0-9a-f]{64}$")


class PinError(RuntimeError):
    """Raised when reading, resolving, validating, or updating uv pins fails."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UvPins:
    """Complete set of upstream ``uv`` pins stored in ``renderers.py``."""

    version: str
    image_digest: str
    sha256: dict[str, str]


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


def _parse_pins_from_source(source: str, *, filename: str) -> UvPins:
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        raise PinError(f"Failed to parse {filename}: {exc}") from exc

    wanted = {"UV_VERSION", "UV_IMAGE_DIGEST", "UV_SHA256"}
    found: dict[str, object] = {}

    for node in tree.body:
        name: str | None = None
        value_node: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in wanted:
                name = target.id
                value_node = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id in wanted and node.value is not None:
                name = node.target.id
                value_node = node.value

        if name is None or value_node is None:
            continue
        if name in found:
            raise PinError(f"Duplicate definition of {name} in {filename}")
        try:
            found[name] = ast.literal_eval(value_node)
        except (ValueError, TypeError) as exc:
            raise PinError(f"{name} in {filename} is not a literal constant") from exc

    missing = sorted(wanted - found.keys())
    if missing:
        raise PinError(f"Missing required constant(s) in {filename}: {', '.join(missing)}")

    raw_version = found["UV_VERSION"]
    raw_digest = found["UV_IMAGE_DIGEST"]
    raw_sha256 = found["UV_SHA256"]

    if not isinstance(raw_version, str):
        raise PinError(f"UV_VERSION in {filename} must be a str")
    if not isinstance(raw_digest, str):
        raise PinError(f"UV_IMAGE_DIGEST in {filename} must be a str")
    if not isinstance(raw_sha256, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in raw_sha256.items()
    ):
        raise PinError(f"UV_SHA256 in {filename} must be a dict[str, str]")

    return validate_pins(
        UvPins(
            version=raw_version,
            image_digest=raw_digest,
            sha256=dict(raw_sha256),
        )
    )


def read_committed_pins(path: Path) -> UvPins:
    """Read and validate committed ``uv`` pin constants from ``renderers.py``."""
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc
    return _parse_pins_from_source(source, filename=str(path))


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


def _http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> tuple[bytes, dict[str, str]]:
    try:
        with _open_https(url, headers=headers, timeout=timeout) as resp:
            body: bytes = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return body, resp_headers
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} fetching {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PinError(f"Network error fetching {url}: {exc}") from exc


def _stream_sha256(url: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    hasher = hashlib.sha256()
    try:
        with _open_https(url, timeout=timeout) as resp:
            while True:
                chunk: bytes = resp.read(_STREAM_CHUNK_BYTES)
                if not chunk:
                    break
                hasher.update(chunk)
    except urllib.error.HTTPError as exc:
        raise PinError(f"HTTP {exc.code} downloading {url}: {exc.reason}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PinError(f"Network error downloading {url}: {exc}") from exc
    return hasher.hexdigest()


def _parse_json_object(body: bytes, *, context: str) -> dict[str, object]:
    try:
        parsed: object = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PinError(f"Invalid JSON response from {context}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise PinError(f"Expected JSON object from {context}")
    return parsed


def _github_api_headers(github_token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    return headers


def fetch_ghcr_digest(version: str, *, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    """Resolve and verify the GHCR manifest digest for ``ghcr.io/astral-sh/uv:{version}``."""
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
    computed = _validate_digest(
        f"sha256:{hashlib.sha256(manifest_body).hexdigest()}",
        label="GHCR manifest body",
    )
    header_digest = headers.get("docker-content-digest")
    if header_digest is not None:
        normalized_header = _validate_digest(
            header_digest.strip(),
            label="Docker-Content-Digest header",
        )
        if normalized_header != computed:
            raise PinError(
                "GHCR Docker-Content-Digest header disagrees with manifest body SHA-256: "
                f"header={normalized_header} computed={computed}"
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
    assets = release.get("assets")
    if not isinstance(assets, list):
        raise PinError(f"GitHub release payload for {version} missing 'assets' list")

    asset_to_target = {f"uv-{target}.tar.gz": target for target in UV_TARGETS}
    digests: dict[str, str] = {}
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        name = asset.get("name")
        if not isinstance(name, str) or name not in asset_to_target:
            continue
        raw_digest = asset.get("digest")
        if not isinstance(raw_digest, str) or not raw_digest:
            continue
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


def fetch_latest_version(
    *,
    github_token: str | None = None,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> str:
    """Return the latest stable ``uv`` release version from GitHub Releases."""
    url = "https://api.github.com/repos/astral-sh/uv/releases/latest"
    body, _ = _http_get(url, headers=_github_api_headers(github_token), timeout=timeout)
    payload = _parse_json_object(body, context=url)
    tag_name = payload.get("tag_name")
    if not isinstance(tag_name, str) or not tag_name.strip():
        raise PinError("GitHub latest release response missing 'tag_name'")
    return _validate_version(tag_name.strip().lstrip("v"))


def resolve_upstream_pins(
    version: str,
    *,
    github_token: str | None = None,
    verify_tarballs: bool = False,
    timeout: int = REQUEST_TIMEOUT_SECONDS,
) -> UvPins:
    """Resolve and cross-check all 5 upstream pins for ``version``."""
    _validate_version(version)
    image_digest = fetch_ghcr_digest(version, timeout=timeout)
    api_digests = fetch_release_asset_digests(
        version,
        github_token=github_token,
        timeout=timeout,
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

    return validate_pins(UvPins(version=version, image_digest=image_digest, sha256=sha256_map))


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


def _replace_once(content: str, old: str, new: str, *, label: str) -> str:
    count = content.count(old)
    if count != 1:
        raise PinError(f"Expected exactly 1 occurrence of {label} literal, found {count}")
    return content.replace(old, new, 1)


def update_renderers_file(path: Path, current: UvPins, target: UvPins) -> bool:
    """Atomically rewrite the pinned ``uv`` literals in ``path``.

    Returns ``True`` when the file content changed and was replaced, ``False``
    when the file already contained the exact target pins.
    """
    validate_pins(current)
    validate_pins(target)

    try:
        original = path.read_text(encoding="utf-8")
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError as exc:
        raise PinError(f"Unable to read {path}: {exc}") from exc

    updated = _replace_once(
        original,
        f'UV_VERSION = "{current.version}"',
        f'UV_VERSION = "{target.version}"',
        label="UV_VERSION",
    )
    updated = _replace_once(
        updated,
        f'UV_IMAGE_DIGEST = "{current.image_digest}"',
        f'UV_IMAGE_DIGEST = "{target.image_digest}"',
        label="UV_IMAGE_DIGEST",
    )
    for target_triple in UV_TARGETS:
        updated = _replace_once(
            updated,
            f'"{target_triple}": "{current.sha256[target_triple]}"',
            f'"{target_triple}": "{target.sha256[target_triple]}"',
            label=f"UV_SHA256[{target_triple!r}]",
        )

    parsed_after = _parse_pins_from_source(updated, filename=str(path))
    if parsed_after != target:
        raise PinError("Rewritten file failed post-update pin verification")

    if updated == original:
        return False

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=".uv-pins-",
            suffix=".tmp",
            delete=False,
            newline="",
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(updated)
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
        help="With --check, also fail if a newer stable uv release exists upstream.",
    )
    parser.add_argument(
        "--version",
        help="Target uv version for --update (defaults to latest stable release).",
    )
    parser.add_argument(
        "--verify-tarballs",
        action="store_true",
        help="Additionally stream each release .tar.gz archive and verify its SHA-256.",
    )
    parser.add_argument(
        "--renderers",
        type=Path,
        default=DEFAULT_RENDERERS_PATH,
        help=f"Path to renderers.py (default: {DEFAULT_RENDERERS_PATH}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.update and args.check_latest:
        parser.error("--check-latest cannot be combined with --update")
    if not args.update and args.version is not None:
        parser.error("--version is only valid with --update")

    github_token = os.environ.get("GITHUB_TOKEN") or None

    try:
        committed = read_committed_pins(args.renderers)

        if args.update:
            target_version = (
                _validate_version(args.version)
                if args.version is not None
                else fetch_latest_version(github_token=github_token)
            )
            upstream = resolve_upstream_pins(
                target_version,
                github_token=github_token,
                verify_tarballs=args.verify_tarballs,
            )
            changed = update_renderers_file(args.renderers, committed, upstream)
            if changed:
                print(
                    f"Updated {args.renderers} to uv {upstream.version} ({upstream.image_digest})"
                )
            else:
                print(f"{args.renderers} is already up to date with uv {upstream.version}")
            return 0

        upstream = resolve_upstream_pins(
            committed.version,
            github_token=github_token,
            verify_tarballs=args.verify_tarballs,
        )
        mismatches = compare_pins(committed, upstream)
        if mismatches:
            print(
                f"uv pin verification failed for uv {committed.version}:",
                file=sys.stderr,
            )
            for line in mismatches:
                print(f"  - {line}", file=sys.stderr)
            return 1

        if args.check_latest:
            latest = fetch_latest_version(github_token=github_token)
            if latest != committed.version:
                print(
                    f"A newer uv release is available: committed={committed.version}, "
                    f"latest={latest}. Run `python3 scripts/uv_pins.py --update` to refresh pins.",
                    file=sys.stderr,
                )
                return 1

        tarball_note = " (tarballs verified)" if args.verify_tarballs else ""
        print(
            f"OK: uv {committed.version} image digest and all {len(UV_TARGETS)} "
            f"tarball checksums match upstream{tarball_note}."
        )
        return 0
    except PinError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
