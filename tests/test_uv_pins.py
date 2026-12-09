"""Behavioural unit tests for ``scripts/uv_pins.py``."""

from __future__ import annotations

import email.message
import hashlib
import http.client
import importlib.util
import io
import json
import os
import stat
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "uv_pins.py"
_FIXED_NOW = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
_MATURE_PUBLISHED_AT = "2026-12-01T12:00:00Z"
_FRESH_PUBLISHED_AT = "2026-12-06T12:00:00Z"


def _load_uv_pins_module() -> Any:
    spec = importlib.util.spec_from_file_location("_uv_pins_script", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


uv_pins = _load_uv_pins_module()


class _FakeHTTPResponse:
    """Minimal context-managed response double for ``urllib.request.urlopen``."""

    def __init__(self, body: bytes, *, headers: dict[str, str] | None = None) -> None:
        self._stream = io.BytesIO(body)
        self.headers: dict[str, str] = headers or {}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stream.close()


@dataclass(frozen=True)
class _UpstreamRelease:
    version: str
    manifest_bytes: bytes
    tarballs: dict[str, bytes]
    published_at: object = _MATURE_PUBLISHED_AT
    omit_published_at: bool = False
    manifest_header_override: str | None = None
    omit_manifest_digest_header: bool = False
    manifest_extra_headers: dict[str, str] | None = None
    api_digest_overrides: dict[str, str] | None = None
    api_digest_raw_overrides: dict[str, object] | None = None
    omit_api_targets: frozenset[str] = frozenset()

    @property
    def image_digest(self) -> str:
        return f"sha256:{hashlib.sha256(self.manifest_bytes).hexdigest()}"

    @property
    def sha256(self) -> dict[str, str]:
        return {
            target: hashlib.sha256(payload).hexdigest() for target, payload in self.tarballs.items()
        }


def _make_oci_index(
    version: str,
    *,
    media_type: str | None = "application/vnd.oci.image.index.v1+json",
    schema_version: object = 2,
    platforms: tuple[tuple[str, str], ...] = (("linux", "amd64"), ("linux", "arm64")),
    include_attestation: bool = True,
) -> bytes:
    manifests: list[dict[str, object]] = []
    for os_name, arch in platforms:
        digest = hashlib.sha256(f"{version}:{os_name}/{arch}".encode()).hexdigest()
        manifests.append(
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": f"sha256:{digest}",
                "size": 1234,
                "platform": {"os": os_name, "architecture": arch},
            }
        )
    if include_attestation:
        att_digest = hashlib.sha256(f"{version}:attestation".encode()).hexdigest()
        manifests.append(
            {
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
                "digest": f"sha256:{att_digest}",
                "size": 512,
                "platform": {"os": "unknown", "architecture": "unknown"},
                "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
            }
        )
    doc: dict[str, object] = {
        "schemaVersion": schema_version,
        "manifests": manifests,
    }
    if media_type is not None:
        doc["mediaType"] = media_type
    return json.dumps(doc).encode("utf-8")


def _make_release(
    version: str,
    *,
    published_at: object = _MATURE_PUBLISHED_AT,
    omit_published_at: bool = False,
    manifest_bytes: bytes | None = None,
    manifest_header_override: str | None = None,
    omit_manifest_digest_header: bool = False,
    manifest_extra_headers: dict[str, str] | None = None,
    api_digest_overrides: dict[str, str] | None = None,
    api_digest_raw_overrides: dict[str, object] | None = None,
    omit_api_targets: frozenset[str] = frozenset(),
) -> _UpstreamRelease:
    manifest = manifest_bytes if manifest_bytes is not None else _make_oci_index(version)
    tarballs = {
        target: f"fake-tarball-{version}-{target}".encode() for target in uv_pins.UV_TARGETS
    }
    return _UpstreamRelease(
        version=version,
        manifest_bytes=manifest,
        tarballs=tarballs,
        published_at=published_at,
        omit_published_at=omit_published_at,
        manifest_header_override=manifest_header_override,
        omit_manifest_digest_header=omit_manifest_digest_header,
        manifest_extra_headers=manifest_extra_headers,
        api_digest_overrides=api_digest_overrides,
        api_digest_raw_overrides=api_digest_raw_overrides,
        omit_api_targets=omit_api_targets,
    )


def _render_sample_renderers(
    release: _UpstreamRelease, *, overrides: dict[str, str] | None = None
) -> str:
    sha_map = dict(release.sha256)
    image_digest = release.image_digest
    if overrides:
        if "UV_IMAGE_DIGEST" in overrides:
            image_digest = overrides["UV_IMAGE_DIGEST"]
        for target in uv_pins.UV_TARGETS:
            if target in overrides:
                sha_map[target] = overrides[target]

    sha_lines = "\n".join(f'    "{target}": "{sha_map[target]}",' for target in uv_pins.UV_TARGETS)
    return (
        '"""Synthetic renderers fixture."""\n'
        "\n"
        'NVM_VERSION = "0.40.6"\n'
        "\n"
        f'UV_VERSION = "{release.version}"\n'
        f'UV_IMAGE_DIGEST = "{image_digest}"\n'
        'UV_IMAGE = f"ghcr.io/astral-sh/uv:{UV_VERSION}@{UV_IMAGE_DIGEST}"\n'
        "UV_SHA256: dict[str, str] = {\n"
        f"{sha_lines}\n"
        "}\n"
        "\n"
        "def sentinel() -> str:\n"
        '    return "preserved"\n'
    )


_MISE_TOML_TEMPLATE = """# Local development toolchain.
[tools]
python = "3.14"
uv = "{version}"

[env]
UV_NO_SYNC = "1"
"""

_SETUP_UV_USES = "astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9 # v9.0.0"

_WORKFLOW_TEMPLATE = """name: CI

on: push

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7

      - name: Install uv
        uses: {uses}
        with:
          enable-cache: true
          version: "{version}"

      - name: Run tests
        run: uv run --no-sync pytest
"""


def _write_pin_tree(
    root: Path,
    release: _UpstreamRelease,
    *,
    companion_version: str | None = None,
    mise_version: str | None = None,
    workflow_versions: dict[str, str] | None = None,
    uses: str = _SETUP_UV_USES,
) -> Path:
    """Write a repository tree whose uv version pins can be pointed at ``root``."""
    fallback = companion_version if companion_version is not None else release.version
    renderers = root / "src" / "containerspec" / "renderers.py"
    renderers.parent.mkdir(parents=True)
    renderers.write_text(_render_sample_renderers(release), encoding="utf-8")
    (root / "mise.toml").write_text(
        _MISE_TOML_TEMPLATE.format(version=mise_version or fallback), encoding="utf-8"
    )
    versions = dict.fromkeys(("ci.yml", "docs.yml", "publish.yml"), fallback)
    versions.update(workflow_versions or {})
    for name, version in versions.items():
        workflow = root / ".github" / "workflows" / name
        workflow.parent.mkdir(parents=True, exist_ok=True)
        workflow.write_text(_WORKFLOW_TEMPLATE.format(uses=uses, version=version), encoding="utf-8")
    return renderers


def _install_fake_upstream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    releases: dict[str, _UpstreamRelease],
    latest_version: str,
    latest_published_at: object = _MATURE_PUBLISHED_AT,
    omit_latest_published_at: bool = False,
    now: datetime = _FIXED_NOW,
    tarball_byte_overrides: dict[tuple[str, str], bytes] | None = None,
    recorded_requests: list[tuple[str, dict[str, str]]] | None = None,
) -> None:
    def fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _FakeHTTPResponse:
        assert timeout == uv_pins.REQUEST_TIMEOUT_SECONDS
        url = req.full_url
        req_headers = {k.lower(): v for k, v in req.header_items()}
        if recorded_requests is not None:
            recorded_requests.append((url, req_headers))

        if url == "https://ghcr.io/token?service=ghcr.io&scope=repository:astral-sh/uv:pull":
            return _FakeHTTPResponse(json.dumps({"token": "anon-ghcr-token"}).encode("utf-8"))

        if url == "https://api.github.com/repos/astral-sh/uv/releases/latest":
            latest_payload: dict[str, object] = {"tag_name": latest_version}
            latest_rel = releases.get(latest_version)
            if (
                latest_rel is not None
                and latest_published_at == _MATURE_PUBLISHED_AT
                and not omit_latest_published_at
            ):
                if not latest_rel.omit_published_at:
                    latest_payload["published_at"] = latest_rel.published_at
            elif not omit_latest_published_at:
                latest_payload["published_at"] = latest_published_at
            return _FakeHTTPResponse(json.dumps(latest_payload).encode("utf-8"))

        for version, rel in releases.items():
            if url == f"https://ghcr.io/v2/astral-sh/uv/manifests/{version}":
                assert req_headers.get("authorization") == "Bearer anon-ghcr-token"
                accept = req_headers.get("accept", "")
                assert "application/vnd.oci.image.index.v1+json" in accept
                assert "application/vnd.oci.image.manifest.v1+json" not in accept
                headers: dict[str, str] = {}
                if rel.manifest_extra_headers:
                    headers.update(rel.manifest_extra_headers)
                if not rel.omit_manifest_digest_header:
                    headers["Docker-Content-Digest"] = (
                        rel.manifest_header_override or rel.image_digest
                    )
                return _FakeHTTPResponse(rel.manifest_bytes, headers=headers)

            if url == f"https://api.github.com/repos/astral-sh/uv/releases/tags/{version}":
                assets: list[dict[str, object]] = []
                for target in uv_pins.UV_TARGETS:
                    asset: dict[str, object] = {"name": f"uv-{target}.tar.gz"}
                    if rel.api_digest_raw_overrides and target in rel.api_digest_raw_overrides:
                        asset["digest"] = rel.api_digest_raw_overrides[target]
                    elif target not in rel.omit_api_targets:
                        digest_hex = (
                            rel.api_digest_overrides[target]
                            if rel.api_digest_overrides and target in rel.api_digest_overrides
                            else rel.sha256[target]
                        )
                        asset["digest"] = f"sha256:{digest_hex}"
                    assets.append(asset)
                tag_payload: dict[str, object] = {"tag_name": version, "assets": assets}
                if not rel.omit_published_at:
                    tag_payload["published_at"] = rel.published_at
                return _FakeHTTPResponse(json.dumps(tag_payload).encode("utf-8"))

            for target in uv_pins.UV_TARGETS:
                base = f"https://github.com/astral-sh/uv/releases/download/{version}/uv-{target}.tar.gz"
                if url == f"{base}.sha256":
                    line = f"{rel.sha256[target]}  uv-{target}.tar.gz\n"
                    return _FakeHTTPResponse(line.encode("utf-8"))
                if url == base:
                    payload = (
                        tarball_byte_overrides[(version, target)]
                        if tarball_byte_overrides and (version, target) in tarball_byte_overrides
                        else rel.tarballs[target]
                    )
                    return _FakeHTTPResponse(payload)

        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=email.message.Message(), fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(uv_pins, "_utc_now", lambda: now)


def test_check_passes_when_all_upstream_pins_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 0
    captured = capsys.readouterr()
    assert (
        captured.out.strip()
        == "OK: uv 0.13.13 image digest and all 4 tarball checksums match upstream "
        "(GitHub Releases API cross-checked: 4/4)."
    )
    assert captured.err == ""


def test_check_accepts_oci_1_1_index_using_content_type_header_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = _make_oci_index("0.13.13", media_type=None)
    rel = _make_release(
        "0.13.13",
        manifest_bytes=manifest,
        manifest_extra_headers={
            "Content-Type": "application/vnd.oci.image.index.v1+json; charset=utf-8"
        },
    )
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    assert uv_pins.main(["--check", "--renderers", str(renderers)]) == 0


@pytest.mark.parametrize(
    ("overrides", "expected_field"),
    [
        ({"UV_IMAGE_DIGEST": f"sha256:{'0' * 64}"}, "UV_IMAGE_DIGEST"),
        ({"aarch64-unknown-linux-musl": "f" * 64}, "aarch64-unknown-linux-musl"),
    ],
    ids=["image-digest-mismatch", "aarch64-musl-hash-mismatch"],
)
def test_check_fails_on_single_field_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, str],
    expected_field: str,
) -> None:
    rel = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel, overrides=overrides), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 1
    assert expected_field in capsys.readouterr().err


def test_check_fails_when_ghcr_header_disagrees_with_manifest_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13", manifest_header_override=f"sha256:{'a' * 64}")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 1
    assert "Docker-Content-Digest" in capsys.readouterr().err


def test_check_fails_when_ghcr_missing_docker_content_digest_header(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13", omit_manifest_digest_header=True)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 1
    assert "missing Docker-Content-Digest header" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("manifest_bytes", "expected_error"),
    [
        (b"<html><body>502 Bad Gateway</body></html>", "Invalid JSON"),
        (
            _make_oci_index("0.13.13", media_type="application/vnd.oci.image.manifest.v1+json"),
            "multi-arch image index",
        ),
        (
            _make_oci_index("0.13.13", schema_version=True),
            "schemaVersion",
        ),
        (
            _make_oci_index("0.13.13", platforms=(("linux", "amd64"),)),
            "linux/arm64",
        ),
        (
            json.dumps(
                {
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [],
                }
            ).encode("utf-8"),
            "empty 'manifests'",
        ),
        (
            json.dumps(
                {
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": ["not-an-object"],
                }
            ).encode("utf-8"),
            "Expected JSON object",
        ),
        (
            json.dumps(
                {
                    "schemaVersion": 2,
                    "mediaType": "application/vnd.oci.image.index.v1+json",
                    "manifests": [
                        {
                            "digest": "sha256:not-valid-hex",
                            "platform": {"os": "linux", "architecture": "amd64"},
                        },
                        {
                            "digest": f"sha256:{'1' * 64}",
                            "platform": {"os": "linux", "architecture": "arm64"},
                        },
                    ],
                }
            ).encode("utf-8"),
            "Invalid SHA-256 digest",
        ),
    ],
    ids=[
        "non-json-html-page",
        "single-image-media-type",
        "boolean-schema-version",
        "missing-linux-arm64",
        "empty-manifests",
        "malformed-manifests-entry",
        "invalid-descriptor-digest",
    ],
)
def test_check_fails_on_invalid_ghcr_manifest_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    manifest_bytes: bytes,
    expected_error: str,
) -> None:
    rel = _make_release("0.13.13", manifest_bytes=manifest_bytes)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 1
    assert expected_error in capsys.readouterr().err


def test_http_client_exception_and_oversized_response_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def raise_http_exc(_req: urllib.request.Request, timeout: int = 30) -> _FakeHTTPResponse:
        raise http.client.RemoteDisconnected("peer closed connection")

    monkeypatch.setattr(urllib.request, "urlopen", raise_http_exc)
    with pytest.raises(uv_pins.PinError, match="Network error fetching"):
        uv_pins._http_get("https://example.invalid/manifest")
    with pytest.raises(uv_pins.PinError, match="Network error downloading"):
        uv_pins._stream_sha256("https://example.invalid/archive.tar.gz")

    oversized = b"x" * (uv_pins._MAX_HTTP_BODY_BYTES + 1)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _req, timeout=30: _FakeHTTPResponse(oversized),
    )
    with pytest.raises(uv_pins.PinError, match="exceeded"):
        uv_pins._http_get("https://example.invalid/huge")


def test_check_fails_when_release_api_digest_disagrees_with_sha256_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release(
        "0.13.13",
        api_digest_overrides={"x86_64-unknown-linux-gnu": "b" * 64},
    )
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--renderers", str(renderers)])

    assert rc == 1
    assert "x86_64-unknown-linux-gnu" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad_digest",
    [12345, "", "   "],
    ids=["non-string-digest", "empty-string-digest", "whitespace-digest"],
)
def test_check_fails_closed_on_malformed_release_api_digest_even_with_allow_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    bad_digest: object,
) -> None:
    rel = _make_release(
        "0.13.13",
        api_digest_raw_overrides={"x86_64-unknown-linux-gnu": bad_digest},
    )
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--allow-missing-api-digests", "--renderers", str(renderers)])

    assert rc == 1
    assert "Malformed GitHub API digest" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("omit_targets", "expected_count"),
    [
        (
            frozenset({"x86_64-unknown-linux-musl", "aarch64-unknown-linux-musl"}),
            2,
        ),
        (
            frozenset(uv_pins.UV_TARGETS),
            0,
        ),
    ],
    ids=["partial-2-of-4-missing", "full-0-of-4-missing"],
)
def test_missing_api_digests_fail_closed_by_default_and_warn_when_explicitly_allowed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    omit_targets: frozenset[str],
    expected_count: int,
) -> None:
    rel = _make_release("0.13.13", omit_api_targets=omit_targets)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc_default = uv_pins.main(["--check", "--renderers", str(renderers)])
    default_err = capsys.readouterr().err
    assert rc_default == 1
    assert "--allow-missing-api-digests" in default_err
    for target in omit_targets:
        assert target in default_err

    rc_allowed = uv_pins.main(
        ["--check", "--allow-missing-api-digests", "--renderers", str(renderers)]
    )
    allowed = capsys.readouterr()
    assert rc_allowed == 0
    assert allowed.err.startswith("WARNING:")
    for target in omit_targets:
        assert target in allowed.err
        assert target in allowed.out
    assert f"GitHub Releases API cross-checked: {expected_count}/4; .sha256 file only for:" in (
        allowed.out
    )


def test_check_latest_fails_when_newer_release_exists_and_passes_when_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")

    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.14.0")
    rc_outdated = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    err = capsys.readouterr().err
    assert rc_outdated == 1
    assert "0.14.0" in err
    assert "scripts/uv_pins.py --update" in err

    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")
    rc_current = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    assert rc_current == 0


@pytest.mark.parametrize(
    ("committed_version", "latest_version"),
    [
        ("0.15.0-rc1", "0.14.2"),
        ("0.15.0", "0.14.2"),
        ("0.14.2-rc.10", "0.14.2-rc.2"),
        ("0.14.2+build.1", "0.14.2+build.2"),
    ],
    ids=[
        "committed-prerelease-ahead-of-stable",
        "committed-stable-ahead-of-older-stable",
        "committed-numeric-prerelease-ahead-of-lower-rc",
        "equal-precedence-different-build-metadata",
    ],
)
def test_check_latest_exits_zero_without_downgrade_when_committed_is_ahead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    committed_version: str,
    latest_version: str,
) -> None:
    rel = _make_release(committed_version)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={committed_version: rel},
        latest_version=latest_version,
    )

    rc = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "already ahead" in captured.out
    assert "--update" not in captured.out
    assert "--update" not in captured.err


@pytest.mark.parametrize(
    ("committed_version", "latest_version"),
    [
        ("0.15.0-rc1", "0.14.2"),
        ("0.15.0", "0.14.2"),
        ("0.14.2-rc.10", "0.14.2-rc.2"),
        ("0.14.2+build.1", "0.14.2+build.2"),
    ],
    ids=[
        "committed-prerelease-ahead-of-stable",
        "committed-stable-ahead-of-older-stable",
        "committed-numeric-prerelease-ahead-of-lower-rc",
        "equal-precedence-different-build-metadata",
    ],
)
def test_update_refuses_implicit_downgrade_when_committed_is_ahead(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    committed_version: str,
    latest_version: str,
) -> None:
    rel_committed = _make_release(committed_version)
    rel_latest = _make_release(latest_version)
    renderers = tmp_path / "renderers.py"
    original_text = _render_sample_renderers(rel_committed)
    renderers.write_text(original_text, encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={committed_version: rel_committed, latest_version: rel_latest},
        latest_version=latest_version,
    )

    rc = uv_pins.main(["--update", "--renderers", str(renderers)])

    assert rc == 1
    assert renderers.read_text(encoding="utf-8") == original_text
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Refusing to downgrade" in captured.err
    assert f"--update --version {latest_version}" in captured.err


def test_update_with_explicit_version_allows_deliberate_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_newer = _make_release("0.15.0")
    rel_older = _make_release("0.14.2")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_newer), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.15.0": rel_newer, "0.14.2": rel_older},
        latest_version="0.14.2",
    )

    rc = uv_pins.main(["--update", "--version", "0.14.2", "--renderers", str(renderers)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "0.14.2" in captured.out
    updated = uv_pins.read_committed_pins(renderers)
    assert updated.version == "0.14.2"
    assert updated.image_digest == rel_older.image_digest
    assert updated.sha256 == rel_older.sha256


def test_update_implicit_latest_is_noop_when_already_current(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.14.0")
    renderers = tmp_path / "renderers.py"
    original_text = _render_sample_renderers(rel)
    renderers.write_text(original_text, encoding="utf-8")
    recorded_requests: list[tuple[str, dict[str, str]]] = []
    _install_fake_upstream(
        monkeypatch,
        releases={"0.14.0": rel},
        latest_version="0.14.0",
        recorded_requests=recorded_requests,
    )

    rc = uv_pins.main(["--update", "--renderers", str(renderers)])

    assert rc == 0
    assert renderers.read_text(encoding="utf-8") == original_text
    assert any("ghcr.io/v2/astral-sh/uv/manifests/0.14.0" in url for url, _ in recorded_requests)
    assert any(url.endswith(".tar.gz.sha256") for url, _ in recorded_requests)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "already up to date with uv 0.14.0" in captured.out


def test_update_implicit_latest_repairs_same_version_digest_mismatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_upstream = _make_release("0.14.0")
    stale_digest = "sha256:" + ("0" * 64)
    assert stale_digest != rel_upstream.image_digest
    stale_text = _render_sample_renderers(rel_upstream).replace(
        rel_upstream.image_digest, stale_digest
    )
    renderers = tmp_path / "renderers.py"
    renderers.write_text(stale_text, encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.14.0": rel_upstream},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", "--renderers", str(renderers)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert f"Updated {renderers} to uv 0.14.0 ({rel_upstream.image_digest})" in captured.out
    repaired = uv_pins.read_committed_pins(renderers)
    assert repaired.version == "0.14.0"
    assert repaired.image_digest == rel_upstream.image_digest
    assert repaired.sha256 == rel_upstream.sha256


@pytest.mark.parametrize(
    "extra_args",
    [
        [],
        ["--version", "0.14.0"],
    ],
    ids=["implicit-latest", "explicit-version"],
)
def test_update_repairs_committed_version_during_cooldown(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    """Re-resolving the committed release is a repair, so the age cooldown does not block it."""
    rel_committed = _make_release("0.14.0", published_at=_FRESH_PUBLISHED_AT)
    stale_digest = "sha256:" + ("0" * 64)
    assert stale_digest != rel_committed.image_digest
    renderers = tmp_path / "renderers.py"
    renderers.write_text(
        _render_sample_renderers(rel_committed).replace(rel_committed.image_digest, stale_digest),
        encoding="utf-8",
    )
    _install_fake_upstream(
        monkeypatch,
        releases={"0.14.0": rel_committed},
        latest_version="0.14.0",
        latest_published_at=_FRESH_PUBLISHED_AT,
    )

    rc = uv_pins.main(["--update", *extra_args, "--renderers", str(renderers)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    repaired = uv_pins.read_committed_pins(renderers)
    assert repaired.version == "0.14.0"
    assert repaired.image_digest == rel_committed.image_digest
    assert repaired.sha256 == rel_committed.sha256


@pytest.mark.parametrize(
    ("payload", "expected_error"),
    [
        (
            f"{'a' * 64}  uv-aarch64-unknown-linux-gnu.tar.gz\n".encode(),
            "unexpected filename",
        ),
        (
            f"{'a' * 64} *uv-x86_64-unknown-linux-musl.tar.gz\n".encode(),
            "unexpected filename",
        ),
        (b"", "Empty checksum file"),
        (b"   \n\t  \r\n", "Empty checksum file"),
        (b"\xff\xfe\xfd", "Non-UTF-8 checksum file"),
        (
            f"{'a' * 63}  uv-x86_64-unknown-linux-gnu.tar.gz\n".encode(),
            "Invalid SHA-256 hex digest",
        ),
        (
            f"{'a' * 65}  uv-x86_64-unknown-linux-gnu.tar.gz\n".encode(),
            "Invalid SHA-256 hex digest",
        ),
        (
            f"{'g' * 64}  uv-x86_64-unknown-linux-gnu.tar.gz\n".encode(),
            "Invalid SHA-256 hex digest",
        ),
    ],
    ids=[
        "mismatched-architecture-filename",
        "mismatched-libc-binary-mode-filename",
        "empty-payload",
        "whitespace-only-payload",
        "non-utf8-bytes",
        "digest-too-short",
        "digest-too-long",
        "digest-non-hex",
    ],
)
def test_fetch_tarball_sha256_rejects_mismatched_and_malformed_checksum_files(
    monkeypatch: pytest.MonkeyPatch,
    payload: bytes,
    expected_error: str,
) -> None:
    expected_url = (
        "https://github.com/astral-sh/uv/releases/download/0.14.0/"
        "uv-x86_64-unknown-linux-gnu.tar.gz.sha256"
    )

    def fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _FakeHTTPResponse:
        assert req.full_url == expected_url
        assert timeout == uv_pins.REQUEST_TIMEOUT_SECONDS
        return _FakeHTTPResponse(payload)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(uv_pins.PinError, match=expected_error):
        uv_pins.fetch_tarball_sha256("0.14.0", "x86_64-unknown-linux-gnu")


def test_fetch_tarball_sha256_accepts_matching_filename_and_normalizes_hex(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_hex = "ab" * 32
    payload = f"{expected_hex.upper()} *./uv-x86_64-unknown-linux-gnu.tar.gz\n".encode()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _req, timeout=30: _FakeHTTPResponse(payload),
    )

    assert uv_pins.fetch_tarball_sha256("0.14.0", "x86_64-unknown-linux-gnu") == expected_hex


@pytest.mark.parametrize(
    ("committed_version", "latest_version"),
    [
        ("0.14.2-rc1", "0.14.2"),
        ("0.14.2-rc.2", "0.14.2-rc.10"),
        ("0.14.2-1", "0.14.2-alpha"),
        ("0.14.2-alpha", "0.14.2-alpha.1"),
    ],
    ids=[
        "prerelease-to-final-stable",
        "numeric-prerelease-upgrade",
        "numeric-identifier-below-alphanumeric",
        "shorter-prerelease-prefix-below-longer",
    ],
)
def test_check_latest_recommends_upgrade_for_strictly_newer_semver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    committed_version: str,
    latest_version: str,
) -> None:
    rel = _make_release(committed_version)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={committed_version: rel},
        latest_version=latest_version,
    )

    rc = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])

    assert rc == 1
    captured = capsys.readouterr()
    assert latest_version in captured.err
    assert "scripts/uv_pins.py --update" in captured.err


def test_single_file_update_rewrites_renderers_prints_golden_reminder_and_subsequent_check_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_old), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc_update = uv_pins.main(["--update", "--version", "0.14.0", "--renderers", str(renderers)])
    update_out = capsys.readouterr().out
    assert rc_update == 0
    assert "tests/test_hash.py::_GOLDEN_CANONICAL_JSON" in update_out
    assert "_GOLDEN_HASH" in update_out
    assert "tests/golden/root_dockerfile.txt" in update_out
    assert "tests/golden/rootless_apt_dockerfile.txt" in update_out

    updated_pins = uv_pins.read_committed_pins(renderers)
    assert updated_pins.version == "0.14.0"
    assert updated_pins.image_digest == rel_new.image_digest
    assert updated_pins.sha256 == rel_new.sha256
    assert 'return "preserved"' in renderers.read_text(encoding="utf-8")
    assert list(tmp_path.glob(".uv-pins-*.tmp")) == []

    # Second update is a no-op and does not print the golden reminder.
    rc_noop = uv_pins.main(["--update", "--version", "0.14.0", "--renderers", str(renderers)])
    noop_out = capsys.readouterr().out
    assert rc_noop == 0
    assert "already up to date" in noop_out
    assert "_GOLDEN_CANONICAL_JSON" not in noop_out

    rc_check = uv_pins.main(["--check", "--renderers", str(renderers)])
    assert rc_check == 0


def test_check_accepts_mise_and_workflow_pins_that_match_renderers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--root", str(root)])

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert "uv 0.13.13" in captured.out


def test_check_reports_each_drifting_companion_pin_with_its_file_and_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(
        root,
        rel,
        mise_version="0.13.12",
        workflow_versions={"ci.yml": "0.13.11"},
    )
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--root", str(root)])

    assert rc == 1
    err = capsys.readouterr().err
    assert f"{root / 'mise.toml'}:4: [tools].uv='0.13.12'" in err
    assert (
        f"{root / '.github' / 'workflows' / 'ci.yml'}:15: "
        "astral-sh/setup-uv version (step at line 12)='0.13.11'" in err
    )
    assert "docs.yml" not in err
    assert "publish.yml" not in err


def test_check_and_update_cover_every_setup_uv_step_in_a_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A later step in the same workflow must not escape drift checks or updates."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel_old)
    workflow = root / ".github" / "workflows" / "ci.yml"
    workflow.write_text(
        _WORKFLOW_TEMPLATE.format(uses=_SETUP_UV_USES, version=rel_old.version)
        + "\n"
        + "      - name: Install uv for release\n"
        + "        uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9\n"
        + "        with:\n"
        + '          version: "0.13.12"\n',
        encoding="utf-8",
    )
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc_check = uv_pins.main(["--check", "--root", str(root)])

    assert rc_check == 1
    check_err = capsys.readouterr().err
    assert "ci.yml" in check_err
    assert "0.13.12" in check_err

    rc_update = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc_update == 0
    updated = workflow.read_text(encoding="utf-8")
    assert updated.count('version: "0.14.0"') == 2
    assert "0.13.12" not in updated
    assert uv_pins.main(["--check", "--root", str(root)]) == 0


def test_check_fails_closed_when_a_setup_uv_step_pins_no_version(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unpinned setup-uv step is drift the tool must catch before resolving upstream."""
    rel = _make_release("0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)
    (root / ".github" / "workflows" / "ci.yml").write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9\n"
        "      - run: uv sync --locked\n",
        encoding="utf-8",
    )

    rc = uv_pins.main(["--check", "--root", str(root)])

    assert rc == 1
    assert "astral-sh/setup-uv step pins no uv version" in capsys.readouterr().err


def test_check_and_update_discover_a_newly_added_workflow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A workflow this script has never seen must be verified and rewritten."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel_old)
    nightly = root / ".github" / "workflows" / "nightly.yaml"
    nightly.write_text(
        _WORKFLOW_TEMPLATE.format(uses=_SETUP_UV_USES, version="0.13.12"), encoding="utf-8"
    )
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc_check = uv_pins.main(["--check", "--root", str(root)])

    assert rc_check == 1
    assert (
        f"{nightly}:15: astral-sh/setup-uv version (step at line 12)='0.13.12'"
        in capsys.readouterr().err
    )

    rc_update = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc_update == 0
    assert 'version: "0.14.0"' in nightly.read_text(encoding="utf-8")
    assert uv_pins.main(["--check", "--root", str(root)]) == 0


def test_check_ignores_workflows_without_a_setup_uv_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A workflow that never installs uv carries no pin, even if a comment names it."""
    rel = _make_release("0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)
    (root / ".github" / "workflows" / "release-please.yml").write_text(
        "# Runs the release job; astral-sh/setup-uv is deliberately absent here.\n"
        "jobs:\n"
        "  release:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - uses: googleapis/release-please-action@45996ed1f6d02564a971a2fa1b5860e934307cf7\n",
        encoding="utf-8",
    )
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")

    rc = uv_pins.main(["--check", "--root", str(root)])

    assert rc == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("quote", ['"', "'"], ids=["double", "single"])
def test_check_and_update_recognize_quoted_setup_uv_uses(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    quote: str,
) -> None:
    """A quoted ``uses:`` value pins uv exactly like an unquoted one."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    uses = f"{quote}astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9{quote} # v9.0.0"
    _write_pin_tree(root, rel_old, uses=uses)
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    assert uv_pins.main(["--check", "--root", str(root)]) == 0

    assert uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)]) == 0
    ci_text = (root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"uses: {uses}" in ci_text
    assert ci_text.count('version: "0.14.0"') == 1


def test_check_and_update_accept_version_before_uses_in_a_setup_uv_step(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """YAML mapping order does not move a step's version pin outside that step."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel_old)
    ci = root / ".github" / "workflows" / "ci.yml"
    ci.write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - name: Install uv\n"
        "        with:\n"
        '          version: "0.13.13"\n'
        "        uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9\n",
        encoding="utf-8",
    )
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    assert uv_pins.main(["--check", "--root", str(root)]) == 0

    assert uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)]) == 0
    assert 'version: "0.14.0"' in ci.read_text(encoding="utf-8")
    assert uv_pins.main(["--check", "--root", str(root)]) == 0


def test_check_fails_closed_on_unrecognized_setup_uv_syntax(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A reference the line scan cannot attribute to a step must fail, never be skipped."""
    rel = _make_release("0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)
    ci = root / ".github" / "workflows" / "ci.yml"
    ci.write_text(
        "jobs:\n"
        "  build:\n"
        "    steps:\n"
        "      - {name: Install uv, uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9}\n",
        encoding="utf-8",
    )

    rc = uv_pins.main(["--check", "--root", str(root)])

    assert rc == 1
    err = capsys.readouterr().err
    assert f"{ci}:4: unrecognized astral-sh/setup-uv reference" in err
    assert "pins no uv version" not in err


def test_update_fails_cleanly_when_a_companion_write_fails_mid_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A write failure mid-set exits as a contextual PinError and leaves renderers.py alone."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    renderers = _write_pin_tree(root, rel_old)
    renderers_before = renderers.read_text(encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )
    real_replace = os.replace

    def fail_on_docs_workflow(src: Path, dst: Path) -> None:
        if dst.name == "docs.yml":
            raise OSError("simulated write failure")
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", fail_on_docs_workflow)

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc == 1
    err = capsys.readouterr().err
    assert "Error: Unable to write" in err
    assert "docs.yml" in err
    assert "simulated write failure" in err
    assert "Traceback" not in err
    assert list(root.rglob(".uv-pins-*.tmp")) == []
    assert renderers.read_text(encoding="utf-8") == renderers_before


def test_update_rewrites_companion_pins_in_lockstep_and_preserves_other_content(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel_old)
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc == 0
    out = capsys.readouterr().out
    companion_paths = (
        root / "mise.toml",
        root / ".github" / "workflows" / "ci.yml",
        root / ".github" / "workflows" / "docs.yml",
        root / ".github" / "workflows" / "publish.yml",
    )
    for path in companion_paths:
        assert f"Updated {path} uv version pin to 0.14.0" in out
    assert uv_pins.read_committed_pins(root / "src/containerspec/renderers.py").version == "0.14.0"

    mise_text = companion_paths[0].read_text(encoding="utf-8")
    assert 'python = "3.14"' in mise_text
    assert 'UV_NO_SYNC = "1"' in mise_text
    assert 'uv = "0.14.0"' in mise_text
    ci_text = companion_paths[1].read_text(encoding="utf-8")
    assert ci_text.count('version: "0.14.0"') == 1
    assert "uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9" in ci_text
    assert "run: uv run --no-sync pytest" in ci_text
    assert list(root.rglob(".uv-pins-*.tmp")) == []

    rc_check = uv_pins.main(["--check", "--root", str(root)])
    assert rc_check == 0


def test_update_preserves_crlf_and_non_ascii_in_companion_pin_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel_old)
    mise = root / "mise.toml"
    mise.write_bytes(
        '# café — pinned toolchain 🚀\n[tools]\npython = "3.14"\nuv = "0.13.13"\n'.encode().replace(
            b"\n", b"\r\n"
        )
    )
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc == 0
    raw = mise.read_bytes()
    assert b"\r\n" in raw
    assert b"\n" not in raw.replace(b"\r\n", b"")
    text = raw.decode("utf-8")
    assert "# café — pinned toolchain 🚀" in text
    assert 'python = "3.14"' in text
    assert 'uv = "0.14.0"' in text


def test_update_writes_no_file_when_a_companion_pin_file_is_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A missing companion is diagnosed before any pin file is rewritten."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    renderers = _write_pin_tree(root, rel_old)
    renderers_before = renderers.read_text(encoding="utf-8")
    (root / "mise.toml").unlink()
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc == 1
    assert "Unable to read" in capsys.readouterr().err
    assert renderers.read_text(encoding="utf-8") == renderers_before


def test_update_writes_no_file_when_a_later_companion_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Validation of a later workflow must precede the first companion write."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    renderers = _write_pin_tree(root, rel_old)
    paths = (
        renderers,
        root / "mise.toml",
        root / ".github" / "workflows" / "ci.yml",
        root / ".github" / "workflows" / "docs.yml",
        root / ".github" / "workflows" / "publish.yml",
    )
    (root / ".github" / "workflows" / "docs.yml").write_text(
        "jobs:\n"
        "  docs:\n"
        "    steps:\n"
        "      - {uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9}\n",
        encoding="utf-8",
    )
    before = {path: path.read_bytes() for path in paths}
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--root", str(root)])

    assert rc == 1
    assert "unrecognized astral-sh/setup-uv reference" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in paths} == before


def test_non_default_renderers_path_checks_and_updates_that_file_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-file ``--renderers`` runs must ignore companion pins, even when cwd has them."""
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    root = tmp_path / "repo"
    renderers = _write_pin_tree(root, rel_old, companion_version="0.0.1")
    mise_before = (root / "mise.toml").read_text(encoding="utf-8")
    monkeypatch.chdir(root)
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    rc_check = uv_pins.main(["--check", "--renderers", str(renderers)])
    assert rc_check == 0

    rc_update = uv_pins.main(["--update", "--version", "0.14.0", "--renderers", str(renderers)])
    assert rc_update == 0
    assert uv_pins.read_committed_pins(renderers).version == "0.14.0"
    assert (root / "mise.toml").read_text(encoding="utf-8") == mise_before


def test_update_does_not_modify_file_when_upstream_resolution_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_old = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    original_text = _render_sample_renderers(rel_old)
    renderers.write_text(original_text, encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel_old}, latest_version="0.14.0")

    rc = uv_pins.main(["--update", "--version", "0.14.0", "--renderers", str(renderers)])

    assert rc == 1
    assert renderers.read_text(encoding="utf-8") == original_text


def test_verify_tarballs_streams_and_detects_tampering(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")

    _install_fake_upstream(monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13")
    rc_ok = uv_pins.main(["--check", "--verify-tarballs", "--renderers", str(renderers)])
    assert rc_ok == 0
    out = capsys.readouterr().out
    assert "tarballs verified" in out
    assert "GitHub Releases API cross-checked: 4/4" in out

    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel},
        latest_version="0.13.13",
        tarball_byte_overrides={("0.13.13", "aarch64-unknown-linux-gnu"): b"tampered-bytes"},
    )
    rc_bad = uv_pins.main(["--check", "--verify-tarballs", "--renderers", str(renderers)])
    assert rc_bad == 1
    err = capsys.readouterr().err
    assert "Tarball SHA-256 mismatch" in err
    assert "aarch64-unknown-linux-gnu" in err


def test_github_token_is_sent_only_to_github_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel), encoding="utf-8")
    recorded: list[tuple[str, dict[str, str]]] = []
    monkeypatch.setenv("GITHUB_TOKEN", "ghs_test_secret_token")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel},
        latest_version="0.13.13",
        recorded_requests=recorded,
    )

    rc = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    assert rc == 0

    api_requests = [h for url, h in recorded if url.startswith("https://api.github.com/")]
    non_api_requests = [h for url, h in recorded if not url.startswith("https://api.github.com/")]
    assert api_requests
    assert all(h.get("authorization") == "Bearer ghs_test_secret_token" for h in api_requests)
    assert all("ghs_test_secret_token" not in h.get("authorization", "") for h in non_api_requests)


def test_update_preserves_annotations_multiline_dict_non_ascii_crlf_and_file_mode(
    tmp_path: Path,
) -> None:
    rel_old = _make_release("0.13.13")
    rel_new = _make_release("0.14.0")
    source = (
        "# café — pinned upstream releases 🚀\r\n"
        "from typing import Final\r\n"
        "\r\n"
        'GREETING = "héllo"; UV_VERSION: Final[str] = "' + rel_old.version + '"  # keep comment\r\n'
        f'UV_IMAGE_DIGEST: Final[str] = "{rel_old.image_digest}"\r\n'
        "UV_SHA256: Final[dict[str, str]] = {\r\n"
        '    "x86_64-unknown-linux-gnu": (\r\n'
        f'        "{rel_old.sha256["x86_64-unknown-linux-gnu"]}"  # gnu x64\r\n'
        "    ),\r\n"
        '    "aarch64-unknown-linux-gnu":\r\n'
        f'        "{rel_old.sha256["aarch64-unknown-linux-gnu"]}",\r\n'
        '    "x86_64-unknown-linux-musl": "'
        + rel_old.sha256["x86_64-unknown-linux-musl"]
        + '",\r\n'
        '    "aarch64-unknown-linux-musl": "'
        + rel_old.sha256["aarch64-unknown-linux-musl"]
        + '",\r\n'
        "}\r\n"
    )
    renderers = tmp_path / "renderers.py"
    renderers.write_bytes(source.encode("utf-8"))
    os.chmod(renderers, 0o640)

    current = uv_pins.UvPins(
        version=rel_old.version,
        image_digest=rel_old.image_digest,
        sha256=rel_old.sha256,
    )
    target = uv_pins.UvPins(
        version=rel_new.version,
        image_digest=rel_new.image_digest,
        sha256=rel_new.sha256,
    )

    changed = uv_pins.apply_pin_update(renderers, current=current, target=target)
    assert changed == [renderers]
    assert stat.S_IMODE(renderers.stat().st_mode) == 0o640

    raw_after = renderers.read_bytes()
    assert b"\r\n" in raw_after
    assert b"\n" not in raw_after.replace(b"\r\n", b"")
    text_after = raw_after.decode("utf-8")
    assert "# café — pinned upstream releases 🚀" in text_after
    assert 'GREETING = "héllo"; UV_VERSION: Final[str] = "0.14.0"  # keep comment' in text_after
    assert f'UV_IMAGE_DIGEST: Final[str] = "{rel_new.image_digest}"' in text_after
    assert "# gnu x64" in text_after
    assert uv_pins.read_committed_pins(renderers) == target


def test_locate_pin_nodes_rejects_missing_duplicate_and_duplicate_dict_keys(
    tmp_path: Path,
) -> None:
    rel = _make_release("0.13.13")
    base = _render_sample_renderers(rel)

    missing_const = base.replace(f'UV_VERSION = "{rel.version}"\n', "")
    missing_path = tmp_path / "missing.py"
    missing_path.write_text(missing_const, encoding="utf-8")
    with pytest.raises(uv_pins.PinError, match="Missing required constant"):
        uv_pins.read_committed_pins(missing_path)

    duplicate_const = base + f'\nUV_VERSION = "{rel.version}"\n'
    dup_const_path = tmp_path / "dup_const.py"
    dup_const_path.write_text(duplicate_const, encoding="utf-8")
    with pytest.raises(uv_pins.PinError, match="Duplicate definition of UV_VERSION"):
        uv_pins.read_committed_pins(dup_const_path)

    dup_key_source = base.replace(
        f'    "x86_64-unknown-linux-gnu": "{rel.sha256["x86_64-unknown-linux-gnu"]}",',
        (
            f'    "x86_64-unknown-linux-gnu": "{rel.sha256["x86_64-unknown-linux-gnu"]}",\n'
            f'    "x86_64-unknown-linux-gnu": "{rel.sha256["x86_64-unknown-linux-gnu"]}",'
        ),
    )
    dup_key_path = tmp_path / "dup_key.py"
    dup_key_path.write_text(dup_key_source, encoding="utf-8")
    with pytest.raises(uv_pins.PinError, match="Duplicate key 'x86_64-unknown-linux-gnu'"):
        uv_pins.read_committed_pins(dup_key_path)


def test_update_rejects_stale_current_and_cleans_up_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_old = _make_release("0.13.13")
    rel_other = _make_release("0.13.14")
    rel_new = _make_release("0.14.0")
    renderers = tmp_path / "renderers.py"
    original_bytes = _render_sample_renderers(rel_old).encode("utf-8")
    renderers.write_bytes(original_bytes)
    os.chmod(renderers, 0o640)

    stale_current = uv_pins.UvPins(
        version=rel_other.version,
        image_digest=rel_other.image_digest,
        sha256=rel_other.sha256,
    )
    actual_current = uv_pins.UvPins(
        version=rel_old.version,
        image_digest=rel_old.image_digest,
        sha256=rel_old.sha256,
    )
    target = uv_pins.UvPins(
        version=rel_new.version,
        image_digest=rel_new.image_digest,
        sha256=rel_new.sha256,
    )

    with pytest.raises(uv_pins.PinError, match="do not match expected current pins"):
        uv_pins.apply_pin_update(renderers, current=stale_current, target=target)
    assert renderers.read_bytes() == original_bytes

    def fail_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    with pytest.raises(uv_pins.PinError) as excinfo:
        uv_pins.apply_pin_update(renderers, current=actual_current, target=target)

    assert f"Unable to write {renderers}" in str(excinfo.value)
    assert "simulated replace failure" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, OSError)

    assert renderers.read_bytes() == original_bytes
    assert stat.S_IMODE(renderers.stat().st_mode) == 0o640
    assert list(tmp_path.glob(".uv-pins-*.tmp")) == []


@pytest.mark.parametrize(
    "extra_args",
    [
        [],
        ["--version", "0.14.0"],
    ],
    ids=["implicit-latest", "explicit-version"],
)
def test_update_rejects_fresh_release_without_modifying_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    rel_old = _make_release("0.13.13")
    rel_fresh = _make_release("0.14.0", published_at=_FRESH_PUBLISHED_AT)
    renderers = tmp_path / "renderers.py"
    original_text = _render_sample_renderers(rel_old)
    renderers.write_text(original_text, encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_fresh},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(["--update", *extra_args, "--renderers", str(renderers)])

    assert rc == 1
    assert renderers.read_text(encoding="utf-8") == original_text
    err = capsys.readouterr().err
    assert "0.14.0" in err
    assert "2026-12-06T12:00:00Z" in err
    assert "2026-12-09T12:00:00Z" in err
    assert "--allow-recent-release" in err


@pytest.mark.parametrize(
    "extra_args",
    [
        [],
        ["--version", "0.14.0"],
    ],
    ids=["implicit-latest", "explicit-version"],
)
def test_update_allow_recent_release_succeeds_with_stderr_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
) -> None:
    rel_old = _make_release("0.13.13")
    rel_fresh = _make_release("0.14.0", published_at=_FRESH_PUBLISHED_AT)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_old), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_fresh},
        latest_version="0.14.0",
    )

    rc = uv_pins.main(
        ["--update", "--allow-recent-release", *extra_args, "--renderers", str(renderers)]
    )

    assert rc == 0
    captured = capsys.readouterr()
    assert captured.err.startswith("WARNING:")
    assert "0.14.0" in captured.err
    assert "--allow-recent-release" in captured.err
    assert uv_pins.read_committed_pins(renderers).version == "0.14.0"


@pytest.mark.parametrize(
    "cli_args",
    [
        ["--check", "--allow-recent-release"],
        ["--check", "--check-latest", "--allow-recent-release"],
        ["--allow-recent-release"],
    ],
    ids=["with-check", "with-check-latest", "implicit-check"],
)
def test_allow_recent_release_rejected_outside_update_mode(
    capsys: pytest.CaptureFixture[str],
    cli_args: list[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        uv_pins.main(cli_args)

    assert exc_info.value.code == 2
    assert "--allow-recent-release is only valid with --update" in capsys.readouterr().err


def test_check_latest_exits_zero_during_cooldown_and_fails_once_mature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_old = _make_release("0.13.13")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_old), encoding="utf-8")

    # 24h old (< 72h default): in cooldown -> exits 0 with published + eligible timestamps.
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old},
        latest_version="0.14.0",
        latest_published_at=_FRESH_PUBLISHED_AT,
    )
    rc_cooldown = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    captured_cooldown = capsys.readouterr()
    assert rc_cooldown == 0
    assert captured_cooldown.err == ""
    assert "0.14.0" in captured_cooldown.out
    assert "cooldown" in captured_cooldown.out
    assert "2026-12-06T12:00:00Z" in captured_cooldown.out
    assert "2026-12-09T12:00:00Z" in captured_cooldown.out

    # Exactly 72h old (with non-UTC timezone offset): mature -> exits 1 with update prompt.
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old},
        latest_version="0.14.0",
        latest_published_at="2026-12-04T14:00:00+02:00",
    )
    rc_mature = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    captured_mature = capsys.readouterr()
    assert rc_mature == 1
    assert "0.14.0" in captured_mature.err
    assert "scripts/uv_pins.py --update" in captured_mature.err


def test_plain_check_is_not_age_gated_for_fresh_committed_release(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_fresh = _make_release("0.14.0", published_at=_FRESH_PUBLISHED_AT)
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_fresh), encoding="utf-8")
    _install_fake_upstream(monkeypatch, releases={"0.14.0": rel_fresh}, latest_version="0.14.0")

    assert uv_pins.main(["--check", "--renderers", str(renderers)]) == 0


@pytest.mark.parametrize(
    ("published_at", "omit", "expected_error"),
    [
        (None, True, "missing valid 'published_at'"),
        (None, False, "missing valid 'published_at'"),
        (1234567890, False, "missing valid 'published_at'"),
        ("   ", False, "missing valid 'published_at'"),
        ("not-a-timestamp", False, "Malformed GitHub release 'published_at'"),
        ("2026-12-01T12:00:00", False, "must include a timezone"),
        ("2026-12-01", False, "must include a timezone"),
        ("2026-12-07T12:10:00Z", False, "is in the future"),
    ],
    ids=[
        "missing-key",
        "null-value",
        "non-string",
        "blank-string",
        "malformed-iso",
        "naive-datetime",
        "date-only-naive",
        "future-beyond-skew",
    ],
)
def test_invalid_published_at_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    published_at: object,
    omit: bool,
    expected_error: str,
) -> None:
    rel_old = _make_release("0.13.13")
    rel_bad = _make_release("0.14.0", published_at=published_at, omit_published_at=omit)
    renderers = tmp_path / "renderers.py"
    original_text = _render_sample_renderers(rel_old)
    renderers.write_text(original_text, encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_bad},
        latest_version="0.14.0",
        latest_published_at=published_at,
        omit_latest_published_at=omit,
    )

    rc_check = uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)])
    assert rc_check == 1
    assert expected_error in capsys.readouterr().err

    rc_update = uv_pins.main(["--update", "--version", "0.14.0", "--renderers", str(renderers)])
    assert rc_update == 1
    assert expected_error in capsys.readouterr().err
    assert renderers.read_text(encoding="utf-8") == original_text


def test_minor_future_clock_skew_within_five_minutes_is_tolerated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rel_old = _make_release("0.13.13")
    rel_skew = _make_release("0.14.0", published_at="2026-12-07T12:03:00Z")
    renderers = tmp_path / "renderers.py"
    renderers.write_text(_render_sample_renderers(rel_old), encoding="utf-8")
    _install_fake_upstream(
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_skew},
        latest_version="0.14.0",
    )

    # With default 72h cooldown, --check --check-latest treats it as in cooldown (exits 0).
    assert uv_pins.main(["--check", "--check-latest", "--renderers", str(renderers)]) == 0
    # With --min-age-hours 0, --update adopts it cleanly.
    assert (
        uv_pins.main(
            [
                "--update",
                "--version",
                "0.14.0",
                "--min-age-hours",
                "0",
                "--renderers",
                str(renderers),
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    "bad_hours",
    ["-1", "-0.1", "nan", "inf", "1e20"],
    ids=["negative-int", "negative-float", "nan", "infinity", "overflow"],
)
def test_invalid_min_age_hours_rejected(
    capsys: pytest.CaptureFixture[str],
    bad_hours: str,
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        uv_pins.main(["--check", "--min-age-hours", bad_hours])

    assert exc_info.value.code == 2
    assert "--min-age-hours" in capsys.readouterr().err
