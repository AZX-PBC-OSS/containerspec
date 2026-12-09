"""Behavioural unit tests for ``scripts/uv_pins.py``."""

import email.message
import hashlib
import http.client
import importlib.util
import io
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "uv_pins.py"
_FIXED_NOW = datetime(2026, 12, 7, 12, 0, 0, tzinfo=UTC)
_MATURE_PUBLISHED_AT = "2026-12-01T12:00:00Z"
_FRESH_PUBLISHED_AT = "2026-12-06T12:00:00Z"
_SETUP_UV_USES = "astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9 # v9.0.0"

_MISE_TEMPLATE = """# Local development toolchain.
[tools]
python = "3.14"
uv = "{version}"
"""

_WORKFLOW_TEMPLATE = """name: CI

on:
  push:
    branches: [main]

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1
      - name: Install uv
        uses: {uses}
        with:
          enable-cache: true
          version: "{version}"
"""


@pytest.fixture(scope="module")
def uv_pins() -> ModuleType:
    module_name = "_uv_pins_script"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _FakeHTTPResponse:
    def __init__(self, body: bytes, *, headers: dict[str, str] | None = None) -> None:
        self._stream = io.BytesIO(body)
        self.headers: dict[str, str] = headers or {}

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        self._stream.close()


@dataclass(frozen=True)
class _UpstreamRelease:
    version: str
    manifest_bytes: bytes
    tarballs: dict[str, bytes]
    published_at: object = _MATURE_PUBLISHED_AT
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
    def tarball_sha256(self) -> dict[str, str]:
        return {t: hashlib.sha256(data).hexdigest() for t, data in self.tarballs.items()}


def _make_oci_index(
    version: str,
    *,
    media_type: str | None = "application/vnd.oci.image.index.v1+json",
    schema_version: object = 2,
    platforms: tuple[tuple[str, str], ...] = (("linux", "amd64"), ("linux", "arm64")),
) -> bytes:
    manifests: list[dict[str, object]] = [
        {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": f"sha256:{hashlib.sha256(f'{version}:{os_n}/{arch}'.encode()).hexdigest()}",
            "size": 1234,
            "platform": {"os": os_n, "architecture": arch},
        }
        for os_n, arch in platforms
    ]
    manifests.append(
        {
            "mediaType": "application/vnd.oci.image.manifest.v1+json",
            "digest": f"sha256:{hashlib.sha256(f'{version}:att'.encode()).hexdigest()}",
            "size": 512,
            "platform": {"os": "unknown", "architecture": "unknown"},
            "annotations": {"vnd.docker.reference.type": "attestation-manifest"},
        }
    )
    doc: dict[str, object] = {"schemaVersion": schema_version, "manifests": manifests}
    if media_type is not None:
        doc["mediaType"] = media_type
    return json.dumps(doc).encode("utf-8")


def _make_release(
    uv_pins: ModuleType,
    version: str,
    *,
    published_at: object = _MATURE_PUBLISHED_AT,
    manifest_bytes: bytes | None = None,
    manifest_header_override: str | None = None,
    omit_manifest_digest_header: bool = False,
    manifest_extra_headers: dict[str, str] | None = None,
    api_digest_overrides: dict[str, str] | None = None,
    api_digest_raw_overrides: dict[str, object] | None = None,
    omit_api_targets: frozenset[str] = frozenset(),
) -> _UpstreamRelease:
    return _UpstreamRelease(
        version=version,
        manifest_bytes=manifest_bytes if manifest_bytes is not None else _make_oci_index(version),
        tarballs={t: f"fake-tarball-{version}-{t}".encode() for t in uv_pins.UV_TARGETS},
        published_at=published_at,
        manifest_header_override=manifest_header_override,
        omit_manifest_digest_header=omit_manifest_digest_header,
        manifest_extra_headers=manifest_extra_headers,
        api_digest_overrides=api_digest_overrides,
        api_digest_raw_overrides=api_digest_raw_overrides,
        omit_api_targets=omit_api_targets,
    )


def _write_pins_json(
    path: Path,
    release: _UpstreamRelease,
    *,
    overrides: dict[str, str] | None = None,
) -> Path:
    sha_map = dict(release.tarball_sha256)
    image_digest = release.image_digest
    if overrides:
        image_digest = overrides.get("image_digest", image_digest)
        for target in sha_map:
            if target in overrides:
                sha_map[target] = overrides[target]
    payload = {
        "version": release.version,
        "image_digest": image_digest,
        "tarball_sha256": sha_map,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _write_pin_tree(
    root: Path,
    release: _UpstreamRelease,
    *,
    mise_version: str | None = None,
    workflow_versions: dict[str, str] | None = None,
) -> Path:
    pins_file = _write_pins_json(root / "src" / "containerspec" / "uv_pins.json", release)
    (root / "mise.toml").write_text(
        _MISE_TEMPLATE.format(version=mise_version or release.version), encoding="utf-8"
    )
    workflows: dict[str, str] = {"ci.yml": release.version, "docs.yml": release.version}
    if workflow_versions:
        workflows.update(workflow_versions)
    for name, ver in workflows.items():
        wf = root / ".github" / "workflows" / name
        wf.parent.mkdir(parents=True, exist_ok=True)
        wf.write_text(_WORKFLOW_TEMPLATE.format(uses=_SETUP_UV_USES, version=ver), encoding="utf-8")
    return pins_file


def _install_fake_upstream(
    uv_pins: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    releases: dict[str, _UpstreamRelease],
    latest_version: str,
    latest_published_at: object = _MATURE_PUBLISHED_AT,
    now: datetime = _FIXED_NOW,
    tarball_byte_overrides: dict[tuple[str, str], bytes] | None = None,
) -> None:
    def fake_urlopen(req: urllib.request.Request, timeout: int = 30) -> _FakeHTTPResponse:
        assert timeout == uv_pins.REQUEST_TIMEOUT_SECONDS
        url = req.full_url
        if url == "https://ghcr.io/token?service=ghcr.io&scope=repository:astral-sh/uv:pull":
            return _FakeHTTPResponse(json.dumps({"token": "anon-token"}).encode())
        if url == "https://api.github.com/repos/astral-sh/uv/releases/latest":
            rel = releases.get(latest_version)
            pub = (
                rel.published_at
                if rel is not None and latest_published_at == _MATURE_PUBLISHED_AT
                else latest_published_at
            )
            return _FakeHTTPResponse(
                json.dumps({"tag_name": latest_version, "published_at": pub}).encode()
            )
        for ver, rel in releases.items():
            if url == f"https://ghcr.io/v2/astral-sh/uv/manifests/{ver}":
                headers = dict(rel.manifest_extra_headers or {})
                if not rel.omit_manifest_digest_header:
                    headers["Docker-Content-Digest"] = (
                        rel.manifest_header_override or rel.image_digest
                    )
                return _FakeHTTPResponse(rel.manifest_bytes, headers=headers)
            if url == f"https://api.github.com/repos/astral-sh/uv/releases/tags/{ver}":
                assets: list[dict[str, object]] = []
                for target in uv_pins.UV_TARGETS:
                    asset: dict[str, object] = {"name": f"uv-{target}.tar.gz"}
                    if rel.api_digest_raw_overrides and target in rel.api_digest_raw_overrides:
                        asset["digest"] = rel.api_digest_raw_overrides[target]
                    elif target not in rel.omit_api_targets:
                        digest_hex = (rel.api_digest_overrides or {}).get(
                            target, rel.tarball_sha256[target]
                        )
                        asset["digest"] = f"sha256:{digest_hex}"
                    assets.append(asset)
                return _FakeHTTPResponse(
                    json.dumps(
                        {"tag_name": ver, "published_at": rel.published_at, "assets": assets}
                    ).encode()
                )
            for target in uv_pins.UV_TARGETS:
                base = f"https://github.com/astral-sh/uv/releases/download/{ver}/uv-{target}.tar.gz"
                if url == f"{base}.sha256":
                    return _FakeHTTPResponse(
                        f"{rel.tarball_sha256[target]}  uv-{target}.tar.gz\n".encode()
                    )
                if url == base:
                    payload = (tarball_byte_overrides or {}).get(
                        (ver, target), rel.tarballs[target]
                    )
                    return _FakeHTTPResponse(payload)
        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=email.message.Message(), fp=None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(uv_pins, "_utc_now", lambda: now)


def test_check_passes_when_upstream_and_content_type_fallback_match(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release(
        uv_pins,
        "0.13.13",
        manifest_bytes=_make_oci_index("0.13.13", media_type=None),
        manifest_extra_headers={
            "Content-Type": "application/vnd.oci.image.index.v1+json; charset=utf-8"
        },
    )
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel)
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    rc = uv_pins.main(["--check", "--pins", str(pins_file)])

    assert rc == 0
    captured = capsys.readouterr()
    assert "OK: uv 0.13.13" in captured.out
    assert "GitHub Releases API cross-checked: 4/4" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    ("overrides", "expected_field"),
    [
        ({"image_digest": f"sha256:{'0' * 64}"}, "image_digest"),
        ({"aarch64-unknown-linux-musl": "f" * 64}, "aarch64-unknown-linux-musl"),
    ],
    ids=["image-digest", "tarball-sha256"],
)
def test_check_fails_on_single_field_mismatch(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    overrides: dict[str, str],
    expected_field: str,
) -> None:
    rel = _make_release(uv_pins, "0.13.13")
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel, overrides=overrides)
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    assert uv_pins.main(["--check", "--pins", str(pins_file)]) == 1
    assert expected_field in capsys.readouterr().err


@pytest.mark.parametrize(
    ("build_release", "expected_error"),
    [
        (
            lambda m: _make_release(m, "0.13.13", manifest_header_override=f"sha256:{'a' * 64}"),
            "Docker-Content-Digest",
        ),
        (
            lambda m: _make_release(m, "0.13.13", omit_manifest_digest_header=True),
            "missing Docker-Content-Digest",
        ),
        (
            lambda m: _make_release(m, "0.13.13", manifest_bytes=b"<html>502</html>"),
            "Invalid JSON",
        ),
        (
            lambda m: _make_release(
                m,
                "0.13.13",
                manifest_bytes=_make_oci_index(
                    "0.13.13", media_type="application/vnd.oci.image.manifest.v1+json"
                ),
            ),
            "multi-arch image index",
        ),
        (
            lambda m: _make_release(
                m, "0.13.13", manifest_bytes=_make_oci_index("0.13.13", schema_version=True)
            ),
            "schemaVersion",
        ),
        (
            lambda m: _make_release(
                m,
                "0.13.13",
                manifest_bytes=_make_oci_index("0.13.13", platforms=(("linux", "amd64"),)),
            ),
            "linux/arm64",
        ),
        (
            lambda m: _make_release(
                m,
                "0.13.13",
                api_digest_overrides={"x86_64-unknown-linux-gnu": "b" * 64},
            ),
            "x86_64-unknown-linux-gnu",
        ),
        (
            lambda m: _make_release(
                m,
                "0.13.13",
                api_digest_raw_overrides={"x86_64-unknown-linux-gnu": ""},
            ),
            "Malformed GitHub API",
        ),
    ],
    ids=[
        "header-mismatch",
        "missing-digest-header",
        "non-json-manifest",
        "single-image-media-type",
        "bool-schema-version",
        "missing-arm64",
        "api-digest-disagrees",
        "malformed-api-digest",
    ],
)
def test_check_fails_closed_on_invalid_upstream_responses(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    build_release: Callable[[ModuleType], _UpstreamRelease],
    expected_error: str,
) -> None:
    rel = build_release(uv_pins)
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel)
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    assert uv_pins.main(["--check", "--pins", str(pins_file)]) == 1
    assert expected_error in capsys.readouterr().err


def test_http_errors_non_https_and_bounded_body_fail_closed(
    uv_pins: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(uv_pins.PinError, match="non-HTTPS"):
        uv_pins._http_get("http://example.invalid/pins")

    def raise_disconnect(_req: urllib.request.Request, timeout: int = 30) -> _FakeHTTPResponse:
        raise http.client.RemoteDisconnected("peer closed")

    monkeypatch.setattr(urllib.request, "urlopen", raise_disconnect)
    with pytest.raises(uv_pins.PinError, match="Network error fetching"):
        uv_pins._http_get("https://example.invalid/manifest")

    monkeypatch.setattr(uv_pins, "_MAX_HTTP_BODY_BYTES", 64)
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda _req, timeout=30: _FakeHTTPResponse(b"x" * 65),
    )
    with pytest.raises(uv_pins.PinError, match="exceeded 64 bytes"):
        uv_pins._http_get("https://example.invalid/huge")


def test_missing_api_digests_fail_closed_by_default_and_warn_when_allowed(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    omitted = frozenset({"x86_64-unknown-linux-musl"})
    rel = _make_release(uv_pins, "0.13.13", omit_api_targets=omitted)
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel)
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    assert uv_pins.main(["--check", "--pins", str(pins_file)]) == 1
    assert "--allow-missing-api-digests" in capsys.readouterr().err

    assert uv_pins.main(["--check", "--allow-missing-api-digests", "--pins", str(pins_file)]) == 0
    captured = capsys.readouterr()
    assert captured.err.startswith("WARNING:")
    assert "3/4" in captured.out


def test_verify_tarballs_accepts_matching_archive_and_rejects_tampered_bytes(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release(uv_pins, "0.13.13")
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel)
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    assert uv_pins.main(["--check", "--verify-tarballs", "--pins", str(pins_file)]) == 0
    assert "tarballs verified" in capsys.readouterr().out

    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.13.13": rel},
        latest_version="0.13.13",
        tarball_byte_overrides={("0.13.13", "x86_64-unknown-linux-gnu"): b"tampered"},
    )
    assert uv_pins.main(["--check", "--verify-tarballs", "--pins", str(pins_file)]) == 1
    assert "Tarball SHA-256 mismatch" in capsys.readouterr().err


def test_check_latest_enforces_cooldown_and_semver_ordering(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release(uv_pins, "0.13.13")
    pins_file = _write_pins_json(tmp_path / "uv_pins.json", rel)

    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.13.13": rel},
        latest_version="0.14.0",
        latest_published_at=_FRESH_PUBLISHED_AT,
    )
    assert uv_pins.main(["--check", "--check-latest", "--pins", str(pins_file)]) == 0
    assert "in cooldown" in capsys.readouterr().out

    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.13.13": rel},
        latest_version="0.14.0",
        latest_published_at=_MATURE_PUBLISHED_AT,
    )
    assert uv_pins.main(["--check", "--check-latest", "--pins", str(pins_file)]) == 1
    assert "0.14.0" in capsys.readouterr().err

    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.12"
    )
    assert uv_pins.main(["--check", "--check-latest", "--pins", str(pins_file)]) == 0
    assert "already ahead" in capsys.readouterr().out


def test_update_rewrites_pins_json_atomically_respects_cooldown_and_reports_companions(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_old = _make_release(uv_pins, "0.13.13")
    rel_fresh = _make_release(uv_pins, "0.14.0", published_at=_FRESH_PUBLISHED_AT)
    root = tmp_path / "repo"
    pins_file = _write_pin_tree(root, rel_old)

    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_fresh},
        latest_version="0.14.0",
    )
    assert uv_pins.main(["--update", "--root", str(root)]) == 1
    assert "cooldown" in capsys.readouterr().err
    assert uv_pins.read_committed_pins(pins_file).version == "0.13.13"

    assert uv_pins.main(["--update", "--allow-recent-release", "--root", str(root)]) == 0
    captured = capsys.readouterr()
    assert captured.err.startswith("WARNING:")
    assert "Companion files needing uv version bump to 0.14.0" in captured.out
    assert "mise.toml" in captured.out
    assert "ci.yml" in captured.out
    assert list(pins_file.parent.glob(".uv-pins-*.tmp")) == []

    updated = uv_pins.read_committed_pins(pins_file)
    assert updated.version == "0.14.0"
    assert updated.image_digest == rel_fresh.image_digest
    assert updated.tarball_sha256 == rel_fresh.tarball_sha256

    assert uv_pins.main(["--update", "--version", "0.14.0", "--pins", str(pins_file)]) == 0
    assert "already up to date" in capsys.readouterr().out


def test_update_refuses_implicit_downgrade_and_allows_repair_in_cooldown(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_new = _make_release(uv_pins, "0.14.0", published_at=_FRESH_PUBLISHED_AT)
    rel_old = _make_release(uv_pins, "0.13.13")
    pins_file = _write_pins_json(
        tmp_path / "uv_pins.json",
        rel_new,
        overrides={"image_digest": f"sha256:{'0' * 64}"},
    )
    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.14.0": rel_new, "0.13.13": rel_old},
        latest_version="0.13.13",
    )

    assert uv_pins.main(["--update", "--pins", str(pins_file)]) == 1
    assert "Refusing to downgrade" in capsys.readouterr().err

    assert uv_pins.main(["--update", "--version", "0.14.0", "--pins", str(pins_file)]) == 0
    assert uv_pins.read_committed_pins(pins_file).image_digest == rel_new.image_digest


def test_check_verifies_mise_and_workflow_yaml_via_real_parsers(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel = _make_release(uv_pins, "0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)

    # Dedented comment inside step, flow mapping, and reusable workflow job without steps.
    (root / ".github" / "workflows" / "extra.yaml").write_text(
        "name: Extra\n"
        "on: push\n"
        "jobs:\n"
        "  reuse:\n"
        "    uses: ./.github/workflows/publish.yml\n"
        "  commented:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - name: Install uv\n"
        "        uses: astral-sh/setup-uv@c771a70e6277c0a99b617c7a806ffedaca235ff9\n"
        "# dedented comment inside step\n"
        "        with:\n"
        '          version: "0.13.13"\n'
        "  flow:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        '      - {name: Flow uv, uses: astral-sh/setup-uv@v9, with: {version: "0.13.13"}}\n',
        encoding="utf-8",
    )
    _install_fake_upstream(
        uv_pins, monkeypatch, releases={"0.13.13": rel}, latest_version="0.13.13"
    )

    assert uv_pins.main(["--check", "--root", str(root)]) == 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("workflow_yaml", "expected_error"),
    [
        (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: astral-sh/setup-uv@v9\n"
            "      - name: Unrelated\n"
            "        with:\n"
            '          version: "0.13.13"\n',
            "without a 'with.version' pin",
        ),
        (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            "      - uses: astral-sh/setup-uv@v9\n"
            "        env:\n"
            '          version: "0.13.13"\n'
            "        with:\n"
            "          enable-cache: true\n",
            "without a string 'with.version' pin",
        ),
        (
            "jobs:\n"
            "  build:\n"
            "    steps:\n"
            '      - {uses: astral-sh/setup-uv@v9, with: {version: "0.13.12"}}\n',
            "does not match",
        ),
        (
            "jobs:\n  build: [\n",
            "Invalid YAML",
        ),
    ],
    ids=["missing-with", "version-outside-with", "flow-mapping-drift", "invalid-yaml"],
)
def test_check_fails_closed_on_workflow_pin_errors(
    uv_pins: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    workflow_yaml: str,
    expected_error: str,
) -> None:
    rel = _make_release(uv_pins, "0.13.13")
    root = tmp_path / "repo"
    _write_pin_tree(root, rel)
    (root / ".github" / "workflows" / "ci.yml").write_text(workflow_yaml, encoding="utf-8")

    assert uv_pins.main(["--check", "--root", str(root)]) == 1
    err = capsys.readouterr().err
    assert expected_error in err
    assert "Traceback" not in err


def test_check_reports_mise_drift_and_atomic_write_error_cleanly(
    uv_pins: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    rel_old = _make_release(uv_pins, "0.13.13")
    rel_new = _make_release(uv_pins, "0.14.0")
    root = tmp_path / "repo"
    pins_file = _write_pin_tree(root, rel_old, mise_version="0.13.12")

    assert uv_pins.main(["--check", "--root", str(root)]) == 1
    assert "[tools].uv='0.13.12'" in capsys.readouterr().err

    _install_fake_upstream(
        uv_pins,
        monkeypatch,
        releases={"0.13.13": rel_old, "0.14.0": rel_new},
        latest_version="0.14.0",
    )

    def fail_replace(_src: Path, _dst: Path) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(os, "replace", fail_replace)
    assert uv_pins.main(["--update", "--version", "0.14.0", "--pins", str(pins_file)]) == 1
    err = capsys.readouterr().err
    assert "Error: Unable to write" in err
    assert "simulated disk full" in err
    assert "Traceback" not in err
    assert list(pins_file.parent.glob(".uv-pins-*.tmp")) == []


def test_invalid_pins_json_and_cli_flags_fail_cleanly(
    uv_pins: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bad_file = tmp_path / "uv_pins.json"
    bad_file.write_text('{"version": "0.13.13"}\n', encoding="utf-8")

    assert uv_pins.main(["--check", "--pins", str(bad_file)]) == 1
    assert "schema mismatch" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        uv_pins.main(["--check", "--version", "0.14.0"])
    assert exc_info.value.code == 2
