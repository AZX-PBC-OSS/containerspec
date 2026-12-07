"""Behavioural unit tests for ``scripts/uv_pins.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "uv_pins.py"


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
    manifest_header_override: str | None = None
    api_digest_overrides: dict[str, str] | None = None
    omit_api_digests: bool = False

    @property
    def image_digest(self) -> str:
        return f"sha256:{hashlib.sha256(self.manifest_bytes).hexdigest()}"

    @property
    def sha256(self) -> dict[str, str]:
        return {
            target: hashlib.sha256(payload).hexdigest() for target, payload in self.tarballs.items()
        }


def _make_release(
    version: str,
    *,
    manifest_header_override: str | None = None,
    api_digest_overrides: dict[str, str] | None = None,
    omit_api_digests: bool = False,
) -> _UpstreamRelease:
    manifest = json.dumps(
        {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json", "v": version}
    ).encode("utf-8")
    tarballs = {
        target: f"fake-tarball-{version}-{target}".encode() for target in uv_pins.UV_TARGETS
    }
    return _UpstreamRelease(
        version=version,
        manifest_bytes=manifest,
        tarballs=tarballs,
        manifest_header_override=manifest_header_override,
        api_digest_overrides=api_digest_overrides,
        omit_api_digests=omit_api_digests,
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


def _install_fake_upstream(
    monkeypatch: pytest.MonkeyPatch,
    *,
    releases: dict[str, _UpstreamRelease],
    latest_version: str,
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
            return _FakeHTTPResponse(json.dumps({"tag_name": latest_version}).encode("utf-8"))

        for version, rel in releases.items():
            if url == f"https://ghcr.io/v2/astral-sh/uv/manifests/{version}":
                assert req_headers.get("authorization") == "Bearer anon-ghcr-token"
                assert "application/vnd.oci.image.index.v1+json" in req_headers.get("accept", "")
                header_digest = rel.manifest_header_override or rel.image_digest
                return _FakeHTTPResponse(
                    rel.manifest_bytes,
                    headers={"Docker-Content-Digest": header_digest},
                )

            if url == f"https://api.github.com/repos/astral-sh/uv/releases/tags/{version}":
                assets: list[dict[str, object]] = []
                for target in uv_pins.UV_TARGETS:
                    asset: dict[str, object] = {"name": f"uv-{target}.tar.gz"}
                    if not rel.omit_api_digests:
                        digest_hex = (
                            rel.api_digest_overrides[target]
                            if rel.api_digest_overrides and target in rel.api_digest_overrides
                            else rel.sha256[target]
                        )
                        asset["digest"] = f"sha256:{digest_hex}"
                    assets.append(asset)
                return _FakeHTTPResponse(json.dumps({"assets": assets}).encode("utf-8"))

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

        raise urllib.error.HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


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
    assert "OK: uv 0.13.13" in capsys.readouterr().out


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


def test_update_rewrites_all_pins_atomically_and_subsequent_check_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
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
    assert rc_update == 0

    updated_pins = uv_pins.read_committed_pins(renderers)
    assert updated_pins.version == "0.14.0"
    assert updated_pins.image_digest == rel_new.image_digest
    assert updated_pins.sha256 == rel_new.sha256
    assert 'return "preserved"' in renderers.read_text(encoding="utf-8")
    assert list(tmp_path.glob(".uv-pins-*.tmp")) == []

    rc_check = uv_pins.main(["--check", "--renderers", str(renderers)])
    assert rc_check == 0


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
    assert "tarballs verified" in capsys.readouterr().out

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
