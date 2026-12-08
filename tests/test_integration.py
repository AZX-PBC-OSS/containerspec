"""Real integration tests.

- ``CONTAINERSPEC_E2E=1`` exercises real Docker builds (``BuildKitBackend`` via
  ``docker buildx`` and ``DockerBackend`` via ``docker-py``) for images,
  Firecracker ext4 rootfs, and OCI tarballs.
- ``CONTAINERSPEC_BUILDAH_E2E=1`` exercises real daemonless ``BuildahBackend``
  builds (``TestBuildahIntegration``) for OCI tarballs and Firecracker ext4
  rootfs images without requiring a Docker daemon.

Image builds are not mocked — they verify the real build pipelines end-to-end.
Docker OCI and rootfs tests pin ``BuildKitBackend`` so they exercise the buildx
exporters even on hosts where Buildah is also installed.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import uuid
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from containerspec import BuildBackend, BuiltImage

pytestmark = pytest.mark.e2e

_DOCKER_CHECK_TIMEOUT_SECONDS = 15
_BUILDAH_CHECK_TIMEOUT_SECONDS = 15


def _ensure_docker_available() -> None:
    """Skip when the suite is not opted in; fail when it is but Docker is unusable."""
    if os.environ.get("CONTAINERSPEC_E2E") != "1":
        pytest.skip("set CONTAINERSPEC_E2E=1 to run integration tests")
    try:
        result = subprocess.run(
            ["docker", "info"],  # noqa: S607
            capture_output=True,
            timeout=_DOCKER_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"CONTAINERSPEC_E2E=1 but `docker info` could not run: {exc}")
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"CONTAINERSPEC_E2E=1 but `docker info` exited {result.returncode}: {detail}")


def _ensure_buildah_available() -> None:
    """Skip when Buildah E2E is not opted in; fail closed when it is but Buildah is unusable."""
    if os.environ.get("CONTAINERSPEC_BUILDAH_E2E") != "1":
        pytest.skip("Set CONTAINERSPEC_BUILDAH_E2E=1 to run Buildah integration tests")
    if shutil.which("buildah") is None:
        pytest.fail("CONTAINERSPEC_BUILDAH_E2E=1 but `buildah` is not on PATH")
    try:
        result = subprocess.run(
            ["buildah", "--version"],  # noqa: S607
            capture_output=True,
            timeout=_BUILDAH_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"CONTAINERSPEC_BUILDAH_E2E=1 but `buildah --version` could not run: {exc}")
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(
            f"CONTAINERSPEC_BUILDAH_E2E=1 but `buildah --version` exited {result.returncode}: {detail}"
        )


@pytest.fixture(autouse=True)
def _require_docker() -> None:
    """Gate every test in this module on the shared Docker availability check."""
    _ensure_docker_available()


class TestDockerAvailabilityGate:
    """The opt-in gate: unset skips, set fails when Docker cannot serve the suite."""

    @pytest.fixture(autouse=True)
    def _require_docker(self) -> None:
        """These tests exercise the gate, so they must not be gated by it."""

    def test_skips_without_contacting_docker_when_e2e_flag_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINERSPEC_E2E", raising=False)

        def unexpected_check(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Docker must not be contacted when the E2E suite is not opted in")

        monkeypatch.setattr(subprocess, "run", unexpected_check)
        with pytest.raises(pytest.skip.Exception, match="CONTAINERSPEC_E2E=1"):
            _ensure_docker_available()

    @pytest.mark.parametrize(
        "check_error",
        [
            FileNotFoundError("docker"),
            subprocess.TimeoutExpired(
                cmd=["docker", "info"], timeout=_DOCKER_CHECK_TIMEOUT_SECONDS
            ),
        ],
        ids=["docker-not-installed", "daemon-timeout"],
    )
    def test_fails_when_docker_availability_check_cannot_run(
        self, monkeypatch: pytest.MonkeyPatch, check_error: Exception
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")

        def raise_check_error(*_args: object, **_kwargs: object) -> None:
            raise check_error

        monkeypatch.setattr(subprocess, "run", raise_check_error)
        with pytest.raises(pytest.fail.Exception, match="could not run"):
            _ensure_docker_available()

    def test_fails_when_the_daemon_is_unreachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")
        unreachable = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["docker", "info"], returncode=1, stderr=unreachable.encode()
            ),
        )
        with pytest.raises(pytest.fail.Exception, match=unreachable):
            _ensure_docker_available()

    def test_checks_the_daemon_with_a_bounded_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")
        commands: list[object] = []
        check_timeouts: list[object] = []

        def record_check(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            commands.append(args[0])
            check_timeouts.append(kwargs.get("timeout"))
            return subprocess.CompletedProcess(args=["docker", "info"], returncode=0, stderr=b"")

        monkeypatch.setattr(subprocess, "run", record_check)
        _ensure_docker_available()

        assert commands == [["docker", "info"]]
        assert check_timeouts == [_DOCKER_CHECK_TIMEOUT_SECONDS]


class TestBuildahAvailabilityGate:
    """The Buildah opt-in gate: unset skips, set fails closed when Buildah is unusable."""

    @pytest.fixture(autouse=True)
    def _require_docker(self) -> None:
        """These tests exercise the Buildah gate directly."""

    def test_skips_without_contacting_buildah_when_flag_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINERSPEC_BUILDAH_E2E", raising=False)

        def unexpected_check(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Buildah must not be contacted when CONTAINERSPEC_BUILDAH_E2E is unset")

        monkeypatch.setattr(subprocess, "run", unexpected_check)
        with pytest.raises(pytest.skip.Exception, match="CONTAINERSPEC_BUILDAH_E2E=1"):
            _ensure_buildah_available()

    def test_fails_when_buildah_binary_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        with pytest.raises(pytest.fail.Exception, match="not on PATH"):
            _ensure_buildah_available()

    @pytest.mark.parametrize(
        "check_error",
        [
            FileNotFoundError("buildah"),
            subprocess.TimeoutExpired(
                cmd=["buildah", "--version"], timeout=_BUILDAH_CHECK_TIMEOUT_SECONDS
            ),
        ],
        ids=["exec-failed", "version-timeout"],
    )
    def test_fails_when_buildah_version_cannot_run(
        self, monkeypatch: pytest.MonkeyPatch, check_error: Exception
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/buildah")

        def raise_check_error(*_args: object, **_kwargs: object) -> None:
            raise check_error

        monkeypatch.setattr(subprocess, "run", raise_check_error)
        with pytest.raises(pytest.fail.Exception, match="could not run"):
            _ensure_buildah_available()

    def test_fails_when_buildah_version_exits_nonzero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/buildah")
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["buildah", "--version"], returncode=1, stderr=b"storage error"
            ),
        )
        with pytest.raises(pytest.fail.Exception, match="storage error"):
            _ensure_buildah_available()

    def test_fail_on_skip_exits_nonzero_when_buildah_e2e_flag_is_unset(self) -> None:
        env = os.environ.copy()
        env.pop("CONTAINERSPEC_BUILDAH_E2E", None)
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pytest",
                str(Path(__file__).resolve()),
                "-m",
                "buildah_e2e",
                "--fail-on-skip",
                "-q",
                "--no-header",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode != 0
        assert "--fail-on-skip" in result.stdout
        assert "skipped" in result.stdout


def _buildah_rmi(tag: str) -> None:
    subprocess.run(  # noqa: S603
        ["buildah", "rmi", "-f", tag],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


def _list_buildah_temp_images() -> set[str]:
    result = subprocess.run(
        ["buildah", "images", "--format", "{{.Name}}:{{.Tag}}"],  # noqa: S607
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah images` exited {result.returncode}: {detail}")
    return {
        line.strip()
        for line in result.stdout.decode(errors="replace").splitlines()
        if "containerspec-build:" in line
    }


def _buildah_container_names() -> set[str]:
    result = subprocess.run(
        ["buildah", "containers", "--format", "{{.ContainerName}}"],  # noqa: S607
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah containers` exited {result.returncode}: {detail}")
    return {
        line.strip() for line in result.stdout.decode(errors="replace").splitlines() if line.strip()
    }


def _buildah_cleanup_container(name: str) -> None:
    subprocess.run(  # noqa: S603
        ["buildah", "umount", name],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )
    subprocess.run(  # noqa: S603
        ["buildah", "rm", name],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


def _docker_run(tag: str, *cmd: str, timeout: int = 60) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603
        ["docker", "run", "--rm", tag, *cmd],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _docker_rmi(tag: str) -> None:
    subprocess.run(  # noqa: S603
        ["docker", "rmi", "-f", tag],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


class _FailOnRebuildBackend:
    """Backend double that fails immediately if a warm cache triggers a rebuild."""

    def __init__(self, *, supports_buildkit: bool = True) -> None:
        self._supports_buildkit = supports_buildkit

    @property
    def supports_buildkit(self) -> bool:
        return self._supports_buildkit

    async def solve_and_export(self, **kwargs: object) -> None:
        pytest.fail(f"Expected cache hit, but solve_and_export was invoked with {kwargs!r}")


def _default_buildkit_backend() -> BuildBackend:
    from containerspec import BuildKitBackend

    return BuildKitBackend(builder=os.environ.get("BUILDX_BUILDER") or None)


def _make_backend(backend_name: str) -> BuildBackend:
    from containerspec import DockerBackend

    if backend_name == "buildkit":
        return _default_buildkit_backend()
    if backend_name == "docker":
        return DockerBackend()
    raise ValueError(f"Unknown backend_name: {backend_name!r}")


def _normalize_tar_path(name: str) -> str:
    return PurePosixPath(name).as_posix().lstrip("/")


def _read_file_from_oci_tar(oci_path: Path, container_path: str) -> bytes | None:
    """Extract a file's bytes from an OCI image layout tarball's layer tars."""
    target = _normalize_tar_path(container_path)
    with tarfile.open(oci_path, "r:*") as outer:
        members = {_normalize_tar_path(m.name): m for m in outer.getmembers() if m.isfile()}

        def _read_blob(rel_path: str) -> bytes:
            member = members.get(rel_path)
            if member is None:
                pytest.fail(f"OCI tarball {oci_path} missing expected entry {rel_path!r}")
            extracted = outer.extractfile(member)
            if extracted is None:
                pytest.fail(f"OCI tarball {oci_path} entry {rel_path!r} is not readable")
            with extracted:
                return extracted.read()

        index = json.loads(_read_blob("index.json"))
        pending: list[dict[str, object]] = list(index.get("manifests", []))
        seen_digests: set[str] = set()

        while pending:
            desc = pending.pop(0)
            annotations = desc.get("annotations")
            if (
                isinstance(annotations, dict)
                and annotations.get("vnd.docker.reference.type") == "attestation-manifest"
            ):
                continue
            digest = desc.get("digest")
            if not isinstance(digest, str) or ":" not in digest or digest in seen_digests:
                continue
            seen_digests.add(digest)
            algo, hex_digest = digest.split(":", 1)
            doc = json.loads(_read_blob(f"blobs/{algo}/{hex_digest}"))

            if isinstance(doc.get("manifests"), list):
                pending.extend(m for m in doc["manifests"] if isinstance(m, dict))
                continue

            layers = doc.get("layers")
            if not isinstance(layers, list):
                continue
            for layer in reversed(layers):
                if not isinstance(layer, dict):
                    continue
                media_type = str(layer.get("mediaType", ""))
                if "tar" not in media_type:
                    continue
                layer_digest = layer.get("digest")
                if not isinstance(layer_digest, str) or ":" not in layer_digest:
                    continue
                layer_algo, layer_hex = layer_digest.split(":", 1)
                layer_bytes = _read_blob(f"blobs/{layer_algo}/{layer_hex}")
                with tarfile.open(fileobj=io.BytesIO(layer_bytes), mode="r:*") as layer_tar:
                    for entry in layer_tar.getmembers():
                        if entry.isfile() and _normalize_tar_path(entry.name) == target:
                            file_obj = layer_tar.extractfile(entry)
                            if file_obj is not None:
                                with file_obj:
                                    return file_obj.read()
    return None


def _find_debugfs() -> str:
    debugfs = shutil.which("debugfs")
    if debugfs is not None:
        return debugfs
    mke2fs = shutil.which("mke2fs")
    if mke2fs is not None:
        sibling = Path(mke2fs).with_name("debugfs")
        if sibling.is_file():
            return str(sibling)
    pytest.fail("debugfs not found on PATH (install e2fsprogs)")


class TestDockerTargetBuild:
    @pytest.mark.asyncio
    async def test_python_pip_build_and_run(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-pip")
            tag = built.tag
            assert tag.startswith("containerspec-test-pip:sha-")

            result = _docker_run(tag, "python", "-c", "import httpx; print('ok')")
            assert result.returncode == 0, result.stderr.decode()
            assert b"ok" in result.stdout

            built_again = await spec.build(
                "containerspec-test-pip",
                backend=_FailOnRebuildBackend(supports_buildkit=True),
            )
            assert built_again.tag == built.tag
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_python_uv_pip_build_and_run(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .uv_pip_install("httpx")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-uv")
            tag = built.tag
            assert tag.startswith("containerspec-test-uv:sha-")

            result = _docker_run(tag, "python", "-c", "import httpx; print('uv-ok')")
            assert result.returncode == 0, result.stderr.decode()
            assert b"uv-ok" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_node_nvm_build_and_run(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-nvm")
            tag = built.tag
            assert tag.startswith("containerspec-test-nvm:sha-")

            result = _docker_run(tag, "node", "--version", timeout=120)
            assert result.returncode == 0, result.stderr.decode()
            assert b"v22" in result.stdout

            result_ts = _docker_run(tag, "tsc", "--version", timeout=60)
            assert result_ts.returncode == 0, result_ts.stderr.decode()
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_rust_cargo_build_and_run(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates", "build-essential")
            .rust_install()
            .cargo_install("ripgrep")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-rust")
            tag = built.tag
            assert tag.startswith("containerspec-test-rust:sha-")

            result = _docker_run(tag, "rg", "--version", timeout=180)
            assert result.returncode == 0, result.stderr.decode()
            assert b"ripgrep" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_expose_and_cmd(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .expose(8000)
            .cmd(["python", "-c", "print('cmd-works')"])
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-cmd")
            tag = built.tag
            result = _docker_run(tag, timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert b"cmd-works" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestOciTargetBuild:
    @pytest.mark.asyncio
    async def test_oci_tarball_builds(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec, OciTarget

        marker = tmp_path / "oci-marker.txt"
        marker_bytes = b"containerspec-oci-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .copy(str(marker), "/etc/containerspec-oci-marker.txt")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        result = await spec.build(
            OciTarget(path=str(oci_path)),
            backend=_default_buildkit_backend(),
        )
        assert oci_path.exists()
        assert result.path == str(oci_path)
        assert (tmp_path / "image.tar.containerspec.json").exists()
        assert (
            _read_file_from_oci_tar(oci_path, "/etc/containerspec-oci-marker.txt") == marker_bytes
        )


class TestFirecrackerRootfsBuild:
    @pytest.mark.asyncio
    async def test_rootfs_alpine_builds(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        marker = tmp_path / "rootfs-marker.txt"
        marker_bytes = b"containerspec-rootfs-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("openrc")
            .copy(str(marker), "/etc/containerspec-rootfs-marker.txt")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        result = await spec.build(
            FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs"),
            backend=_default_buildkit_backend(),
        )
        assert rootfs_path.exists()
        assert result.path == str(rootfs_path)
        assert (tmp_path / "rootfs.ext4.containerspec.json").exists()

        cat_result = subprocess.run(  # noqa: S603
            [
                _find_debugfs(),
                "-R",
                "cat /etc/containerspec-rootfs-marker.txt",
                str(rootfs_path),
            ],
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert cat_result.returncode == 0, cat_result.stderr.decode(errors="replace")
        assert cat_result.stdout == marker_bytes

    @pytest.mark.asyncio
    async def test_rootfs_second_build_skips(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("openrc")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs")
        first = await spec.build(target, backend=_default_buildkit_backend())
        first_inode = os.stat(rootfs_path).st_ino
        second = await spec.build(target, backend=_FailOnRebuildBackend(supports_buildkit=True))
        assert first.hash == second.hash
        assert first.path == second.path
        assert os.stat(rootfs_path).st_ino == first_inode


class TestConcurrentBuilds:
    @pytest.mark.asyncio
    async def test_concurrent_different_specs(self) -> None:
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("rich")
            .entrypoint([])
        )

        task_a: asyncio.Task[BuiltImage] | None = None
        task_b: asyncio.Task[BuiltImage] | None = None
        try:
            async with asyncio.TaskGroup() as tg:
                task_a = tg.create_task(spec_a.build("containerspec-test-conc-a"))
                task_b = tg.create_task(spec_b.build("containerspec-test-conc-b"))

            built_a = task_a.result()
            built_b = task_b.result()
            assert built_a.tag != built_b.tag

            result_a = _docker_run(built_a.tag, "python", "-c", "import httpx; print('a')")
            assert result_a.returncode == 0, result_a.stderr.decode()
            result_b = _docker_run(built_b.tag, "python", "-c", "import rich; print('b')")
            assert result_b.returncode == 0, result_b.stderr.decode()
        finally:
            for task in (task_a, task_b):
                if (
                    task is not None
                    and task.done()
                    and not task.cancelled()
                    and task.exception() is None
                ):
                    _docker_rmi(task.result().tag)


class TestRootlessBuild:
    @pytest.mark.asyncio
    async def test_rootless_python_build_runs_as_user(self) -> None:
        """Build a rootless image: user 1000, chown HF_HOME, verify `whoami` returns the user."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .env({"HF_HOME": "/home/warden/.cache/huggingface"})
            .user(uid=1000, gid=1000, name="warden")
            .chown("/home/warden/.cache/huggingface")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-rootless")
            tag = built.tag

            result = _docker_run(tag, "whoami", timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert b"warden" in result.stdout

            result2 = _docker_run(tag, "python", "-c", "import httpx; print('ok')", timeout=30)
            assert result2.returncode == 0, result2.stderr.decode()

            result3 = _docker_run(
                tag,
                "python",
                "-c",
                "import os; print(os.environ.get('HF_HOME')); os.makedirs(os.environ['HF_HOME'], exist_ok=True); print('writable')",
                timeout=30,
            )
            assert result3.returncode == 0, result3.stderr.decode()
            assert b"/home/warden/.cache/huggingface" in result3.stdout
            assert b"writable" in result3.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestRootlessToolInstalls:
    """Verify tool installers remain executable by non-root users via resolved paths."""

    @pytest.mark.asyncio
    async def test_uv_managed_python_runs_as_non_root(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-uv-rootless")
            tag = built.tag

            result = _docker_run(tag, "whoami", timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert b"app" in result.stdout

            result2 = _docker_run(tag, "/opt/venv/bin/python", "-c", "print('venv-ok')", timeout=30)
            assert result2.returncode == 0, result2.stderr.decode()
            assert b"venv-ok" in result2.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_before_user(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-nvm-rootless-before")
            tag = built.tag

            result = _docker_run(tag, "/usr/local/bin/node", "--version", timeout=120)
            assert result.returncode == 0, result.stderr.decode()
            assert b"v22" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_after_user(self) -> None:
        """nvm_install() called after .user(): global /usr/local/bin symlinks are
        unreachable (root-owned), so node must land somewhere the user owns and
        can add to their own PATH — and npm's global prefix must follow suit so
        a later npm_install() doesn't try to write into /usr/local either."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates")
            .user(uid=1000, gid=1000, name="app")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-nvm-rootless-after")
            tag = built.tag

            result = _docker_run(tag, "node", "--version", timeout=120)
            assert result.returncode == 0, result.stderr.decode()
            assert b"v22" in result.stdout

            result_ts = _docker_run(tag, "tsc", "--version", timeout=60)
            assert result_ts.returncode == 0, result_ts.stderr.decode()
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_rust_cargo_runs_as_non_root_when_installed_before_user(self) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates", "build-essential")
            .rust_install()
            .cargo_install("ripgrep")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-rust-rootless")
            tag = built.tag

            result = _docker_run(tag, "/opt/cargo/bin/rg", "--version", timeout=180)
            assert result.returncode == 0, result.stderr.decode()
            assert b"ripgrep" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_pnpm_install_builds_and_runs_as_non_root(self) -> None:
        """pnpm_install() used to fail the build outright: `pnpm add -g` errors
        with "configured global bin directory ... is not in PATH" unless
        PNPM_HOME is set and exported to PATH first."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .pnpm_install("cowsay")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-pnpm-rootless")
            tag = built.tag

            result = _docker_run(tag, "/opt/pnpm/bin/cowsay", "hi", timeout=60)
            assert result.returncode == 0, result.stderr.decode()
            assert b"hi" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_yarn_install_builds_and_runs(self) -> None:
        """yarn_install() assumed yarn was already on PATH, but nvm-installed
        node doesn't bundle yarn (only official node Docker images do via
        corepack) — `yarn global add` failed with "executable file not
        found". Must bootstrap yarn via npm first."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .yarn_install("cowsay")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-yarn")
            tag = built.tag

            result = _docker_run(tag, "cowsay", "hi", timeout=60)
            assert result.returncode == 0, result.stderr.decode()
            assert b"hi" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestAlpineBuild:
    @pytest.mark.asyncio
    async def test_alpine_apk_build_and_run(self) -> None:
        """Build an Alpine image with apk_install, verify packages are present."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("jq", "curl")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build("containerspec-test-alpine")
            tag = built.tag

            result = _docker_run(tag, "jq", "--version", timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert b"jq" in result.stdout

            result2 = _docker_run(tag, "curl", "--version", timeout=30)
            assert result2.returncode == 0, result2.stderr.decode()
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestCacheConsistency:
    @pytest.mark.asyncio
    async def test_same_spec_different_instance_same_tag(self) -> None:
        """Two independently constructed specs with same layers produce same tag and hit cache."""
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .entrypoint([])
        )
        assert spec_a.tag("test", client=None) == spec_b.tag("test", client=None)

        tag: str | None = None
        try:
            built_a = await spec_a.build("containerspec-test-cache")
            tag = built_a.tag
            built_b = await spec_b.build(
                "containerspec-test-cache",
                backend=_FailOnRebuildBackend(supports_buildkit=True),
            )
            assert built_a.tag == built_b.tag
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestMultiStageBuild:
    @pytest.mark.asyncio
    async def test_multistage_node_nginx(self, tmp_path: Path) -> None:
        """Build a multi-stage image: node builder compiles, nginx serves."""
        from containerspec import ImageSpec

        index_html = tmp_path / "index.html"
        index_html.write_text("<h1>Hello from containerspec</h1>")

        builder = (
            ImageSpec.from_registry("node:22-slim", pin_digest=False)
            .workdir("/app")
            .copy(str(index_html), "/app/dist/index.html")
        )
        stage = builder.with_stage("builder")

        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
            .entrypoint(["nginx", "-g", "daemon off;"])
        )
        tag: str | None = None
        try:
            built = await runtime.build("containerspec-test-multistage")
            tag = built.tag
            assert tag.startswith("containerspec-test-multistage:sha-")

            result = subprocess.run(  # noqa: S603
                [  # noqa: S607
                    "docker",
                    "run",
                    "--rm",
                    "--entrypoint",
                    "",
                    tag,
                    "cat",
                    "/usr/share/nginx/html/index.html",
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            assert result.returncode == 0, result.stderr.decode()
            assert b"Hello from containerspec" in result.stdout
        finally:
            if tag is not None:
                _docker_rmi(tag)


class TestPortableAndExpressiveBuilds:
    """End-to-end acceptance tests for portable rendering, non-root bootstrap,
    staged build contexts, and Dockerfile directives against a real Docker daemon.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    @pytest.mark.parametrize(
        ("filename", "content"),
        [
            pytest.param("artifact[1].whl", b"literal-bracket\n", id="bracket"),
            pytest.param("wheel*.whl", b"literal-star\n", id="star"),
            pytest.param("package?.whl", b"literal-question-mark\n", id="question-mark"),
            pytest.param("weird[*]?.txt", b"literal-mixed\n", id="mixed"),
        ],
    )
    async def test_staged_literal_glob_filename_is_copied_verbatim(
        self, tmp_path: Path, backend_name: str, filename: str, content: bytes
    ) -> None:
        """A real file named with glob syntax must arrive under that exact name.

        Staging gives every ``copy()`` source its own ``ctx_<hash>/`` directory,
        so no decoy can sit beside the source inside the build context and a
        glob that over-matches has nothing else to select. The load-bearing
        assertion is therefore that the image holds exactly the literal file,
        under its literal name, with its exact bytes: an unresolvable escape
        fails the BuildKit build outright, while the exact-content assertion
        catches any classic-builder mismatch. Both builders accept the emitted
        spelling.
        """
        from containerspec import BuildError, ImageSpec

        source = tmp_path / filename
        source.write_bytes(content)
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy(str(source), "/app/")
            .entrypoint([])
        )
        tag: str | None = None
        saved_path: str | None = None
        try:
            try:
                built = await spec.build(
                    f"containerspec-test-literal-glob-{uuid.uuid4().hex[:8]}",
                    backend=_make_backend(backend_name),
                )
            except BuildError as exc:
                saved_path = exc.dockerfile_path
                raise
            tag = built.tag

            listing = _docker_run(tag, "ls", "-A", "/app", timeout=30)
            assert listing.returncode == 0, listing.stderr.decode()
            assert listing.stdout.decode().splitlines() == [filename]

            result = _docker_run(tag, "cat", f"/app/{filename}", timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert result.stdout == content
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_portable_docker_backend_env_healthcheck_and_switch_user(self) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"LITERAL": "price$50"})
            .env({"PATH": "/custom/bin:$PATH"}, expand=True)
            .healthcheck(["sh", "-c", "exit 0"], interval="30s", timeout="5s", retries=2)
            .switch_user("nobody")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                "containerspec-test-portable-directives",
                backend=DockerBackend(),
            )
            tag = built.tag
            assert built.uid is None

            env_result = _docker_run(tag, "env", timeout=30)
            assert env_result.returncode == 0, env_result.stderr.decode()
            env_map = dict(
                line.split("=", 1)
                for line in env_result.stdout.decode().splitlines()
                if "=" in line
            )
            assert env_map.get("LITERAL") == "price$50"
            path_value = env_map.get("PATH", "")
            assert path_value.startswith("/custom/bin:")
            assert "/usr/bin" in path_value.split(":")

            user_result = _docker_run(tag, "id", "-un", timeout=30)
            assert user_result.returncode == 0, user_result.stderr.decode()
            assert user_result.stdout.decode().strip() == "nobody"

            inspect_result = subprocess.run(  # noqa: S603
                ["docker", "inspect", tag],  # noqa: S607
                capture_output=True,
                timeout=30,
                check=False,
            )
            assert inspect_result.returncode == 0, inspect_result.stderr.decode()
            inspect_data = json.loads(inspect_result.stdout.decode())
            healthcheck = inspect_data[0]["Config"]["Healthcheck"]
            assert healthcheck["Test"] == ["CMD", "sh", "-c", "exit 0"]
            assert healthcheck["Interval"] == 30_000_000_000
            assert healthcheck["Timeout"] == 5_000_000_000
            assert healthcheck["Retries"] == 2
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    async def test_alpine_portable_add_python_first_layer(self) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .add_python("3.12")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                "containerspec-test-alpine-python",
                backend=DockerBackend(),
            )
            tag = built.tag

            result = _docker_run(
                tag,
                "/opt/venv/bin/python",
                "-c",
                "import sys; print(sys.version_info[:2])",
                timeout=60,
            )
            assert result.returncode == 0, result.stderr.decode()
            assert result.stdout.decode().strip() == "(3, 12)"
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_non_root_add_python(self, backend_name: str) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                f"containerspec-test-nonroot-python-{backend_name}",
                backend=_make_backend(backend_name),
            )
            tag = built.tag

            whoami_result = _docker_run(tag, "whoami", timeout=30)
            assert whoami_result.returncode == 0, whoami_result.stderr.decode()
            assert whoami_result.stdout.decode().strip() == "app"

            pkg_result = _docker_run(
                tag,
                "python",
                "-c",
                "import packaging, sys; print(sys.prefix, packaging.__name__)",
                timeout=60,
            )
            assert pkg_result.returncode == 0, pkg_result.stderr.decode()
            assert pkg_result.stdout.decode().strip() == "/home/app/.venv packaging"
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_staged_multisource_ignore_symlinks_and_chown(
        self, tmp_path: Path, backend_name: str
    ) -> None:
        from containerspec import ImageSpec

        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "keep.txt").write_text("keep\n")
        pycache_dir = src_dir / "__pycache__"
        pycache_dir.mkdir()
        (pycache_dir / "skip.pyc").write_bytes(b"pyc")
        sub_dir = src_dir / "sub"
        sub_dir.mkdir()
        (sub_dir / "a.py").write_text("a = 1\n")
        deep_dir = sub_dir / "deep"
        deep_dir.mkdir()
        (deep_dir / "b.py").write_text("b = 2\n")
        build_dir = src_dir / "build"
        build_dir.mkdir()
        (build_dir / "artifact.o").write_bytes(b"obj")
        scripts_dir = src_dir / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "build").write_text("run-build\n")
        (src_dir / "link.txt").symlink_to("keep.txt")

        extra = tmp_path / "extra.txt"
        extra.write_text("extra\n")
        extra2 = tmp_path / "extra2.txt"
        extra2.write_text("extra2\n")

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, distro="alpine")
            .user(uid=1000, gid=1000, name="app")
            .copy(
                str(src_dir),
                "/app",
                chown="1000:1000",
                ignore=("__pycache__", "sub/*.py", "build/"),
            )
            .copy([str(extra), str(extra2)], "/extra/", chown="1000:1000")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                f"containerspec-test-staged-copy-{backend_name}",
                backend=_make_backend(backend_name),
            )
            tag = built.tag

            check_script = (
                'echo "keep_exists=$(test -f /app/keep.txt && echo yes || echo no)"\n'
                'echo "keep_owner=$(stat -c %u:%g /app/keep.txt)"\n'
                'echo "pycache_exists=$(test -e /app/__pycache__ && echo yes || echo no)"\n'
                'echo "sub_a_exists=$(test -e /app/sub/a.py && echo yes || echo no)"\n'
                'echo "sub_deep_b_exists=$(test -f /app/sub/deep/b.py && echo yes || echo no)"\n'
                'echo "build_dir_exists=$(test -e /app/build && echo yes || echo no)"\n'
                'echo "scripts_build_exists=$(test -f /app/scripts/build && echo yes || echo no)"\n'
                'echo "scripts_build_content=$(cat /app/scripts/build)"\n'
                'echo "link_is_symlink=$(test -L /app/link.txt && echo yes || echo no)"\n'
                'echo "link_target=$(readlink /app/link.txt)"\n'
                'echo "extra_exists=$(test -f /extra/extra.txt && echo yes || echo no)"\n'
                'echo "extra_owner=$(stat -c %u:%g /extra/extra.txt)"\n'
                'echo "extra2_exists=$(test -f /extra/extra2.txt && echo yes || echo no)"\n'
                'echo "extra2_owner=$(stat -c %u:%g /extra/extra2.txt)"\n'
            )
            result = _docker_run(tag, "sh", "-c", check_script, timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            checks = dict(
                line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line
            )
            assert checks["keep_exists"] == "yes"
            assert checks["keep_owner"] == "1000:1000"
            assert checks["pycache_exists"] == "no"
            assert checks["sub_a_exists"] == "no"
            assert checks["sub_deep_b_exists"] == "yes"
            assert checks["build_dir_exists"] == "no"
            assert checks["scripts_build_exists"] == "yes"
            assert checks["scripts_build_content"] == "run-build"
            assert checks["link_is_symlink"] == "yes"
            assert checks["link_target"] == "keep.txt"
            assert checks["extra_exists"] == "yes"
            assert checks["extra_owner"] == "1000:1000"
            assert checks["extra2_exists"] == "yes"
            assert checks["extra2_owner"] == "1000:1000"
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_arg_literal_dollar_and_expand(self, backend_name: str) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .arg("LITERAL", "abc$def")
            .arg("BASE", "/opt")
            .arg("SUB", "$BASE/app", expand=True)
            .env({"OUT_LITERAL": "$LITERAL", "OUT_SUB": "$SUB"}, expand=True)
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                f"containerspec-test-arg-expand-{backend_name}",
                backend=_make_backend(backend_name),
            )
            tag = built.tag

            env_result = _docker_run(tag, "env", timeout=30)
            assert env_result.returncode == 0, env_result.stderr.decode()
            env_map = dict(
                line.split("=", 1)
                for line in env_result.stdout.decode().splitlines()
                if "=" in line
            )
            assert env_map.get("OUT_LITERAL") == "abc$def"
            assert env_map.get("OUT_SUB") == "/opt/app"
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_env_and_arg_apostrophes_survive_real_build(self, backend_name: str) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .arg("BASE", "ok")
            .arg("ARG_ODD", "don't")
            .arg("ARG_BAL", "a'b'c")
            .arg("ARG_LIT", "it's$BASE")
            .arg("ARG_EXP", "it's$BASE", expand=True)
            .env(
                {
                    "ENV_ODD": "don't",
                    "ENV_BAL": "a'b'c",
                    "ENV_LIT": "it's$BASE",
                }
            )
            .env(
                {
                    "ENV_EXP": "it's$BASE",
                    "FROM_ARG_ODD": "$ARG_ODD",
                    "FROM_ARG_BAL": "$ARG_BAL",
                    "FROM_ARG_LIT": "$ARG_LIT",
                    "FROM_ARG_EXP": "$ARG_EXP",
                },
                expand=True,
            )
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await spec.build(
                f"containerspec-test-apostrophes-{backend_name}",
                backend=_make_backend(backend_name),
            )
            tag = built.tag

            env_result = _docker_run(tag, "env", timeout=30)
            assert env_result.returncode == 0, env_result.stderr.decode()
            env_map = dict(
                line.split("=", 1)
                for line in env_result.stdout.decode().splitlines()
                if "=" in line
            )
            assert env_map.get("ENV_ODD") == "don't"
            assert env_map.get("ENV_BAL") == "a'b'c"
            assert env_map.get("ENV_LIT") == "it's$BASE"
            assert env_map.get("ENV_EXP") == "it'sok"
            assert env_map.get("FROM_ARG_ODD") == "don't"
            assert env_map.get("FROM_ARG_BAL") == "a'b'c"
            assert env_map.get("FROM_ARG_LIT") == "it's$BASE"
            assert env_map.get("FROM_ARG_EXP") == "it'sok"
        finally:
            if tag is not None:
                _docker_rmi(tag)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_user_creation_is_idempotent_and_fails_loudly_on_uid_conflict(
        self, base: str, distro: str
    ) -> None:
        from containerspec import BuildError, ImageSpec

        idempotent_spec = (
            ImageSpec.from_registry(base, pin_digest=False, distro=distro)
            .user(uid=1050, gid=1050, name="app")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="app")
            .entrypoint([])
        )
        tag: str | None = None
        try:
            built = await idempotent_spec.build(
                f"containerspec-test-user-idem-{distro}",
                backend=_default_buildkit_backend(),
            )
            tag = built.tag
            id_result = _docker_run(tag, "sh", "-c", "id -u && id -g && test -d /home/app")
            assert id_result.returncode == 0, id_result.stderr.decode()
            assert id_result.stdout.decode().splitlines() == ["1050", "1050"]
        finally:
            if tag is not None:
                _docker_rmi(tag)

        conflict_spec = (
            ImageSpec.from_registry(base, pin_digest=False, distro=distro)
            .user(uid=1050, gid=1050, name="first")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="second")
            .entrypoint([])
        )
        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await conflict_spec.build(
                    f"containerspec-test-user-conflict-{distro}",
                    backend=_default_buildkit_backend(),
                )
            saved_path = exc_info.value.dockerfile_path
            cause = exc_info.value.__cause__
            assert isinstance(cause, BuildError)
            assert cause.stderr and "1050" in cause.stderr
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_failed_build_redacts_echoed_env_and_arg_secrets(
        self, backend_name: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec import BuildError, ImageSpec

        env_secret = f"docker-e2e-env-secret-{uuid.uuid4().hex[:10]}"
        arg_secret = f"docker-e2e-arg-secret-{uuid.uuid4().hex[:10]}"
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"ENV_SECRET": env_secret})
            .arg("ARG_SECRET", arg_secret)
            .run_commands('echo "leak=$ENV_SECRET:$ARG_SECRET" >&2; exit 19')
        )

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(
                    f"containerspec-test-redact-{backend_name}",
                    backend=_make_backend(backend_name),
                )

            err = exc_info.value
            saved_path = err.dockerfile_path
            cause = err.__cause__
            assert isinstance(cause, BuildError)
            assert err.stderr is not None and "<redacted>" in err.stderr
            assert cause.stderr is not None and "<redacted>" in cause.stderr
            for secret in (env_secret, arg_secret):
                assert secret not in str(err)
                assert secret not in str(cause)
                assert secret not in (err.stderr or "")
                assert secret not in (cause.stderr or "")
                for rec in caplog.records:
                    assert secret not in rec.getMessage()
                    for field in ("cmd", "error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)


@pytest.mark.buildah_e2e
class TestBuildahIntegration:
    """Real daemonless Buildah builds gated behind CONTAINERSPEC_BUILDAH_E2E=1."""

    @pytest.fixture(autouse=True)
    def _require_docker(self) -> None:
        """Gate Buildah integration tests on Buildah rather than Docker."""
        _ensure_buildah_available()

    @pytest.mark.asyncio
    async def test_buildah_oci_tarball_builds_and_caches(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        marker = tmp_path / "buildah-oci-marker.txt"
        marker_bytes = b"containerspec-buildah-oci-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-oci-marker.txt")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(target, backend=backend)
            assert oci_path.exists()
            assert result.path == str(oci_path)
            assert (tmp_path / "image.tar.containerspec.json").exists()
            assert (
                _read_file_from_oci_tar(oci_path, "/etc/containerspec-buildah-oci-marker.txt")
                == marker_bytes
            )

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )

            cached = await spec.build(
                target,
                backend=_FailOnRebuildBackend(supports_buildkit=backend.supports_buildkit),
            )
            assert cached.hash == result.hash
            assert cached.path == result.path
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_rootfs_builds_and_leaves_no_working_containers(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, FirecrackerRootfsTarget, ImageSpec

        if shutil.which("mke2fs") is None:
            pytest.fail(
                "CONTAINERSPEC_BUILDAH_E2E=1 but `mke2fs` not found on PATH (install e2fsprogs)"
            )
        debugfs = _find_debugfs()

        marker = tmp_path / "buildah-rootfs-marker.txt"
        marker_bytes = b"containerspec-buildah-rootfs-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-rootfs-marker.txt")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64, converter="mke2fs")
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        try:
            result = await spec.build(target, backend=backend)
            assert rootfs_path.exists()
            assert result.path == str(rootfs_path)
            assert (tmp_path / "rootfs.ext4.containerspec.json").exists()

            cat_result = subprocess.run(  # noqa: S603
                [
                    debugfs,
                    "-R",
                    "cat /etc/containerspec-buildah-rootfs-marker.txt",
                    str(rootfs_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            assert cat_result.returncode == 0, cat_result.stderr.decode(errors="replace")
            assert cat_result.stdout == marker_bytes

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )

            containers_after = _buildah_container_names()
            leaked_export = sorted(
                name
                for name in (containers_after - containers_before)
                if name.startswith("containerspec-export-")
            )
            leaked_any = sorted(containers_after - containers_before)
            assert not leaked_export, (
                f"Buildah leaked containerspec-export-* working containers: {leaked_export}"
            )
            assert not leaked_any, f"Buildah leaked working containers: {leaked_any}"
        finally:
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_failed_bud_redacts_secrets_and_leaves_no_artifacts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec import BuildahBackend, BuildError, ImageSpec, OciTarget

        env_secret = f"buildah-e2e-env-secret-{uuid.uuid4().hex[:10]}"
        arg_secret = f"buildah-e2e-arg-secret-{uuid.uuid4().hex[:10]}"
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .env({"ENV_SECRET": env_secret})
            .arg("ARG_SECRET", arg_secret)
            .run_commands('echo "leak=$ENV_SECRET:$ARG_SECRET" >&2; exit 17')
        )
        target = OciTarget(path=str(tmp_path / "fail.tar"))
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(target, backend=BuildahBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            cause = err.__cause__
            assert isinstance(cause, BuildError)
            for secret in (env_secret, arg_secret):
                assert secret not in str(err)
                assert secret not in str(cause)
                assert secret not in (err.stderr or "")
                assert secret not in (cause.stderr or "")
                for rec in caplog.records:
                    assert secret not in rec.getMessage()
                    for field in ("cmd", "error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)

            assert not [
                r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
            ]
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_cancelled_bud_logs_cancelled_and_leaves_no_artifacts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = ImageSpec.from_registry(
            "docker.io/library/alpine:3.20", pin_digest=False
        ).run_commands("sleep 60")
        target = OciTarget(path=str(tmp_path / "cancel.tar"))
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()

        bud_started = asyncio.Event()

        class _BudStartObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.buildah.bud.run":
                    bud_started.set()

        observer = _BudStartObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.INFO, logger="containerspec"):
                task = asyncio.create_task(spec.build(target, backend=BuildahBackend()))
                await asyncio.wait_for(bud_started.wait(), timeout=30)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60)

            assert [r for r in caplog.records if r.message == "containerspec.build.cancelled"]
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            assert not sorted(_buildah_container_names() - containers_before)
        finally:
            cs_logger.removeHandler(observer)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_cancelled_rootfs_export_cleans_up_mount_container_and_temp_image(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildahBackend, FirecrackerRootfsTarget, ImageSpec

        if shutil.which("mke2fs") is None:
            pytest.fail(
                "CONTAINERSPEC_BUILDAH_E2E=1 but `mke2fs` not found on PATH (install e2fsprogs)"
            )

        cp_started = tmp_path / "cp_started"
        bindir = tmp_path / "bin"
        bindir.mkdir()
        cp_wrapper = bindir / "cp"
        cp_wrapper.write_text(f"#!/bin/sh\ntouch {cp_started}\nexec sleep 60\n", encoding="utf-8")
        cp_wrapper.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")

        spec = ImageSpec.from_registry(
            "docker.io/library/alpine:3.20", pin_digest=False
        ).entrypoint([])
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="mke2fs"
        )
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(spec.build(target, backend=BuildahBackend()))
                loop = asyncio.get_running_loop()
                deadline = loop.time() + 60.0
                while not cp_started.exists():
                    if task.done():
                        await task
                    if loop.time() >= deadline:
                        task.cancel()
                        pytest.fail("cp wrapper was not invoked within 60s")
                    await asyncio.sleep(0.05)

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60)

            assert not [
                r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
            ]
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
        finally:
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    def test_buildah_umount_without_mount_contract(self) -> None:
        container_name = f"containerspec-contract-{uuid.uuid4().hex[:12]}"
        try:
            created = subprocess.run(  # noqa: S603
                ["buildah", "from", "--name", container_name, "docker.io/library/alpine:3.20"],  # noqa: S607
                capture_output=True,
                timeout=60,
                check=False,
            )
            assert created.returncode == 0, created.stderr.decode(errors="replace")

            umounted = subprocess.run(  # noqa: S603
                ["buildah", "umount", container_name],  # noqa: S607
                capture_output=True,
                timeout=30,
                check=False,
            )
            if umounted.returncode != 0:
                stderr_text = umounted.stderr.decode(errors="replace").lower()
                assert "not mounted" in stderr_text, stderr_text
        finally:
            _buildah_cleanup_container(container_name)
