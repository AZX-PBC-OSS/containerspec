"""Real daemonless Buildah builds, gated behind ``CONTAINERSPEC_BUILDAH_E2E=1``.

Every case runs serially because the assertions inspect global Buildah
container, image, and mount inventories.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import platform
import shutil
import signal
import subprocess
import uuid
from pathlib import Path

import pytest

from tests.conftest import assert_no_secret_in_logs, export_staging_dirs, log_records
from tests.integration.helpers import (
    _debugfs_cat,
    _debugfs_stat,
    _ensure_buildah_available,
    _FailOnRebuildBackend,
    _find_debugfs,
    _read_file_from_oci_tar,
    _unlink_if_present,
    _xdist_worker_count,
)

pytestmark = [pytest.mark.buildah_e2e, pytest.mark.usefixtures("_require_buildah")]


@pytest.fixture(scope="session")
def _require_buildah(request: pytest.FixtureRequest) -> None:
    """Gate the Buildah integration module on one Buildah availability check per session and require serial execution."""
    _ensure_buildah_available(worker_count=_xdist_worker_count(request.config))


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


def _buildah_mount_entries() -> set[str]:
    """Return Buildah's mounted-container entries, entering a user namespace when rootless."""
    cmd = ["buildah", "mount"]
    if os.geteuid() != 0:
        cmd = ["buildah", "unshare", "--", *cmd]
    result = subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah mount` exited {result.returncode}: {detail}")
    return {
        line.strip() for line in result.stdout.decode(errors="replace").splitlines() if line.strip()
    }


def _native_buildah_platform() -> str:
    """Return the host platform in the ``os/arch`` spelling Buildah accepts."""
    machine = platform.machine().lower()
    architecture = {"x86_64": "amd64", "aarch64": "arm64", "armv7l": "arm/v7"}.get(machine, machine)
    return f"linux/{architecture}"


class TestBuildahIntegration:
    """Real daemonless Buildah builds gated behind CONTAINERSPEC_BUILDAH_E2E=1."""

    @pytest.mark.asyncio
    async def test_buildah_oci_tarball_builds_and_caches(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, CacheMount, ImageSpec, OciTarget

        marker = tmp_path / "buildah-oci-marker.txt"
        marker_bytes = b"containerspec-buildah-oci-ok\n"
        marker.write_bytes(marker_bytes)

        script = tmp_path / "run.sh"
        script.write_text("#!/bin/sh\necho buildah-chmod-ok\n")
        script.chmod(0o644)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-oci-marker.txt")
            .copy(str(script), "/usr/local/bin/run.sh", chmod="755")
            .run_commands(
                "echo cached > /var/cache/app/marker",
                "test -s /var/cache/app/marker",
                "stat -c %a /usr/local/bin/run.sh > /etc/chmod-mode.txt",
                mounts=[CacheMount("/var/cache/app")],
            )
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
            assert _read_file_from_oci_tar(oci_path, "/etc/chmod-mode.txt") == b"755\n"
            assert _read_file_from_oci_tar(oci_path, "/var/cache/app/marker") is None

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
    async def test_buildah_staged_dockerignore_does_not_refilter_selected_context_sources(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        repo = tmp_path / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "app.py").write_text("print('app-ok')\n", encoding="utf-8")
        (repo / "debug.log").write_text("included-debug-log\n", encoding="utf-8")
        (repo / "scripts" / "run.sh").write_text("#!/bin/sh\necho script-ok\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\nscripts\n", encoding="utf-8")

        spec = (
            ImageSpec.from_registry(
                "docker.io/library/alpine:3.20", pin_digest=False, context_dir=repo
            )
            .copy(".", "/app", ignore=())
            .copy("scripts", "/scripts")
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
            assert _read_file_from_oci_tar(oci_path, "/app/app.py") == b"print('app-ok')\n"
            assert _read_file_from_oci_tar(oci_path, "/app/debug.log") == b"included-debug-log\n"
            assert (
                _read_file_from_oci_tar(oci_path, "/scripts/run.sh")
                == b"#!/bin/sh\necho script-ok\n"
            )
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_bind_mount_with_rw_writes_without_baking_the_source_into_the_oci_tar(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BindMount, BuildahBackend, ImageSpec, OciTarget

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        (scratch / "seed.txt").write_text("seed\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "printf 'written-during-run\\n' > /scratch/written.txt && "
                'test "$(cat /scratch/written.txt)" = written-during-run && '
                "printf 'buildah-rw-bind-ok\\n' > /etc/bind-mount-rw.txt",
                mounts=[BindMount("/scratch", source=str(scratch), rw=True)],
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            await spec.build(OciTarget(path=str(oci_path)), backend=backend)

            assert _read_file_from_oci_tar(oci_path, "/etc/bind-mount-rw.txt") == (
                b"buildah-rw-bind-ok\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/scratch/written.txt") is None
            assert _read_file_from_oci_tar(oci_path, "/scratch/seed.txt") is None
            assert not (scratch / "written.txt").exists()
            assert (scratch / "seed.txt").read_text(encoding="utf-8") == "seed\n"

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_forwards_build_args_and_the_native_platform(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        native_platform = _native_buildah_platform()
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .arg("GREETING", "world")
            .run_commands('echo "hello $GREETING" > /etc/greeting')
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(
                target,
                backend=backend,
                build_args={"GREETING": "containerspec"},
                platform=native_platform,
            )

            assert (
                result.hash
                == spec.content_hash(
                    build_args={"GREETING": "containerspec"}, platform=native_platform
                )[:16]
            )
            assert _read_file_from_oci_tar(oci_path, "/etc/greeting") == b"hello containerspec\n"
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_oci_tarball_executes_run_script_shell_and_stopsignal(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .stopsignal("SIGQUIT")
            .shell(["/bin/sh", "-eu", "-c"])
            .run_script(
                "first=buildah\n"
                "# comment inside heredoc\n"
                "second=heredoc\n"
                'printf "%s:%s\\n" "$first" "$second" > /etc/buildah-script.txt\n'
            )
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
            assert _read_file_from_oci_tar(oci_path, "/etc/buildah-script.txt") == (
                b"buildah:heredoc\n"
            )
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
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
        _find_debugfs()

        marker = tmp_path / "buildah-rootfs-marker.txt"
        marker_bytes = b"containerspec-buildah-rootfs-ok\n"
        marker.write_bytes(marker_bytes)
        restricted = tmp_path / "buildah-rootfs-restricted.txt"
        restricted_bytes = b"containerspec-buildah-rootfs-restricted\n"
        restricted.write_bytes(restricted_bytes)
        restricted.chmod(0o600)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-rootfs-marker.txt")
            .copy(
                str(restricted),
                "/etc/containerspec-buildah-rootfs-restricted.txt",
                chown="1000:1000",
            )
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64, converter="mke2fs")
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        mounts_before = _buildah_mount_entries()
        try:
            result = await spec.build(target, backend=backend)
            assert rootfs_path.exists()
            assert result.path == str(rootfs_path)
            assert (tmp_path / "rootfs.ext4.containerspec.json").exists()
            assert (
                _debugfs_cat(rootfs_path, "/etc/containerspec-buildah-rootfs-marker.txt")
                == marker_bytes
            )
            # Rootless exports keep container ownership: a 0600 file owned by
            # 1000:1000 must round-trip into the ext4 image unchanged.
            restricted_path = "/etc/containerspec-buildah-rootfs-restricted.txt"
            assert _debugfs_cat(rootfs_path, restricted_path) == restricted_bytes
            assert _debugfs_stat(rootfs_path, restricted_path) == (1000, 1000, 0o600)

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
            assert _buildah_mount_entries() - mounts_before == set()
            assert export_staging_dirs(tmp_path) == []
        finally:
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_rootfs_failure_cleans_subordinate_tree_and_export_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildahBackend, BuildError, FirecrackerRootfsTarget, ImageSpec

        marker = tmp_path / "buildah-rootfs-failure-marker.txt"
        marker.write_bytes(b"containerspec-buildah-rootfs-failure\n")

        bindir = tmp_path / "bin"
        bindir.mkdir()
        failing_mke2fs = bindir / "mke2fs"
        failing_mke2fs.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        failing_mke2fs.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-rootfs-failure-marker.txt")
            .run_commands(
                "mkdir -p /etc/containerspec-buildah-private && "
                "printf 'restricted\\n' > /etc/containerspec-buildah-private/secret && "
                "chown -R 1000:1000 /etc/containerspec-buildah-private && "
                "chmod 0700 /etc/containerspec-buildah-private && "
                "chmod 0600 /etc/containerspec-buildah-private/secret"
            )
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        mounts_before = _buildah_mount_entries()
        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                pytest.raises(BuildError, match="mke2fs") as exc_info,
            ):
                await spec.build(target, backend=BuildahBackend())

            saved_path = exc_info.value.dockerfile_path
            assert not rootfs_path.exists()
            assert not (tmp_path / "rootfs.ext4.containerspec.json").exists()
            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not log_records(caplog, "containerspec.export.cleanup_failed")
            assert export_staging_dirs(tmp_path) == []
            assert _buildah_mount_entries() - mounts_before == set()
            assert not sorted(_buildah_container_names() - containers_before)
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
        finally:
            _unlink_if_present(saved_path)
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
            assert_no_secret_in_logs(caplog, (env_secret, arg_secret))

            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
        finally:
            _unlink_if_present(saved_path)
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

            assert log_records(caplog, "containerspec.build.cancelled")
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

        bindir = tmp_path / "bin"
        bindir.mkdir()
        cp_pidfile = tmp_path / "cp.pid"
        cp_pidfile_tmp = tmp_path / "cp.pid.tmp"
        cp_wrapper = bindir / "cp"
        # The wrapper records its own PID and then becomes the long-running copy, so
        # the test can prove cancellation stopped the copy itself rather than only
        # the shell that launched it. Atomic publication keeps file existence and
        # readability in sync for the waiter below.
        cp_wrapper.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$$\" > {cp_pidfile_tmp} && "
            f"mv {cp_pidfile_tmp} {cp_pidfile}\nexec sleep 60\n",
            encoding="utf-8",
        )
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
        mounts_before = _buildah_mount_entries()

        copy_started = asyncio.Event()

        class _CopyStartObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.buildah.copy.run":
                    copy_started.set()

        observer = _CopyStartObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.INFO, logger="containerspec"):
                task = asyncio.create_task(spec.build(target, backend=BuildahBackend()))
                waiter = asyncio.create_task(copy_started.wait())
                try:
                    done, _ = await asyncio.wait(
                        {task, waiter}, timeout=60, return_when=asyncio.FIRST_COMPLETED
                    )
                    if task in done:
                        await task
                    if waiter not in done:
                        task.cancel()
                        pytest.fail("buildah.copy did not start within 60s")
                    copy_deadline = asyncio.get_running_loop().time() + 60.0
                    while not cp_pidfile.exists():
                        if asyncio.get_running_loop().time() >= copy_deadline:
                            task.cancel()
                            pytest.fail("the cp wrapper did not record its PID within 60s")
                        await asyncio.sleep(0.02)
                finally:
                    if not waiter.done():
                        waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await waiter

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60)

            cp_pid = int(cp_pidfile.read_text(encoding="utf-8").strip())
            settle_deadline = asyncio.get_running_loop().time() + 5.0
            while True:
                try:
                    os.kill(cp_pid, 0)
                except ProcessLookupError:
                    break
                if asyncio.get_running_loop().time() >= settle_deadline:
                    pytest.fail(f"the cancelled build left the copy process (pid {cp_pid}) running")
                await asyncio.sleep(0.05)

            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not log_records(caplog, "containerspec.export.cleanup_failed")
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
            assert _buildah_mount_entries() - mounts_before == set()
            assert export_staging_dirs(tmp_path) == []
            assert not (tmp_path / "rootfs.ext4").exists()
            assert not (tmp_path / "rootfs.ext4.containerspec.json").exists()
        finally:
            cs_logger.removeHandler(observer)
            with contextlib.suppress(OSError, ValueError):
                os.kill(int(cp_pidfile.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_target_stage_exports_the_named_stage(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        builder_stage = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "printf 'intermediate-stage\\n' > /etc/builder-marker",
                "mkdir -p /srv && printf 'intermediate-artifact\\n' > /srv/artifact",
            )
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(
                "docker.io/library/alpine:3.20", pin_digest=False, stage_name="runtime"
            )
            .copy_from_stage(builder_stage, "/srv/artifact", "/srv/artifact")
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await runtime.build(
                OciTarget(path=str(oci_path)),
                backend=backend,
                target_stage="BUILDER",
            )

            assert result.hash == runtime.content_hash(target_stage="builder")[:16]
            assert _read_file_from_oci_tar(oci_path, "/etc/builder-marker") == (
                b"intermediate-stage\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/srv/artifact") == (
                b"intermediate-artifact\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/etc/runtime-marker") is None
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_no_cache_bypasses_the_sidecar_cache(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/cache-marker"
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            warm = await spec.build(target, backend=backend)
            assert warm.cached is False
            warm_marker = _read_file_from_oci_tar(oci_path, "/etc/cache-marker")
            assert warm_marker is not None
            assert len(warm_marker) == 32

            rebuilt = await spec.build(target, backend=backend, no_cache=True)
            assert rebuilt.cached is False
            assert rebuilt.hash == warm.hash
            rebuilt_marker = _read_file_from_oci_tar(oci_path, "/etc/cache-marker")
            assert rebuilt_marker is not None
            assert rebuilt_marker != warm_marker
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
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
