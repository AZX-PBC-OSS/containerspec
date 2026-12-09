from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docker.errors import APIError, ImageNotFound

from containerspec import (
    AtomicCacheTarget,
    BuildError,
    BuildKitBackend,
    BuildTarget,
    BuiltImage,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    ImageSpec,
    MissingToolError,
    OciArtifact,
    OciTarget,
)
from tests.conftest import (
    EXT4_IMAGE_BYTES,
    OCI_ARCHIVE_BYTES,
    make_proc,
    write_artifact_sidecar,
    write_ext4_image,
    write_oci_archive,
)


class TestBuildStringShortcut:
    @pytest.mark.asyncio
    async def test_string_target_normalizes_to_docker_target_cache_hit(self) -> None:
        client = MagicMock()
        client.images.get.return_value = MagicMock()
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"HF_HOME": "/data/hf"})
            .user(uid=1000, gid=1000, name="app")
        )
        hash_16 = spec.content_hash(client=client)[:16]
        backend = AsyncMock()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == f"warden/test:sha-{hash_16}"
        client.images.get.assert_called_once_with(f"warden/test:sha-{hash_16}")
        backend.solve_and_export.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_string_target_cache_miss_dispatches_to_backend(self) -> None:
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=client)[:16]
        backend = AsyncMock()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == f"warden/test:sha-{hash_16}"
        backend.solve_and_export.assert_awaited_once()
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["output_type"] == "docker"
        assert kwargs["output_path"] is None
        assert kwargs["tag"] == f"warden/test:sha-{hash_16}"
        assert kwargs["pull"] is True


class TestBuildStagedContextHandoff:
    @pytest.mark.parametrize(
        "content_hash", [None, "sha256:abc123"], ids=["auto-hashed", "explicit-hash"]
    )
    @pytest.mark.asyncio
    async def test_backend_receives_rewritten_dockerfile_for_copy_layers(
        self, tmp_path: Path, content_hash: str | None
    ) -> None:
        """Backends must get the context-rewritten Dockerfile, not the original.

        The staged context contains copied sources under ``ctx_*`` names; a
        Dockerfile still COPYing the original paths cannot build from it. An
        explicit ``content_hash=`` skips hashing but not staging.
        """
        src_file = tmp_path / "app.py"
        src_file.write_text("print('hi')\n")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_file), "/app/app.py", content_hash=content_hash
        )
        backend = AsyncMock()

        await spec.build("warden/test", client=client, backend=backend)

        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["context_path"] != "."
        assert f"COPY {src_file}" not in kwargs["dockerfile"]
        assert "COPY ctx_" in kwargs["dockerfile"]

    @pytest.mark.asyncio
    async def test_missing_explicit_hash_source_fails_before_backend(self, tmp_path: Path) -> None:
        """A source that is not on disk cannot be staged, so build() fails loudly."""
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tmp_path / "artifact.tar"), "/app/artifact.tar", content_hash="sha256:abc123"
        )
        backend = AsyncMock()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            await spec.build("warden/test", client=client, backend=backend)

        backend.solve_and_export.assert_not_awaited()


class TestBuildCopyCacheKey:
    @pytest.mark.asyncio
    async def test_relocated_copy_sources_hit_the_same_image_cache(self, tmp_path: Path) -> None:
        """A fresh scratch parent per run must still be a cache hit, not a rebuild."""
        specs = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            (run / "app.py").write_text("print('hi')\n")
            specs.append(
                ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
                    str(run / "app.py"), "/app/app.py"
                )
            )
        client = MagicMock()
        image = MagicMock(id="sha256:built-image")
        client.images.get.side_effect = [ImageNotFound("not found"), image, image]
        backend = AsyncMock()

        first = await specs[0].build("warden/test", client=client, backend=backend)
        second = await specs[1].build("warden/test", client=client, backend=backend)

        assert second.tag == first.tag
        assert client.images.get.call_count == 3
        backend.solve_and_export.assert_awaited_once()


class TestBuildContextCleanup:
    @pytest.mark.asyncio
    async def test_removes_read_only_staged_tree(self, tmp_path: Path) -> None:
        """Staging copies the source's mode bits, so a read-only tree lands read-only.

        A plain rmtree cannot empty that, which would leak a full copy of the
        user's sources.
        """
        src_dir = tmp_path / "assets"
        nested = src_dir / "nested"
        nested.mkdir(parents=True)
        (nested / "weights.bin").write_bytes(b"data")
        os.chmod(nested / "weights.bin", 0o444)
        # Fixture inside pytest's per-test tmp dir; no mode here is group- or world-writable.
        os.chmod(nested, 0o555)  # noqa: S103
        os.chmod(src_dir, 0o555)  # noqa: S103
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_dir), "/app/assets"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()

        try:
            await spec.build("warden/test", client=client, backend=backend)
        finally:
            os.chmod(nested / "weights.bin", 0o644)
            os.chmod(nested, 0o755)  # noqa: S103
            os.chmod(src_dir, 0o755)  # noqa: S103

        staged = Path(backend.solve_and_export.call_args.kwargs["context_path"])
        # Path(".") always exists, so this also proves a context was staged.
        assert not staged.exists()

    @pytest.mark.asyncio
    async def test_removing_a_read_only_tree_leaves_symlink_targets_untouched(
        self, tmp_path: Path
    ) -> None:
        """A read-only staged tree containing a symlink is removed without touching sources."""
        src_dir = tmp_path / "assets"
        src_dir.mkdir()
        payload = src_dir / "payload.bin"
        payload.write_bytes(b"data")
        os.chmod(payload, 0o640)
        os.symlink("payload.bin", src_dir / "link.bin")
        os.chmod(src_dir, 0o555)  # noqa: S103
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_dir), "/app/assets"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()

        try:
            await spec.build("warden/test", client=client, backend=backend)
        finally:
            os.chmod(src_dir, 0o755)  # noqa: S103

        staged = Path(backend.solve_and_export.call_args.kwargs["context_path"])
        assert not staged.exists()
        # chmod follows symlinks; cleanup must never reach the user's own files.
        assert stat.S_IMODE(payload.stat().st_mode) == 0o640

    def test_cleanup_never_changes_the_context_parent_permissions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec._staging import remove_tree

        context = tmp_path / "containerspec-context-test"
        context.mkdir()
        (context / "payload").write_bytes(b"data")
        original_mode = stat.S_IMODE(tmp_path.stat().st_mode)
        real_rmdir = os.rmdir
        real_chmod = os.chmod
        chmod_paths: list[Path] = []

        def deny_context_root(path: str, *, dir_fd: int | None = None) -> None:
            if Path(path) == context:
                raise PermissionError("denied")
            real_rmdir(path, dir_fd=dir_fd)

        def track_chmod(path: str, mode: int) -> None:
            chmod_paths.append(Path(path))
            real_chmod(path, mode)

        monkeypatch.setattr("containerspec._staging.os.rmdir", deny_context_root)
        monkeypatch.setattr("containerspec._staging.os.chmod", track_chmod)
        try:
            remove_tree(str(context))
            assert tmp_path not in chmod_paths
            assert stat.S_IMODE(tmp_path.stat().st_mode) == original_mode
        finally:
            real_chmod(tmp_path, original_mode)

    @pytest.mark.asyncio
    async def test_reports_failed_cleanup_without_claiming_success(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()
        # A volume that refuses removal (e.g. an immutable or exhausted mount)
        # cannot be repaired by chmod, so the failure has to be reported.
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec._staging.shutil.rmtree", side_effect=PermissionError("denied")),
        ):
            await spec.build("warden/test", client=client, backend=backend)

        staged = Path(backend.solve_and_export.call_args.kwargs["context_path"])
        try:
            (failure,) = [
                rec
                for rec in caplog.records
                if rec.message == "containerspec.context.cleanup_failed"
            ]
            assert getattr(failure, "path", None) == str(staged)
            assert "denied" in getattr(failure, "error", "")
            assert not [
                rec for rec in caplog.records if rec.message == "containerspec.context.cleaned"
            ]
        finally:
            shutil.rmtree(staged, ignore_errors=True)


class TestBuildStagingCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_mid_staging_leaves_no_context_directory(self, tmp_path: Path) -> None:
        """A worker thread cannot be interrupted, so it must clean up after itself."""
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()

        from containerspec._staging import remove_tree

        real_prepare = ImageSpec._prepare_build_context
        staged_dirs: list[str] = []
        staged = threading.Event()
        released = threading.Event()

        def gated_prepare(self: ImageSpec, dockerfile: str) -> tuple[str, str]:
            context_dir, rewritten = real_prepare(self, dockerfile)
            staged_dirs.append(context_dir)
            staged.set()
            assert released.wait(timeout=5)
            return context_dir, rewritten

        removals: list[str] = []
        removed = threading.Event()

        def tracking_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            removals.append(path)
            try:
                remove_tree(path, event_prefix=event_prefix)
            finally:
                removed.set()

        with (
            patch.object(ImageSpec, "_prepare_build_context", gated_prepare),
            patch("containerspec._staging.remove_tree", side_effect=tracking_remove),
        ):
            task = asyncio.create_task(spec.build("warden/test", client=client, backend=backend))
            assert await asyncio.to_thread(staged.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            released.set()
            assert await asyncio.to_thread(removed.wait, 5)

        (staged_dir,) = staged_dirs
        assert removals == [staged_dir]
        assert not Path(staged_dir).exists()
        backend.solve_and_export.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_cancelling_export_removes_the_handed_off_context(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Once staging hands over ownership, build() still cleans up before logging cancel."""
        from containerspec._staging import remove_tree_async as real_remove_tree_async

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()
        export_started = asyncio.Event()
        events: list[str] = []

        async def export(**kwargs: object) -> None:
            export_started.set()
            await asyncio.Event().wait()

        async def tracking_remove(
            path: str, *, event_prefix: str = "containerspec.context"
        ) -> None:
            await real_remove_tree_async(path, event_prefix=event_prefix)
            events.append("cleanup_done")

        class _EventRecorder(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.cancelled":
                    events.append("cancelled_logged")

        recorder = _EventRecorder()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(recorder)
        backend.solve_and_export.side_effect = export
        try:
            with (
                caplog.at_level(logging.INFO, logger="containerspec"),
                patch("containerspec.spec.remove_tree_async", side_effect=tracking_remove),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=client, backend=backend)
                )
                await asyncio.wait_for(export_started.wait(), timeout=5)
                staged = Path(backend.solve_and_export.call_args.kwargs["context_path"])

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
        finally:
            cs_logger.removeHandler(recorder)

        assert not staged.exists()
        assert events == ["cleanup_done", "cancelled_logged"]
        (cancelled_log,) = [
            r for r in caplog.records if r.message == "containerspec.build.cancelled"
        ]
        assert getattr(cancelled_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(cancelled_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(cancelled_log, "target", None) == "DockerTarget"
        assert not [r for r in caplog.records if r.message == "containerspec.build.complete"]

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_failure_does_not_log_build_cancelled(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._staging import remove_tree

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()
        backend.solve_and_export.side_effect = BuildError("boom")

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5)
            remove_tree(path, event_prefix=event_prefix)

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.INFO, logger="containerspec"),
                patch("containerspec._staging.remove_tree", side_effect=gated_remove),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=client, backend=backend)
                )
                assert await asyncio.to_thread(cleanup_started.wait, 5)
                task.cancel()
                await asyncio.sleep(0)
                release_cleanup.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

            (failed_log,) = [r for r in caplog.records if r.message == "containerspec.build.failed"]
            saved_path = getattr(failed_log, "dockerfile", None)
            assert not [r for r in caplog.records if r.message == "containerspec.build.cancelled"]
        finally:
            release_cleanup.set()
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_cancelling_docker_py_build_keeps_context_until_worker_exits(
        self, tmp_path: Path
    ) -> None:
        """docker-py runs on an uninterruptible worker thread that reads the staged context.

        Cancelling ``build()`` must surface ``CancelledError`` promptly while keeping
        the staged directory intact until that worker finishes and cleans it up.
        """
        from containerspec._staging import remove_tree

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )

        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_done = threading.Event()
        cleanup_done = threading.Event()
        context_seen: list[Path] = []
        worker_error: list[BaseException] = []
        files_read: list[str] = []

        class _Images:
            def get(self, tag: str) -> object:
                raise ImageNotFound("not found")

            def build(self, **kwargs: object) -> None:
                context = Path(str(kwargs["path"]))
                context_seen.append(context)
                worker_started.set()
                try:
                    assert release_worker.wait(timeout=5), "test did not release docker-py worker"
                    for entry in sorted(p for p in context.rglob("*") if p.is_file()):
                        entry.read_bytes()
                        files_read.append(entry.name)
                except BaseException as exc:
                    worker_error.append(exc)
                finally:
                    worker_done.set()

        def tracking_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                remove_tree(path, event_prefix=event_prefix)
            finally:
                cleanup_done.set()

        client = MagicMock()
        client.images = _Images()
        backend = DockerBackend(client=client)

        with patch("containerspec._staging.remove_tree", side_effect=tracking_remove):
            task = asyncio.create_task(spec.build("warden/test", client=client, backend=backend))
            assert await asyncio.to_thread(worker_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

            (context,) = context_seen
            try:
                assert not worker_done.is_set()
                assert context.exists()
            finally:
                release_worker.set()

            assert await asyncio.to_thread(worker_done.wait, 5)
            assert await asyncio.to_thread(cleanup_done.wait, 5)

        assert worker_error == []
        assert "Dockerfile" in files_read
        assert "app.py" in files_read
        assert not context.exists()


class TestBuildRootfsTarget:
    @pytest.mark.asyncio
    async def test_dispatches_to_backend_with_local_output(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        backend = AsyncMock()

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        backend.solve_and_export.assert_awaited_once()
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["output_type"] == "local"
        assert kwargs["output_path"] is not None
        assert kwargs["labels"] == {"containerspec.image_spec": spec._canonical_json(client=None)}
        assert kwargs["context_path"] == "."
        assert kwargs["pull"] is True
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        assert isinstance(result, FirecrackerRootfs)
        assert result.path == str(rootfs_path)
        assert result.hash == hash_16
        assert result.size_mb == 64

    @pytest.mark.asyncio
    async def test_rootfs_with_copy_passes_staged_context_and_rewritten_dockerfile(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "init.sh"
        src.write_text("#!/bin/sh\necho boot\n")
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            str(src), "/etc/init.sh"
        )
        backend = AsyncMock()

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        assert isinstance(result, FirecrackerRootfs)
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["context_path"] != "."
        assert f"COPY {src}" not in kwargs["dockerfile"]
        assert "COPY ctx_" in kwargs["dockerfile"]
        assert "/etc/init.sh" in kwargs["dockerfile"]

    @pytest.mark.asyncio
    async def test_cache_hit_skips_backend(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"fake ext4")
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        write_artifact_sidecar(
            tmp_path / "rootfs.ext4.containerspec.json",
            artifact_path=rootfs_path,
            hash_16=hash_16,
            spec_json=spec._canonical_json(client=None),
            target_params={"size_mb": 64, "converter": "mke2fs"},
        )
        backend = AsyncMock()

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        backend.solve_and_export.assert_not_awaited()
        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == hash_16
        assert result.path == str(rootfs_path)


class TestBuildOciTarget:
    @pytest.mark.asyncio
    async def test_dispatches_to_backend_with_oci_output(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        result = await spec.build(target, client=None, backend=backend)

        backend.solve_and_export.assert_awaited_once()
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["output_type"] == "oci"
        assert Path(kwargs["output_path"]).parent.parent == oci_path.parent
        assert "containerspec.image_spec" in kwargs["labels"]
        assert kwargs["pull"] is True
        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert (tmp_path / "tar.tar.containerspec.json").is_file()
        assert isinstance(result, OciArtifact)
        assert result.path == str(oci_path)
        assert result.hash == hash_16


class TestResolveHfHome:
    def test_returns_hf_home_from_env_layer(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).env({"HF_HOME": "/data/hf"})
        assert spec._resolve_hf_home() == "/data/hf"

    def test_returns_default_when_no_env_layer(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        assert spec._resolve_hf_home() == "/root/.cache/huggingface"

    def test_ignores_unrelated_env_vars(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).env({"PATH": "/usr/bin"})
        assert spec._resolve_hf_home() == "/root/.cache/huggingface"


class TestResolveUid:
    def test_returns_uid_from_user_layer(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        assert spec._resolve_uid() == 1000

    def test_returns_default_when_no_user_layer(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        assert spec._resolve_uid() == 0

    def test_returns_last_user_layer_uid(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .user(uid=2000, gid=2000, name="svc")
        )
        assert spec._resolve_uid() == 2000


class TestToBuildDockerfile:
    def test_pins_from_with_digest_when_pin_digest_true(self) -> None:
        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id="sha256:abc123")
        spec = ImageSpec.from_registry("base", pin_digest=True).uv_pip_install("vllm")
        df = spec._to_build_dockerfile(client=client)
        assert "FROM base@sha256:abc123" in df

    def test_no_digest_pin_when_pin_digest_false(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        df = spec._to_build_dockerfile(client=MagicMock())
        assert "FROM base\n" in df
        assert "@" not in df


class TestBuildClientAndBackendResolution:
    @pytest.mark.asyncio
    async def test_created_client_is_handed_to_backend_detection(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        fake_client = MagicMock()
        fake_client.images.get.side_effect = ImageNotFound("not found")
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = fake_client
        backend = AsyncMock()
        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            patch("containerspec.backends.auto_detect_backend", return_value=backend) as detect,
        ):
            result = await spec.build("warden/test", client=None, backend=None)

        fake_docker.from_env.assert_called_once()
        assert isinstance(result, BuiltImage)
        backend.solve_and_export.assert_awaited_once()
        # Detection must reuse the client build() just created instead of
        # negotiating a second daemon connection.
        assert detect.call_args.kwargs["client"] is fake_client
        assert isinstance(detect.call_args.kwargs["target"], DockerTarget)


class TestBuildStartLog:
    @pytest.mark.asyncio
    async def test_names_a_non_buildkit_backend(self, caplog: pytest.LogCaptureFixture) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build("warden/test", client=client, backend=DockerBackend(client=client))

        (record,) = [r for r in caplog.records if r.message == "containerspec.build.start"]
        assert getattr(record, "backend", None) == "DockerBackend"
        assert getattr(record, "buildkit", None) is False

    @pytest.mark.asyncio
    async def test_names_a_buildkit_backend(self, caplog: pytest.LogCaptureFixture) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                return_value=make_proc(returncode=0),
            ),
        ):
            await spec.build("warden/test", client=client, backend=BuildKitBackend())

        (record,) = [r for r in caplog.records if r.message == "containerspec.build.start"]
        assert getattr(record, "backend", None) == "BuildKitBackend"
        assert getattr(record, "buildkit", None) is True


class TestBuildMetadataEnrichment:
    @pytest.mark.parametrize("cache_hit", [True, False], ids=["cache-hit", "fresh-build"])
    @pytest.mark.asyncio
    async def test_local_daemon_digest_survives_enrichment(self, cache_hit: bool) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        image = MagicMock()
        image.id = "sha256:local-image-id"
        client = MagicMock()
        if cache_hit:
            client.images.get.return_value = image
        else:
            client.images.get.side_effect = [ImageNotFound("not found"), image]
        backend = AsyncMock()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:local-image-id"
        if cache_hit:
            client.images.get.assert_called_once()
            backend.solve_and_export.assert_not_awaited()
        else:
            backend.solve_and_export.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_default_hf_home_and_uid_on_cache_hit_and_miss(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        hit_client = MagicMock()
        hit_client.images.get.return_value = MagicMock()
        hit = await spec.build("warden/test", client=hit_client, backend=AsyncMock())
        assert isinstance(hit, BuiltImage)
        assert hit.hf_home == "/root/.cache/huggingface"
        assert hit.uid == 0

        miss_client = MagicMock()
        miss_client.images.get.side_effect = ImageNotFound("not found")
        miss = await spec.build("warden/test", client=miss_client, backend=AsyncMock())
        assert isinstance(miss, BuiltImage)
        assert miss.hf_home == "/root/.cache/huggingface"
        assert miss.uid == 0

    @pytest.mark.asyncio
    async def test_custom_last_wins_hf_home_and_user_or_switch_user_on_hit_and_miss(self) -> None:
        spec_user = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"HF_HOME": "/first/hf"})
            .env({"HF_HOME": "/custom/hf"})
            .user(uid=1000, gid=1000, name="app")
        )
        spec_switch = spec_user.switch_user("2000:2000")

        for spec, expected_uid in ((spec_user, 1000), (spec_switch, 2000)):
            hit_client = MagicMock()
            hit_client.images.get.return_value = MagicMock()
            hit = await spec.build("warden/test", client=hit_client, backend=AsyncMock())
            assert isinstance(hit, BuiltImage)
            assert hit.hf_home == "/custom/hf"
            assert hit.uid == expected_uid

            miss_client = MagicMock()
            miss_client.images.get.side_effect = ImageNotFound("not found")
            miss = await spec.build("warden/test", client=miss_client, backend=AsyncMock())
            assert isinstance(miss, BuiltImage)
            assert miss.hf_home == "/custom/hf"
            assert miss.uid == expected_uid

    @pytest.mark.asyncio
    async def test_unknown_named_switch_user_sets_uid_and_hf_home_none(self) -> None:
        spec_nobody = ImageSpec.from_registry("python:3.12", pin_digest=False).switch_user("nobody")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        result = await spec_nobody.build("warden/test", client=client, backend=AsyncMock())
        assert isinstance(result, BuiltImage)
        assert result.uid is None
        assert result.hf_home is None

        spec_user = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        result_user = await spec_user.build("warden/test", client=client, backend=AsyncMock())
        assert isinstance(result_user, BuiltImage)
        assert result_user.uid == 1000
        assert result_user.hf_home == "/home/app/.cache/huggingface"


class TestBuildErrorHandling:
    @pytest.mark.asyncio
    async def test_wraps_backend_build_error_and_saves_failed_dockerfile(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        cause = BuildError(
            "buildx failed",
            cmd=["docker", "buildx", "build"],
            stderr="bad layer",
            returncode=1,
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = cause

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                pytest.raises(BuildError, match="Failed Dockerfile saved to ") as exc_info,
            ):
                await spec.build("warden/test", client=client, backend=backend)

            err = exc_info.value
            assert err.__cause__ is cause
            assert err.cmd == ["docker", "buildx", "build"]
            assert err.stderr == "bad layer"
            assert err.returncode == 1
            assert err.dockerfile_path is not None

            saved_path = Path(err.dockerfile_path)
            assert saved_path.is_file()
            saved_text = saved_path.read_text()
            assert "FROM python:3.12" in saved_text
            assert "WORKDIR /app" in saved_text

            failed_logs = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert len(failed_logs) == 1
            assert getattr(failed_logs[0], "error", None) == "buildx failed"
            assert getattr(failed_logs[0], "cmd", None) == ["docker", "buildx", "build"]
            assert getattr(failed_logs[0], "rc", None) == 1
            assert getattr(failed_logs[0], "stderr", None) == "bad layer"
            assert ": buildx failed. Failed Dockerfile saved to " in str(err)
        finally:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_debug_dockerfile_write_failure_preserves_build_error_and_cause(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        cause = BuildError("docker build failed", cmd=["docker", "build"], stderr="boom")
        backend = AsyncMock()
        backend.solve_and_export.side_effect = cause

        def _readonly_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
            raise PermissionError("read-only filesystem")

        monkeypatch.setattr(tempfile, "mkstemp", _readonly_mkstemp)

        with pytest.raises(BuildError, match="Failed to save debug Dockerfile") as exc_info:
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value.__cause__ is cause
        assert exc_info.value.dockerfile_path is None
        assert "docker build failed" in str(exc_info.value)
        assert "read-only filesystem" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_mke2fs_failure_surfaces_subprocess_diagnostics_on_outer_build_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)
        backend = AsyncMock()

        proc_fail = make_proc(returncode=2, stderr=b"mke2fs: not enough space")

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                patch("containerspec.targets.check_mke2fs"),
                patch("containerspec.rootfs.check_mke2fs"),
                patch(
                    "containerspec.rootfs.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(target, client=None, backend=backend)

            err = exc_info.value
            saved_path = Path(err.dockerfile_path) if err.dockerfile_path else None
            assert err.dockerfile_path is not None
            assert err.cmd is not None and err.cmd[0] == "mke2fs"
            assert err.returncode == 2
            assert err.stderr == "mke2fs: not enough space"
            assert "mke2fs failed with exit code 2" in str(err)
            assert isinstance(err.__cause__, BuildError)

            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert getattr(failed_log, "error", None) == "mke2fs failed with exit code 2"
            assert getattr(failed_log, "rc", None) == 2
            assert getattr(failed_log, "stderr", None) == "mke2fs: not enough space"
        finally:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_oci2rootfs_failure_surfaces_subprocess_diagnostics_on_outer_build_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="oci2rootfs"
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        proc_tar_ok = make_proc(returncode=0)
        proc_convert_fail = make_proc(returncode=3, stderr=b"oci2rootfs: corrupt layer")
        proc_rm_ok = make_proc(returncode=0)

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                patch(
                    "containerspec.rootfs.asyncio.create_subprocess_exec",
                    side_effect=[proc_tar_ok, proc_convert_fail, proc_rm_ok],
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(target, client=MagicMock(), backend=backend)

            err = exc_info.value
            saved_path = Path(err.dockerfile_path) if err.dockerfile_path else None
            assert err.dockerfile_path is not None
            assert err.cmd is not None and err.cmd[:2] == ["docker", "run"]
            assert err.returncode == 3
            assert err.stderr == "oci2rootfs: corrupt layer"
            assert "oci2rootfs.convert failed with exit code 3" in str(err)
            assert isinstance(err.__cause__, BuildError)

            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert (
                getattr(failed_log, "error", None) == "oci2rootfs.convert failed with exit code 3"
            )
            assert getattr(failed_log, "rc", None) == 3
            assert getattr(failed_log, "stderr", None) == "oci2rootfs: corrupt layer"
        finally:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_docker_backend_build_error_populates_stderr_without_duplicating_error_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from collections.abc import Iterator

        from docker.errors import BuildError as DockerBuildError

        def build_log() -> Iterator[dict[str, object]]:
            yield {"stream": "Step 1/2 : FROM alpine:3.20\n"}
            yield {"stream": "Step 2/2 : RUN exit 42\n"}
            yield {
                "error": "returned a non-zero code: 42",
                "errorDetail": {"code": 42, "message": "returned a non-zero code: 42"},
            }

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("exit 42")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.build.side_effect = DockerBuildError(
            "returned a non-zero code: 42", build_log()
        )
        backend = DockerBackend(client=client)

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("warden/test", client=client, backend=backend)

            err = exc_info.value
            saved_path = Path(err.dockerfile_path) if err.dockerfile_path else None
            assert err.cmd is None
            assert err.returncode == 42
            assert err.stderr == (
                "Step 1/2 : FROM alpine:3.20\nStep 2/2 : RUN exit 42\nreturned a non-zero code: 42"
            )
            assert "docker build failed: returned a non-zero code: 42" in str(err)

            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert (
                getattr(failed_log, "error", None)
                == "docker build failed: returned a non-zero code: 42"
            )
            assert "Step 1/2" not in str(getattr(failed_log, "error", ""))
            assert getattr(failed_log, "stderr", None) == err.stderr
            assert getattr(failed_log, "rc", None) == 42
        finally:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_finalization_timeout_includes_reason_in_outer_build_error(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec.targets import _publish_staged_artifact as real_publish

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        publish_started = threading.Event()
        release_publish = threading.Event()
        publish_done = threading.Event()

        def slow_publish(*args: object, **kwargs: object) -> None:
            publish_started.set()
            assert release_publish.wait(timeout=5)
            try:
                real_publish(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                publish_done.set()

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                patch("containerspec.targets._publish_staged_artifact", side_effect=slow_publish),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(target, client=None, backend=backend)

            err = exc_info.value
            saved_path = Path(err.dockerfile_path) if err.dockerfile_path else None
            assert isinstance(err.__cause__, TimeoutError)
            assert err.cmd is None
            assert err.stderr is None
            assert err.returncode is None
            assert "TimeoutError: Artifact finalization for" in str(err)

            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert "TimeoutError: Artifact finalization for" in str(
                getattr(failed_log, "error", "")
            )
        finally:
            release_publish.set()
            if publish_started.is_set():
                await asyncio.to_thread(publish_done.wait, 5)
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_generic_runtime_error_includes_reason_and_cause(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        cause = RuntimeError("unexpected transport failure")
        backend = AsyncMock()
        backend.solve_and_export.side_effect = cause

        saved_path: Path | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("warden/test", client=client, backend=backend)

            err = exc_info.value
            saved_path = Path(err.dockerfile_path) if err.dockerfile_path else None
            assert err.__cause__ is cause
            assert err.cmd is None
            assert err.stderr is None
            assert err.returncode is None
            assert "RuntimeError: unexpected transport failure" in str(err)

            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert (
                getattr(failed_log, "error", None) == "RuntimeError: unexpected transport failure"
            )
        finally:
            if saved_path is not None:
                saved_path.unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_missing_tool_error_reraises_raw_without_temp_dockerfile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        isolated_tmp = tmp_path / "tmp"
        isolated_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        err = MissingToolError("mke2fs not installed")
        backend = AsyncMock()
        backend.solve_and_export.side_effect = err

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(MissingToolError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value is err
        assert list(isolated_tmp.glob("containerspec-failed-*.Dockerfile")) == []
        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.build.failed"]
        assert getattr(failed_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        assert getattr(failed_log, "error", None) == "MissingToolError: mke2fs not installed"
        assert getattr(failed_log, "dockerfile", None) is None
        assert not [r for r in caplog.records if r.message == "containerspec.build.cancelled"]

    @pytest.mark.asyncio
    async def test_cache_lookup_daemon_error_emits_build_failed_and_propagates_raw(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).env(
            {"API_TOKEN": "lookup-secret-9988"}
        )
        client = MagicMock()
        cause = APIError("daemon unavailable for lookup-secret-9988")
        client.images.get.side_effect = cause
        backend = AsyncMock()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(APIError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value is cause
        backend.solve_and_export.assert_not_awaited()
        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.build.failed"]
        assert getattr(failed_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        error_msg = str(getattr(failed_log, "error", ""))
        assert "APIError:" in error_msg
        assert "lookup-secret-9988" not in error_msg
        assert "<redacted>" in error_msg
        assert not [r for r in caplog.records if r.message == "containerspec.build.cancelled"]

    @pytest.mark.asyncio
    async def test_staging_errors_emit_build_failed_and_propagate_raw(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('v1')\n")
        spec_changed = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        src.write_text("print('v2')\n")

        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(ValueError, match="changed after spec construction"),
        ):
            await spec_changed.build("warden/test", client=client, backend=backend)

        backend.solve_and_export.assert_not_awaited()
        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.build.failed"]
        assert getattr(failed_log, "hash", None) == spec_changed.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec_changed.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        assert "ValueError:" in str(getattr(failed_log, "error", ""))
        assert not [r for r in caplog.records if r.message == "containerspec.build.cancelled"]

        caplog.clear()
        spec_missing = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tmp_path / "missing.tar"), "/app/missing.tar", content_hash="sha256:abc123"
        )
        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(FileNotFoundError, match="does not exist at build time"),
        ):
            await spec_missing.build("warden/test", client=client, backend=backend)

        (missing_log,) = [r for r in caplog.records if r.message == "containerspec.build.failed"]
        assert getattr(missing_log, "hash", None) == spec_missing.content_hash(client=client)[:16]
        assert getattr(missing_log, "tag", None) == spec_missing.tag("warden/test", client=client)
        assert getattr(missing_log, "target", None) == "DockerTarget"
        assert "FileNotFoundError:" in str(getattr(missing_log, "error", ""))

    @pytest.mark.asyncio
    async def test_buildkit_logs_dockerfile_diagnostics_and_cleans_temp_file_on_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).workdir("/app")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        proc_fail = make_proc(returncode=1, stderr=b"step failed")

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("warden/test", client=client, backend=BuildKitBackend())

            saved_path = exc_info.value.dockerfile_path
            (df_log,) = [
                r for r in caplog.records if r.message == "containerspec.buildx.dockerfile"
            ]
            (df_fail_log,) = [
                r for r in caplog.records if r.message == "containerspec.buildx.dockerfile_failed"
            ]
            temp_df_path = getattr(df_log, "dockerfile_path", None)
            assert isinstance(temp_df_path, str)
            assert getattr(df_fail_log, "dockerfile_path", None) == temp_df_path
            expected_bytes = len(spec.to_dockerfile().encode("utf-8"))
            assert getattr(df_log, "dockerfile_bytes", None) == expected_bytes
            assert getattr(df_fail_log, "dockerfile_bytes", None) == expected_bytes
            assert not Path(temp_df_path).exists()
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)


class TestBuildSecretRedaction:
    @pytest.mark.asyncio
    async def test_build_error_redaction_is_single_pass_from_capture_to_outer_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"PASSWORD": "redacted"}
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        proc_fail = make_proc(returncode=1, stderr=b"step failed with ENV PASSWORD=redacted")

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr == "step failed with ENV PASSWORD=<redacted>"
            assert "<<redacted>>" not in str(err)
            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert getattr(failed_log, "stderr", None) == err.stderr
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.parametrize("save_succeeds", [True, False], ids=["saved", "write-failed"])
    @pytest.mark.asyncio
    async def test_failed_dockerfile_details_redact_secret_path_segments(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        save_succeeds: bool,
    ) -> None:
        secret = "temporary-path-secret-7788"  # noqa: S105
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = AsyncMock()
        backend.solve_and_export.side_effect = BuildError("buildx failed")
        debug_tmp = tmp_path / secret / ("present" if save_succeeds else "missing")
        if save_succeeds:
            debug_tmp.mkdir(parents=True)
        monkeypatch.setattr(tempfile, "tempdir", str(debug_tmp))

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=backend)

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert secret not in err.reason
            assert secret not in str(err)
            (failed_log,) = [
                rec for rec in caplog.records if rec.message == "containerspec.build.failed"
            ]
            assert secret not in str(getattr(failed_log, "dockerfile", ""))
            if save_succeeds:
                assert saved_path is not None
                assert Path(saved_path).is_file()
                assert "Failed Dockerfile saved to" in err.reason
            else:
                assert saved_path is None
                assert "Failed to save debug Dockerfile" in err.reason
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_buildkit_redacts_env_arg_escaped_short_and_stage_secrets_from_logs_and_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        env_secret = "super-secret-env-token-998877"  # noqa: S105
        dollar_secret = "tok$1234"  # noqa: S105
        arg_secret = "super-secret-arg-default-665544"  # noqa: S105
        stage_secret = "stage-only-secret-443322"  # noqa: S105

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_TOKEN": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": env_secret, "DOLLAR_SECRET": dollar_secret, "SHORT": "ab"})
            .arg("BUILD_TOKEN", arg_secret)
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")

        echoed_stderr = (
            f"ENV SHORT=ab\n"
            f"echoed {env_secret} and {dollar_secret} and tok\\$1234\n"
            f"arg={arg_secret} stage={stage_secret}\n"
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ) as mock_exec,
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            outer = exc_info.value
            saved_path = outer.dockerfile_path
            # Subprocess still receives the real canonical JSON label.
            raw_argv = list(mock_exec.call_args.args)
            assert any(env_secret in tok and arg_secret in tok for tok in raw_argv)

            cause = outer.__cause__
            assert isinstance(cause, BuildError)
            assert cause.cmd is not None
            assert outer.cmd == cause.cmd
            assert outer.returncode == cause.returncode == 1
            assert outer.stderr == cause.stderr
            assert outer.stderr is not None
            assert "ENV SHORT=<redacted>" in outer.stderr
            assert "exit code 1 on linux/amd64" in outer.stderr

            forbidden = (
                env_secret,
                dollar_secret,
                "tok\\$1234",
                arg_secret,
                stage_secret,
                "ENV SHORT=ab",
            )
            for text in (str(outer), str(cause), outer.stderr, " ".join(outer.cmd)):
                for secret in forbidden:
                    assert secret not in text

            error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
            assert len(error_records) == 1
            assert error_records[0].message == "containerspec.build.failed"
            assert getattr(error_records[0], "cmd", None) == cause.cmd
            assert getattr(error_records[0], "rc", None) == 1
            assert getattr(error_records[0], "stderr", None) == outer.stderr

            for rec in caplog.records:
                for secret in forbidden:
                    assert secret not in rec.getMessage()
                    for field in ("cmd", "error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_docker_backend_redacts_echoed_secrets_across_worker_thread(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from collections.abc import Iterator

        from docker.errors import BuildError as DockerBuildError

        env_secret = "docker-env-secret-112233"  # noqa: S105
        arg_secret = "docker-arg-secret-445566"  # noqa: S105
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"API_KEY": env_secret, "PASSWORD": "redacted"})
            .arg("ARG_KEY", arg_secret)
            .run_commands("exit 9")
        )

        def build_log() -> Iterator[dict[str, object]]:
            yield {"stream": f"Step 2/4 : ENV API_KEY={env_secret}\n"}
            yield {"stream": "Step 3/4 : ENV PASSWORD=redacted\n"}
            yield {"stream": f"Step 4/4 : ARG ARG_KEY={arg_secret}\n"}
            yield {
                "error": f"command failed with {env_secret}",
                "errorDetail": {"code": 9, "message": f"detail {arg_secret}"},
            }

        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.build.side_effect = DockerBuildError(
            f"build failed leaking {env_secret}", build_log()
        )
        backend = DockerBackend(client=client)

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=backend)

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.returncode == 9
            assert err.stderr is not None
            assert "<redacted>" in err.stderr
            assert "Step 3/4 : ENV PASSWORD=<redacted>" in err.stderr
            assert "<<redacted>>" not in err.stderr
            for secret in (env_secret, arg_secret):
                assert secret not in err.reason
                assert secret not in err.stderr
                assert secret not in str(err)
                for rec in caplog.records:
                    assert secret not in rec.getMessage()
                    for field in ("error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_non_sensitive_short_env_values_preserve_diagnostics_while_redacting_directives(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"TERM": "linux", "PORT": "8000", "APP_ENV": "production"})
            .arg("PYTHON_VERSION", "3.12")
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        stderr_payload = (
            b"ENV TERM=linux\n"
            b"ARG PYTHON_VERSION=3.12\n"
            b"Failed installing util-linux on port 8000 in production for Python 3.12\n"
        )
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr is not None
            assert "ENV TERM=<redacted>" in err.stderr
            assert "ENV TERM=linux" not in err.stderr
            assert "ARG PYTHON_VERSION=<redacted>" in err.stderr
            assert "ARG PYTHON_VERSION=3.12" not in err.stderr
            assert "Failed installing util-linux on port 8000 in production for Python 3.12" in (
                err.stderr
            )
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_sensitive_keys_and_long_non_sensitive_values_are_redacted_when_echoed_bare(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        api_token = "tok123"  # noqa: S105
        db_pass = "p@ss"  # noqa: S105
        long_opaque = "opaque-value-16x"
        stage_long = "stage-opaque-value-99"
        stage_pass = "s3cr"  # noqa: S105

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_CFG": stage_long, "STAGE_PASS": stage_pass})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": api_token, "DB_PASS": db_pass, "CUSTOM_BLOB": long_opaque})
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        stderr_payload = (
            f"run echoed {api_token} {db_pass} {long_opaque} {stage_long} {stage_pass}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr is not None
            assert err.stderr.strip() == (
                "run echoed <redacted> <redacted> <redacted> <redacted> <redacted>"
            )
            for secret in (api_token, db_pass, long_opaque, stage_long, stage_pass):
                assert secret not in err.stderr
                assert secret not in str(err)
                for rec in caplog.records:
                    assert secret not in rec.getMessage()
                    for field in ("error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("directive", ["ENV", "ARG"], ids=["env", "arg"])
    async def test_surrogateescaped_directive_values_are_redacted_in_build_errors(
        self, directive: str
    ) -> None:
        """POSIX surrogateescape values remain buildable and redact after output decoding."""
        secret = "päss\udcff-token"  # noqa: S105
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        spec = (
            base.env({"PASSWORD": secret}) if directive == "ENV" else base.arg("PASSWORD", secret)
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        proc_fail = make_proc(
            returncode=1,
            stderr=f"{directive} PASSWORD={secret}".encode("utf-8", errors="surrogateescape"),
        )

        saved_path: str | None = None
        try:
            with (
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr == f"{directive} PASSWORD=<redacted>"
            assert secret not in str(err)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)

    @pytest.mark.asyncio
    async def test_short_bare_values_are_redacted_for_compound_credential_keys(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A credential marker anywhere in the key scrubs its short bare value too."""
        short_secrets = {
            "PGPASSWORD": "pgp1",
            "PGPASSFILE": "pgp2",
            "SSL_CERTIFICATE": "crt1",
            "CREDS": "crd1",
            "PASSWORDS": "pwd1",
            "KEYSTORE": "str1",
            "SECRETS": "sec1",
            "HF_TOKEN": "tok1",
            "API_KEY": "apk1",
            "HTTP_AUTHORIZATION": "ath1",
            "DATABASE_DSN": "dsn1",
            "SESSION_COOKIE": "cok1",
            "PRIVATE_PEM": "pem1",
            "MYCREDENTIALS": "crd2",
            "TOKENIZER_PARALLELISM": "para42",
        }
        # No marker here, and every value is under the length always-redacted floor.
        benign = {"APP_ENV": "prod", "WORKERS": "wrk4", "LOG_LEVEL": "dbug"}
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {**short_secrets, **benign}
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        echoed = " ".join([*short_secrets.values(), *benign.values()])
        proc_fail = make_proc(
            returncode=1,
            stderr=(f"ENV HF_TOKEN={short_secrets['HF_TOKEN']}\nenv echoed {echoed}\n").encode(),
        )

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            expected_echo = " ".join(["<redacted>"] * len(short_secrets) + list(benign.values()))
            assert err.stderr == f"ENV HF_TOKEN=<redacted>\nenv echoed {expected_echo}\n"
            for secret in short_secrets.values():
                assert secret not in err.stderr
                assert secret not in err.reason
                assert secret not in str(err)
                for rec in caplog.records:
                    assert secret not in rec.getMessage()
                    for field in ("error", "stderr"):
                        val = getattr(rec, field, None)
                        if val is not None:
                            assert secret not in str(val)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)


class TestBuildDaemonlessPinDigestDefault:
    @pytest.mark.asyncio
    async def test_oci_target_with_default_pin_digest_true_and_no_client(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "image.tar"
        spec = ImageSpec.from_registry("python:3.12-slim")
        assert spec.pin_digest is True
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        result = await spec.build(OciTarget(path=str(oci_path)), client=None, backend=backend)

        assert isinstance(result, OciArtifact)
        assert result.path == str(oci_path)
        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        backend.solve_and_export.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_rootfs_target_with_default_pin_digest_true_and_no_client(
        self, tmp_path: Path
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        spec = ImageSpec.from_registry("alpine:3.20")
        assert spec.pin_digest is True
        backend = AsyncMock()

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=write_ext4_image),
        ):
            result = await spec.build(
                FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64),
                client=None,
                backend=backend,
            )

        assert isinstance(result, FirecrackerRootfs)
        assert result.path == str(rootfs_path)
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        backend.solve_and_export.assert_awaited_once()


class TestBuildDockerBackendNonBuildKit:
    @pytest.mark.asyncio
    async def test_docker_backend_receives_non_buildkit_dockerfile(self) -> None:
        from containerspec.renderers import UV_VERSION

        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .add_python("3.12")
            .apt_install("git")
            .uv_pip_install("httpx")
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        client.images.build.assert_called_once()
        df = client.images.build.call_args.kwargs["fileobj"].read().decode()
        assert "# syntax=" not in df
        assert "--mount=type=cache" not in df
        assert "COPY --from=ghcr.io/astral-sh/uv:latest" not in df
        assert f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/" in df
        assert "sha256sum -c -" in df

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_explicit_uv_version_before_building(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04").add_python("3.12", uv_version="0.14.0")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.get_registry_data.side_effect = RuntimeError("registry unavailable")
        backend = DockerBackend(client=client)

        with pytest.raises(ValueError, match="requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend)

        client.images.get_registry_data.assert_not_called()
        client.images.build.assert_not_called()

    @pytest.mark.asyncio
    async def test_docker_backend_produces_distinct_tag_from_buildkit_backend(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).add_python("3.12")

        bk_client = MagicMock()
        bk_client.images.get.side_effect = ImageNotFound("not found")
        bk_backend = AsyncMock(spec=BuildKitBackend)
        bk_backend.supports_buildkit = True
        bk_result = await spec.build("warden/test", client=bk_client, backend=bk_backend)

        docker_client = MagicMock()
        docker_client.images.get.side_effect = ImageNotFound("not found")
        docker_backend = DockerBackend(client=docker_client)
        docker_result = await spec.build(
            "warden/test", client=docker_client, backend=docker_backend
        )

        assert isinstance(bk_result, BuiltImage)
        assert isinstance(docker_result, BuiltImage)
        assert bk_result.tag != docker_result.tag
        assert bk_result.tag == spec.tag("warden/test", client=None, buildkit=True)
        assert docker_result.tag == spec.tag("warden/test", client=None, buildkit=False)

    @pytest.mark.asyncio
    async def test_docker_backend_copy_bearing_build_succeeds_and_cleans_up_staged_context(
        self, tmp_path: Path
    ) -> None:
        """Primary leased docker-py success path stages sources, builds, returns BuiltImage, and cleans up."""
        src = tmp_path / "app.py"
        src.write_text("print('leased-ok')\n")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        expected_tag = spec.tag("warden/test", client=None, buildkit=False)

        built_image = MagicMock()
        built_image.id = "sha256:leased-image-id"
        seen_kwargs: dict[str, object] = {}
        staged_bytes: list[str] = []

        def fake_build(**kwargs: object) -> tuple[MagicMock, list[object]]:
            seen_kwargs.update(kwargs)
            ctx_path = Path(str(kwargs["path"]))
            df_text = (ctx_path / "Dockerfile").read_text()
            assert "COPY ctx_" in df_text
            staged_files = list(ctx_path.glob("ctx_*/app.py"))
            assert len(staged_files) == 1
            staged_bytes.append(staged_files[0].read_text())
            return built_image, []

        client = MagicMock()
        client.images.get.side_effect = [ImageNotFound("not found"), built_image]
        client.images.build.side_effect = fake_build
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        assert result.digest == "sha256:leased-image-id"
        assert seen_kwargs["dockerfile"] == "Dockerfile"
        staged_dir = Path(str(seen_kwargs["path"]))
        assert staged_dir != Path(".")
        assert staged_bytes == ["print('leased-ok')\n"]
        assert not staged_dir.exists()


class TestBuildMultiStageDigestPinning:
    @pytest.mark.asyncio
    async def test_custom_uv_pin_reaches_build_dockerfile_and_cache_metadata(self) -> None:
        uv_digest = "sha256:" + "22" * 32
        spec = ImageSpec.from_registry(
            "python:3.12-slim@sha256:" + "0" * 64, pin_digest=True
        ).add_python("3.12", uv_version="0.14.0")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.get_registry_data.return_value = MagicMock(id=uv_digest)
        backend = AsyncMock(spec=BuildKitBackend)

        result = await spec.build("warden/app", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        client.images.get_registry_data.assert_called_once_with("ghcr.io/astral-sh/uv:0.14.0")
        kwargs = backend.solve_and_export.call_args.kwargs
        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/"
            in kwargs["dockerfile"]
        )
        canonical = json.loads(kwargs["labels"]["containerspec.image_spec"])
        add_python = next(layer for layer in canonical["layers"] if layer["type"] == "add_python")
        assert add_python["uv_digest"] == uv_digest

    @pytest.mark.asyncio
    async def test_resolves_unique_registry_digests_once_and_pins_stages_and_final(self) -> None:
        digests = {
            "python:3.12-slim": "sha256:1111aaaa",
            "node:22-slim": "sha256:2222bbbb",
        }
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=digests[ref])

        fe_stage = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("frontend")
        py_stage = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).with_stage("wheels")
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .copy_from_stage(fe_stage, "/dist", "/srv/static")
            .copy_from_stage(py_stage, "/wheels", "/wheels")
        )
        backend = AsyncMock()

        await runtime.build("warden/app", client=client, backend=backend)

        called_refs = [call.args[0] for call in client.images.get_registry_data.call_args_list]
        assert sorted(called_refs) == ["node:22-slim", "python:3.12-slim"]
        assert len(called_refs) == 2

        df = backend.solve_and_export.call_args.kwargs["dockerfile"]
        assert "FROM node:22-slim@sha256:2222bbbb AS frontend\n" in df
        assert "FROM python:3.12-slim@sha256:1111aaaa AS wheels\n" in df
        assert "FROM python:3.12-slim@sha256:1111aaaa\n" in df

    @pytest.mark.asyncio
    async def test_copy_from_image_pins_digest_in_build_dockerfile(self) -> None:
        digests = {
            "python:3.12-slim": "sha256:1111aaaa",
            "ghcr.io/acme/assets:latest": "sha256:3333cccc",
        }
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=digests[ref])

        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/assets:latest", "/assets", "/srv/assets"
        )
        backend = AsyncMock()

        await spec.build("warden/app", client=client, backend=backend)

        df = backend.solve_and_export.call_args.kwargs["dockerfile"]
        assert "FROM python:3.12-slim@sha256:1111aaaa\n" in df
        assert "COPY --from=ghcr.io/acme/assets:latest@sha256:3333cccc /assets /srv/assets" in df


class TestCustomCacheTargetDispatch:
    @pytest.mark.asyncio
    async def test_atomic_cache_target_uses_lookup_cache_on_hit_and_miss(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _AtomicCustomTarget:
            name = "custom-atomic"
            needs_client = False

            def __init__(self, cached_result: object | None) -> None:
                self._cached = cached_result
                self.lookup_calls: list[str] = []
                self.export_calls: list[str] = []

            def lookup_cache(self, *, hash: str, client: object | None) -> object | None:
                self.lookup_calls.append(hash)
                return self._cached

            def exists(self, *, hash: str, client: object | None) -> bool:
                raise AssertionError("exists() must not be called for AtomicCacheTarget")

            def result_from_cache(self, *, hash: str, client: object | None) -> object:
                raise AssertionError("result_from_cache() must not be called for AtomicCacheTarget")

            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
            ) -> object:
                self.export_calls.append(tag)
                return ("exported", tag)

        hit_target = _AtomicCustomTarget(cached_result=("cached", "ok"))
        assert isinstance(hit_target, AtomicCacheTarget)
        hit_result = await spec.build(hit_target, client=None, backend=AsyncMock())
        assert hit_result == ("cached", "ok")
        assert len(hit_target.lookup_calls) == 1
        assert hit_target.export_calls == []

        miss_target = _AtomicCustomTarget(cached_result=None)
        miss_result = await spec.build(miss_target, client=None, backend=AsyncMock())
        assert miss_result[0] == "exported"
        assert len(miss_target.lookup_calls) == 1
        assert len(miss_target.export_calls) == 1

    @pytest.mark.asyncio
    async def test_legacy_build_target_uses_exists_and_result_from_cache(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _LegacyCustomTarget:
            name = "custom-legacy"
            needs_client = False

            def __init__(self, *, present: bool) -> None:
                self._present = present
                self.exists_calls: list[str] = []
                self.cache_calls: list[str] = []
                self.export_calls: list[str] = []

            def exists(self, *, hash: str, client: object | None) -> bool:
                self.exists_calls.append(hash)
                return self._present

            def result_from_cache(self, *, hash: str, client: object | None) -> object:
                self.cache_calls.append(hash)
                return ("legacy-cached", hash)

            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
            ) -> object:
                self.export_calls.append(tag)
                return ("legacy-exported", tag)

        hit_target = _LegacyCustomTarget(present=True)
        assert isinstance(hit_target, BuildTarget)
        assert not isinstance(hit_target, AtomicCacheTarget)
        hit_result = await spec.build(hit_target, client=None, backend=AsyncMock())
        assert hit_result[0] == "legacy-cached"
        assert len(hit_target.exists_calls) == 1
        assert len(hit_target.cache_calls) == 1
        assert hit_target.export_calls == []

        miss_target = _LegacyCustomTarget(present=False)
        miss_result = await spec.build(miss_target, client=None, backend=AsyncMock())
        assert miss_result[0] == "legacy-exported"
        assert len(miss_target.exists_calls) == 1
        assert miss_target.cache_calls == []
        assert len(miss_target.export_calls) == 1
