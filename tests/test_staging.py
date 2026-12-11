"""Unit tests for artifact hashing, tree removal, and staging context leases."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import stat
import threading
from pathlib import Path

import pytest

from containerspec import _staging
from containerspec._staging import file_sha256, remove_tree, validate_and_hash_artifact
from containerspec.validation import SpecValidationError
from tests.conftest import FakeClock, log_records


class TestValidateAndHashArtifact:
    def test_returns_size_and_sha256_for_regular_file(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        payload = b"staged-rootfs-bytes"
        artifact.write_bytes(payload)
        size, digest = validate_and_hash_artifact(artifact)
        assert size == len(payload)
        assert digest == hashlib.sha256(payload).hexdigest()

    def test_missing_artifact_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            validate_and_hash_artifact(tmp_path / "missing.ext4")

    def test_empty_artifact_raises_value_error(self, tmp_path: Path) -> None:
        """Integrity failures stay plain ``ValueError``s, not caller validation."""
        artifact = tmp_path / "rootfs.ext4"
        artifact.write_bytes(b"")
        with pytest.raises(ValueError, match="empty") as exc_info:
            validate_and_hash_artifact(artifact)

        assert not isinstance(exc_info.value, SpecValidationError)

    def test_directory_artifact_raises_value_error(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        artifact.mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            validate_and_hash_artifact(artifact)

    def test_symlink_artifact_raises_value_error(self, tmp_path: Path) -> None:
        linked = tmp_path / "real.ext4"
        linked.write_bytes(b"payload")
        link = tmp_path / "rootfs.ext4"
        link.symlink_to(linked)
        with pytest.raises(ValueError, match="not a regular file"):
            validate_and_hash_artifact(link)


class TestFileSha256:
    def test_streams_large_file_across_multiple_chunks(self, tmp_path: Path) -> None:
        artifact = tmp_path / "large.bin"
        payload = bytes(range(256)) * 1024  # 256 KiB (> 64 KiB chunk size)
        artifact.write_bytes(payload)
        assert file_sha256(artifact) == hashlib.sha256(payload).hexdigest()


class TestRemoveTreeAndContextLease:
    @pytest.mark.asyncio
    async def test_unavailable_lease_runs_the_worker_without_releasing_the_lease(self) -> None:
        """A lease that declines acquisition must not be released by the worker."""

        class UnavailableLease:
            acquired = False
            released = False

            def acquire(self) -> bool:
                self.acquired = True
                return False

            def release(self) -> None:
                self.released = True

        lease = UnavailableLease()

        result = await _staging.run_with_lease(lease, lambda: "done")

        assert result == "done"
        assert lease.acquired is True
        assert lease.released is False

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_remove_tree_repairs_nested_000_and_111_directories(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Nested 0o000 and 0o111 directories containing read-only files are fully removed."""
        root = tmp_path / "locked_tree"
        exec_only = root / "exec_only"
        no_access = exec_only / "no_access"
        no_access.mkdir(parents=True)
        secret = no_access / "file.txt"
        secret.write_text("locked\n")

        os.chmod(secret, 0o444)
        os.chmod(no_access, 0o000)
        os.chmod(exec_only, 0o111)  # noqa: S103  # test fixture for execute-only directory
        os.chmod(root, 0o555)  # noqa: S103  # test fixture for read-only directory

        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                remove_tree(str(root))
            assert not root.exists()
            assert not log_records(caplog, "containerspec.context.cleanup_failed")
        finally:
            if root.exists():
                for d in (root, exec_only, no_access):
                    if d.exists():
                        os.chmod(d, 0o700)
                shutil.rmtree(root, ignore_errors=True)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_remove_tree_never_chmods_external_symlink_targets(self, tmp_path: Path) -> None:
        """Top-down repair must skip symlinks so external targets keep their mode bits."""
        external_dir = tmp_path / "external_dir"
        external_dir.mkdir()
        external_file = tmp_path / "external_file.txt"
        external_file.write_text("keep\n")
        os.chmod(external_file, 0o640)
        os.chmod(external_dir, 0o500)

        root = tmp_path / "staged"
        locked = root / "locked"
        locked.mkdir(parents=True)
        (locked / "payload.txt").write_text("x\n")
        (root / "dir_link").symlink_to(external_dir)
        (root / "file_link").symlink_to(external_file)
        os.chmod(locked, 0o000)

        try:
            remove_tree(str(root))
            assert not root.exists()
            assert stat.S_IMODE(external_file.stat().st_mode) == 0o640
            assert stat.S_IMODE(external_dir.stat().st_mode) == 0o500
        finally:
            os.chmod(external_dir, 0o700)
            if locked.exists():
                os.chmod(locked, 0o700)

    @pytest.mark.asyncio
    async def test_remove_tree_async_finishes_cleanup_despite_repeat_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated cancellations cannot abandon an in-flight async tree removal."""
        target = tmp_path / "staged"
        target.mkdir()
        (target / "a.txt").write_text("a\n")

        started = threading.Event()
        allow_finish = threading.Event()
        real_remove = _staging.remove_tree

        def slow_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            started.set()
            assert allow_finish.wait(timeout=5)
            real_remove(path, event_prefix=event_prefix)

        monkeypatch.setattr(_staging, "remove_tree", slow_remove)
        task = asyncio.create_task(_staging.remove_tree_async(str(target)))
        assert await asyncio.to_thread(started.wait, 5)

        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()

        allow_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not target.exists()

    @pytest.mark.asyncio
    async def test_context_lease_defers_cleanup_until_abandoned_worker_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancelling while a leased worker runs cancels immediately and cleans up on worker exit."""
        staged = tmp_path / "ctx"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        worker_entered = threading.Event()
        worker_release = threading.Event()
        cleanup_done = threading.Event()
        worker_saw_file: list[bool] = []
        real_remove = _staging.remove_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                cleanup_done.set()

        monkeypatch.setattr(_staging, "remove_tree", tracked_remove)

        def blocking_export() -> str:
            worker_entered.set()
            assert worker_release.wait(timeout=5)
            worker_saw_file.append((staged / "app.py").is_file())
            return "done"

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), blocking_export, operation="docker_build"
                )

        task = asyncio.create_task(run_export())
        assert await asyncio.to_thread(worker_entered.wait, 5)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Caller releases immediately; removal is deferred to the active worker.
        assert handoff.release() is None
        assert staged.exists()

        worker_release.set()
        assert await asyncio.to_thread(cleanup_done.wait, 5)

        assert worker_saw_file == [True]
        assert not staged.exists()

    @pytest.mark.asyncio
    async def test_remove_tree_async_timeout_logs_cleanup_slow_and_finishes_in_background(
        self,
        tmp_path: Path,
        fake_clock: FakeClock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A stalled removal bounds caller wait, logs cleanup_slow, and completes in background."""
        target = tmp_path / "slow-tree"
        target.mkdir()
        (target / "a.txt").write_text("a\n")

        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        allow_finish = threading.Event()
        finished = asyncio.Event()
        real_remove = _staging.remove_tree

        def slow_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            loop.call_soon_threadsafe(started.set)
            assert allow_finish.wait(timeout=5)
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                loop.call_soon_threadsafe(finished.set)

        monkeypatch.setattr(_staging, "remove_tree", slow_remove)

        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(_staging.remove_tree_async(str(target)))
                await asyncio.wait_for(started.wait(), timeout=5)
                fake_clock.advance(_staging.TREE_CLEANUP_TIMEOUT_SECONDS)
                await asyncio.wait_for(task, timeout=5)

            (slow_log,) = log_records(caplog, "containerspec.context.cleanup_slow")
            assert getattr(slow_log, "path", None) == str(target)
            assert (
                getattr(slow_log, "elapsed_seconds", None) == _staging.TREE_CLEANUP_TIMEOUT_SECONDS
            )
            assert target.exists()
        finally:
            allow_finish.set()

        await asyncio.wait_for(finished.wait(), timeout=5)
        assert not target.exists()

    @pytest.mark.asyncio
    async def test_abandoned_worker_failure_logs_warning_and_cleans_up_context(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An abandoned leased worker that raises logs a warning and still removes the context."""
        staged = tmp_path / "ctx-fail"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        loop = asyncio.get_running_loop()
        worker_entered = asyncio.Event()
        worker_release = threading.Event()
        cleanup_done = asyncio.Event()
        failure_logged = asyncio.Event()
        real_remove = _staging.remove_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                loop.call_soon_threadsafe(cleanup_done.set)

        class _FailureObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    loop.call_soon_threadsafe(failure_logged.set)

        monkeypatch.setattr(_staging, "remove_tree", tracked_remove)

        def failing_export() -> str:
            loop.call_soon_threadsafe(worker_entered.set)
            assert worker_release.wait(timeout=5)
            raise RuntimeError("daemon stream broke")

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), failing_export, operation="docker_build"
                )

        observer = _FailureObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(run_export())
                await asyncio.wait_for(worker_entered.wait(), timeout=5)

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

                assert handoff.release() is None

                worker_release.set()
                await asyncio.wait_for(cleanup_done.wait(), timeout=5)
                await asyncio.wait_for(failure_logged.wait(), timeout=5)
        finally:
            worker_release.set()
            cs_logger.removeHandler(observer)

        assert not staged.exists()
        (failure,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(failure, "operation", None) == "docker_build"
        assert getattr(failure, "context_path", None) == str(staged)
        assert "daemon stream broke" in getattr(failure, "error", "")

    @pytest.mark.asyncio
    async def test_task_creation_failure_releases_context_lease(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If scheduling the worker task fails, the borrow lease is released immediately."""
        staged = tmp_path / "ctx-create-fail"
        staged.mkdir()

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        def failing_create_task(coro: object, *args: object, **kwargs: object) -> object:
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            raise RuntimeError("event loop refusing new tasks")

        monkeypatch.setattr(asyncio, "create_task", failing_create_task)

        with (
            _staging.bind_staging_handoff(handoff),
            pytest.raises(RuntimeError, match="event loop refusing new tasks"),
        ):
            await _staging.run_with_context_lease(
                str(staged), lambda: "never", operation="docker_build"
            )

        # Borrow count returned to zero, so caller release reclaims ownership.
        assert handoff.release() == str(staged)

    @pytest.mark.asyncio
    async def test_context_lease_queued_worker_aborts_before_running_func(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancellation before a queued leased worker starts skips func and unborrows."""
        staged = tmp_path / "ctx-queued"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        real_to_thread = asyncio.to_thread
        queued = asyncio.Event()
        release_queue = asyncio.Event()
        worker_finished = asyncio.Event()
        func_called = False

        async def gated_to_thread(fn: object, *args: object, **kwargs: object) -> object:
            queued.set()
            await asyncio.wait_for(release_queue.wait(), timeout=5)
            try:
                return await real_to_thread(fn, *args, **kwargs)  # type: ignore[arg-type]
            finally:
                worker_finished.set()

        def should_not_run() -> str:
            nonlocal func_called
            func_called = True
            return "ran"

        monkeypatch.setattr(_staging.asyncio, "to_thread", gated_to_thread)

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), should_not_run, operation="docker_build"
                )

        task = asyncio.create_task(run_export())
        await asyncio.wait_for(queued.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        assert handoff.release() is None
        assert staged.exists()

        release_queue.set()
        await asyncio.wait_for(worker_finished.wait(), timeout=5)

        assert func_called is False
        assert not staged.exists()
