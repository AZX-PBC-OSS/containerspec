"""Tests for atomic artifact publication, staging cleanup, and concurrent writers."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

import containerspec.targets as targets_mod
from containerspec import (
    BuildError,
    DockerTarget,
    FirecrackerRootfsTarget,
    ImageSpec,
    OciArtifact,
    OciTarget,
)
from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import write_sidecar
from containerspec.targets import PreflightTarget
from tests.conftest import (
    integrity_reasons,
    log_records,
    write_artifact_sidecar,
    write_ext4_image,
    write_oci_archive,
)

PUBLISHED_BYTES = b"previously published artifact"

PRODUCER_OUTPUT_FAULTS = [
    pytest.param("missing", FileNotFoundError, id="missing"),
    pytest.param("empty", ValueError, id="empty"),
    pytest.param("directory", ValueError, id="directory"),
]


def _materialize_fault(fault: str, dest: str) -> None:
    """Leave the staged artifact missing, empty, or a directory, as a bad producer would."""
    if fault == "empty":
        Path(dest).write_bytes(b"")
    elif fault == "directory":
        Path(dest).mkdir()


def _publish_existing_artifact(path: Path, *, target_params: dict[str, Any] | None = None) -> str:
    path.write_bytes(PUBLISHED_BYTES)
    sidecar_path = Path(f"{path}.containerspec.json")
    write_artifact_sidecar(
        sidecar_path,
        artifact_path=path,
        hash_16="previoushash1234",
        target_params=target_params,
    )
    return sidecar_path.read_text()


def _publish_existing_rootfs(tmp_path: Path, *, converter: str) -> tuple[Path, str]:
    path = tmp_path / "rootfs.ext4"
    return path, _publish_existing_artifact(
        path, target_params={"size_mb": 64, "converter": converter}
    )


def _assert_published_artifact_untouched(path: Path, sidecar_before: str) -> None:
    assert path.read_bytes() == PUBLISHED_BYTES
    assert Path(f"{path}.containerspec.json").read_text() == sidecar_before
    assert list(path.parent.glob(".containerspec-export-*")) == []


class TestExportPublicationFailures:
    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_mke2fs_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        rootfs_path, sidecar_before = _publish_existing_rootfs(tmp_path, converter="mke2fs")

        async def produce_invalid(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
            _materialize_fault(fault, dest)

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=produce_invalid),
            pytest.raises(expected_error),
        ):
            await FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64).export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=AsyncMock(),
                pull=False,
            )

        _assert_published_artifact_untouched(rootfs_path, sidecar_before)

    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_oci2rootfs_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        rootfs_path, sidecar_before = _publish_existing_rootfs(tmp_path, converter="oci2rootfs")

        async def produce_invalid(
            *, oci_tar_path: str, dest: str, size_mb: int, converter_image: str
        ) -> None:
            _materialize_fault(fault, dest)

        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive
        with (
            patch("containerspec.targets.convert_oci_to_rootfs", side_effect=produce_invalid),
            pytest.raises(expected_error),
        ):
            await FirecrackerRootfsTarget(
                path=str(rootfs_path), size_mb=64, converter="oci2rootfs"
            ).export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(rootfs_path, sidecar_before)

    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_oci_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        backend = AsyncMock()

        async def produce_invalid(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            assert isinstance(output_path, str)
            _materialize_fault(fault, output_path)

        backend.solve_and_export.side_effect = produce_invalid
        with pytest.raises(expected_error):
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_producer_failure_preserves_published_artifact(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        backend = AsyncMock()
        backend.solve_and_export.side_effect = RuntimeError("buildah failed")

        with pytest.raises(RuntimeError, match="buildah failed"):
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_cancelled_export_cleans_staging_and_preserves_published_artifact(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        started = asyncio.Event()
        backend = AsyncMock()

        async def produce_then_hang(**kwargs: object) -> None:
            started.set()
            await asyncio.Event().wait()

        backend.solve_and_export.side_effect = produce_then_hang
        task = asyncio.create_task(
            OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_cancellation_waits_for_finalization_before_cleanup(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        _publish_existing_artifact(oci_path)
        hash_16 = "abc123def4567890"
        sidecar_started = threading.Event()
        finish_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        def finish_in_background(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert finish_sidecar.wait(timeout=5), "test did not release finalization"
            write_sidecar(path, **kwargs)
            sidecar_finished.set()

        with patch("containerspec.targets.write_sidecar", side_effect=finish_in_background):
            task = asyncio.create_task(
                OciTarget(path=str(oci_path)).export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(sidecar_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)

            try:
                assert not task.done()
                assert list(tmp_path.glob(".containerspec-export-*"))
            finally:
                finish_sidecar.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                assert await asyncio.to_thread(sidecar_finished.wait, 5)

        assert OciTarget(path=str(oci_path)).exists(hash=hash_16, client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_stalled_finalization_times_out_tracks_worker_and_reclaims_export_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        sidecar_started = threading.Event()
        release_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        def stalled_write_sidecar(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert release_sidecar.wait(timeout=5), "test did not release stalled finalization"
            try:
                write_sidecar(path, **kwargs)
            finally:
                sidecar_finished.set()

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)
        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.targets.write_sidecar", side_effect=stalled_write_sidecar),
                pytest.raises(TimeoutError, match="Artifact finalization"),
            ):
                await target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            assert sidecar_started.is_set()
            (slow_log,) = log_records(caplog, "containerspec.export.finalization_slow")
            assert getattr(slow_log, "operation", None) == "publish_artifact"
            assert getattr(slow_log, "path", None) == str(oci_path)
            retained_dirs = list(tmp_path.glob(".containerspec-export-*"))
            assert len(retained_dirs) == 1
            assert getattr(slow_log, "export_dir", None) == str(retained_dirs[0])
            assert isinstance(getattr(slow_log, "elapsed_seconds", None), float)

            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            # Without the sidecar, cache lookup must fail closed.
            assert target.lookup_cache(hash=hash_16, client=None) is None
        finally:
            release_sidecar.set()
            if sidecar_started.is_set():
                assert await asyncio.to_thread(sidecar_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        assert target.lookup_cache(hash=hash_16, client=None) == OciArtifact(
            path=str(oci_path), hash=hash_16
        )
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancelled_stalled_finalization_raises_cancelled_and_reclaims_export_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        sidecar_started = threading.Event()
        release_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        def stalled_write_sidecar(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert release_sidecar.wait(timeout=5), "test did not release stalled finalization"
            try:
                write_sidecar(path, **kwargs)
            finally:
                sidecar_finished.set()

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)
        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.targets.write_sidecar", side_effect=stalled_write_sidecar),
            ):
                task = asyncio.create_task(
                    target.export(
                        dockerfile="FROM base\n",
                        tag=f"containerspec-oci:sha-{hash_16}",
                        canonical_json='{"base": {}}',
                        client=None,
                        backend=backend,
                        pull=False,
                    )
                )
                assert await asyncio.to_thread(sidecar_started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

            (slow_log,) = log_records(caplog, "containerspec.export.finalization_slow")
            assert getattr(slow_log, "operation", None) == "publish_artifact"
            assert getattr(slow_log, "path", None) == str(oci_path)
            retained_dirs = list(tmp_path.glob(".containerspec-export-*"))
            assert len(retained_dirs) == 1
            assert getattr(slow_log, "export_dir", None) == str(retained_dirs[0])
            assert isinstance(getattr(slow_log, "elapsed_seconds", None), float)

            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            assert target.lookup_cache(hash=hash_16, client=None) is None
        finally:
            release_sidecar.set()
            if sidecar_started.is_set():
                assert await asyncio.to_thread(sidecar_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        assert target.lookup_cache(hash=hash_16, client=None) == OciArtifact(
            path=str(oci_path), hash=hash_16
        )
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_slow_hashing_beyond_finalization_timeout_succeeds_without_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        hash_started = threading.Event()
        release_hash = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        def slow_hash(staged: Path) -> tuple[int, str]:
            hash_started.set()
            assert release_hash.wait(timeout=5), "test did not release slow hash"
            return validate_and_hash_artifact(staged)

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.targets.validate_and_hash_artifact", side_effect=slow_hash),
        ):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            try:
                assert await asyncio.to_thread(hash_started.wait, 5)
                # Hold hashing longer than ARTIFACT_FINALIZATION_TIMEOUT_SECONDS to prove
                # hashing runs before the finalization timer begins.
                await asyncio.sleep(0.12)
            finally:
                release_hash.set()
            result = await asyncio.wait_for(task, timeout=5)

        assert result == OciArtifact(path=str(oci_path), hash=hash_16)
        assert target.exists(hash=hash_16, client=None) is True
        assert log_records(caplog, "containerspec.export.finalization_slow") == []
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancellation_during_hashing_aborts_publish_and_defers_export_cleanup(
        self, tmp_path: Path
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        hash_started = threading.Event()
        release_hash = threading.Event()
        hash_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        def gated_hash(staged: Path) -> tuple[int, str]:
            hash_started.set()
            assert release_hash.wait(timeout=5), "test did not release hashing worker"
            try:
                return validate_and_hash_artifact(staged)
            finally:
                hash_finished.set()

        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with patch("containerspec.targets.validate_and_hash_artifact", side_effect=gated_hash):
                task = asyncio.create_task(
                    target.export(
                        dockerfile="FROM base\n",
                        tag=f"containerspec-oci:sha-{hash_16}",
                        canonical_json='{"base": {}}',
                        client=None,
                        backend=backend,
                        pull=False,
                    )
                )
                assert await asyncio.to_thread(hash_started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)

            assert not hash_finished.is_set()
            assert len(list(tmp_path.glob(".containerspec-export-*"))) == 1
            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            assert oci_path.read_bytes() == PUBLISHED_BYTES
            assert Path(f"{oci_path}.containerspec.json").read_text() == sidecar_before
        finally:
            release_hash.set()
            if hash_started.is_set():
                assert await asyncio.to_thread(hash_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        _assert_published_artifact_untouched(oci_path, sidecar_before)


class TestExportStagingCleanup:
    @pytest.mark.asyncio
    async def test_read_only_rootfs_subtree_is_removed_off_the_event_loop(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Read-only subtrees exported by backends are repaired and removed off-thread."""
        from containerspec._staging import remove_tree

        rootfs_path = tmp_path / "rootfs.ext4"
        backend = AsyncMock()
        loop_thread = threading.get_ident()
        cleanup_threads: list[int] = []

        async def export_tree(**kwargs: object) -> None:
            dest = Path(str(kwargs["output_path"]))
            locked = dest / "proc"
            locked.mkdir(parents=True)
            (locked / "credential").write_bytes(b"secret material from the image")
            os.chmod(locked, 0o555)  # noqa: S103  # exported image directory mode

        backend.solve_and_export.side_effect = export_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_threads.append(threading.get_ident())
            remove_tree(path, event_prefix=event_prefix)

        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch("containerspec.targets.check_mke2fs"),
                patch("containerspec.targets.create_ext4", side_effect=write_ext4_image),
                patch("containerspec._staging.remove_tree", side_effect=tracked_remove),
            ):
                await FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64).export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            leftovers = sorted(tmp_path.glob(".containerspec-export-*"))
            assert leftovers == []
        finally:
            for leftover in tmp_path.glob(".containerspec-export-*"):
                locked = leftover / "rootfs" / "proc"
                if locked.exists():
                    os.chmod(locked, 0o755)  # noqa: S103  # test cleanup
                shutil.rmtree(leftover, ignore_errors=True)

        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == []
        assert len(cleanup_threads) == 1
        assert cleanup_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_unremovable_export_staging_logs_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec._staging.shutil.rmtree",
                    side_effect=PermissionError("denied"),
                ),
            ):
                await OciTarget(path=str(oci_path)).export(
                    dockerfile="FROM base\n",
                    tag="containerspec-oci:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            (leftover,) = list(tmp_path.glob(".containerspec-export-*"))
            (failure,) = log_records(caplog, "containerspec.export.cleanup_failed")
            assert failure.levelno == logging.WARNING
            assert getattr(failure, "path", None) == str(leftover)
            assert "denied" in getattr(failure, "error", "")
            assert not log_records(caplog, "containerspec.export.cleaned")
        finally:
            for leftover in tmp_path.glob(".containerspec-export-*"):
                shutil.rmtree(leftover, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_publish_finishes_then_raises_cancelled(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import remove_tree

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = write_oci_archive

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5), "test did not release export cleanup"
            remove_tree(path, event_prefix=event_prefix)

        with patch("containerspec._staging.remove_tree", side_effect=gated_remove):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(cleanup_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            try:
                assert not task.done()
            finally:
                release_cleanup.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert target.exists(hash=hash_16, client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_failure_preserves_primary_error(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import remove_tree

        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = RuntimeError("producer boom")

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5), "test did not release export cleanup"
            remove_tree(path, event_prefix=event_prefix)

        with patch("containerspec._staging.remove_tree", side_effect=gated_remove):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag="containerspec-oci:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(cleanup_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            try:
                assert not task.done()
            finally:
                release_cleanup.set()

            with pytest.raises(RuntimeError, match="producer boom"):
                await asyncio.wait_for(task, timeout=5)

        _assert_published_artifact_untouched(oci_path, sidecar_before)


class TestConcurrentPublication:
    def test_publish_lock_requires_posix_fcntl_flock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(targets_mod, "_fcntl", None)
        with (
            pytest.raises(RuntimeError, match=r"fcntl\.flock"),
            targets_mod._publish_lock(tmp_path / "image.tar"),
        ):
            pass

    @pytest.mark.asyncio
    async def test_concurrent_exports_never_certify_mismatched_bytes(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"artifact-a-bytes"
        bytes_b = b"artifact-b-bytes"
        rendezvous = threading.Barrier(2, timeout=5)
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            payload = bytes_a if hash_a in tag else bytes_b
            Path(output_path).write_bytes(payload)
            await asyncio.to_thread(rendezvous.wait)

        backend.solve_and_export.side_effect = produce_for_tag

        async def export(hash_16: str) -> None:
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag=f"containerspec-oci:sha-{hash_16}",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        async with asyncio.TaskGroup() as group:
            group.create_task(export(hash_a))
            group.create_task(export(hash_b))

        final_bytes = oci_path.read_bytes()
        assert final_bytes in {bytes_a, bytes_b}
        artifact_gen = hash_a if final_bytes == bytes_a else hash_b
        other_gen = hash_b if artifact_gen == hash_a else hash_a

        sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
        sidecar_gen = sidecar["hash"]
        assert sidecar_gen == artifact_gen

        target = OciTarget(path=str(oci_path))
        assert target.exists(hash=artifact_gen, client=None) is True
        assert target.exists(hash=other_gen, client=None) is False

        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_paused_publisher_leaves_coherent_artifact_and_sidecar(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"artifact-a-bytes"
        bytes_b = b"artifact-b-bytes"
        a_in_sidecar = threading.Event()
        release_a_sidecar = threading.Event()
        b_entered_publish = threading.Event()
        b_entered_sidecar = threading.Event()
        real_publish = targets_mod._publish_staged_artifact
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            Path(output_path).write_bytes(bytes_a if hash_a in tag else bytes_b)

        backend.solve_and_export.side_effect = produce_for_tag

        def gated_publish(
            staged: Path,
            final_path: Path,
            *,
            hash_16: str,
            spec_json: str,
            artifact_size: int,
            artifact_sha256: str,
            target_params: dict[str, Any] | None,
        ) -> None:
            if hash_16 == hash_b:
                b_entered_publish.set()
            real_publish(
                staged,
                final_path,
                hash_16=hash_16,
                spec_json=spec_json,
                artifact_size=artifact_size,
                artifact_sha256=artifact_sha256,
                target_params=target_params,
            )

        def gated_write_sidecar(path: str, **kwargs: Any) -> None:
            if kwargs.get("hash_16") == hash_a:
                a_in_sidecar.set()
                assert release_a_sidecar.wait(timeout=5), "test did not release publisher A"
            elif kwargs.get("hash_16") == hash_b:
                b_entered_sidecar.set()
            write_sidecar(path, **kwargs)

        async def export(hash_16: str) -> None:
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag=f"containerspec-oci:sha-{hash_16}",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.targets._publish_staged_artifact", side_effect=gated_publish),
            patch("containerspec.targets.write_sidecar", side_effect=gated_write_sidecar),
        ):
            task_a = asyncio.create_task(export(hash_a))
            task_b: asyncio.Task[None] | None = None
            try:
                assert await asyncio.to_thread(a_in_sidecar.wait, 5)
                task_b = asyncio.create_task(export(hash_b))
                assert await asyncio.to_thread(b_entered_publish.wait, 5)
                await asyncio.sleep(0.05)
                assert not b_entered_sidecar.is_set()
                assert oci_path.read_bytes() == bytes_a
            finally:
                release_a_sidecar.set()
            await asyncio.wait_for(task_a, timeout=5)
            assert task_b is not None
            await asyncio.wait_for(task_b, timeout=5)

            target = OciTarget(path=str(oci_path))
            assert oci_path.read_bytes() == bytes_b
            sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
            assert sidecar["hash"] == hash_b
            assert target.exists(hash=hash_b, client=None) is True
            assert target.exists(hash=hash_a, client=None) is False

        assert integrity_reasons(caplog) == []
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    def test_cross_process_publications_leave_coherent_artifact_and_sidecar(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"process-a-artifact-bytes"
        bytes_b = b"process-b-artifact-bytes"
        staged_a = tmp_path / "staged-a.tar"
        staged_b = tmp_path / "staged-b.tar"
        staged_a.write_bytes(bytes_a)
        staged_b.write_bytes(bytes_b)

        a_in_sidecar = tmp_path / "a_in_sidecar"
        b_entered = tmp_path / "b_entered"
        release_a = tmp_path / "release_a"

        worker_script = "\n".join(
            [
                "import sys, time",
                "from pathlib import Path",
                "import containerspec.targets as t",
                "from containerspec._staging import validate_and_hash_artifact",
                "from containerspec.rootfs import write_sidecar as real_write",
                "mode, staged_s, final_s, hash_16, marker_s, release_s = sys.argv[1:7]",
                "staged, final_path = Path(staged_s), Path(final_s)",
                "marker, release = Path(marker_s), Path(release_s)",
                "size, sha = validate_and_hash_artifact(staged)",
                "if mode == 'pause':",
                "    def gated(path, **kw):",
                "        marker.write_text('ready')",
                "        deadline = time.monotonic() + 5.0",
                "        while not release.exists():",
                "            if time.monotonic() > deadline:",
                "                raise TimeoutError('release signal never arrived')",
                "            time.sleep(0.01)",
                "        real_write(path, **kw)",
                "    t.write_sidecar = gated",
                "else:",
                "    marker.write_text('entered')",
                "t._publish_staged_artifact(",
                "    staged, final_path,",
                "    hash_16=hash_16, spec_json='{}',",
                "    artifact_size=size, artifact_sha256=sha, target_params=None,",
                ")",
            ]
        )

        def _wait_for_path(path: Path, *, timeout: float = 5.0) -> None:
            deadline = time.monotonic() + timeout
            while not path.exists():
                assert time.monotonic() < deadline, f"timed out waiting for {path.name}"
                time.sleep(0.01)

        proc_a = subprocess.Popen(  # noqa: S603  # fixed test script with current Python interpreter
            [
                sys.executable,
                "-c",
                worker_script,
                "pause",
                str(staged_a),
                str(oci_path),
                hash_a,
                str(a_in_sidecar),
                str(release_a),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc_b: subprocess.Popen[str] | None = None
        try:
            _wait_for_path(a_in_sidecar)
            proc_b = subprocess.Popen(  # noqa: S603  # fixed test script with current Python interpreter
                [
                    sys.executable,
                    "-c",
                    worker_script,
                    "contend",
                    str(staged_b),
                    str(oci_path),
                    hash_b,
                    str(b_entered),
                    str(release_a),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_for_path(b_entered)
            time.sleep(0.05)
            assert proc_b.poll() is None, "second process bypassed cross-process publication lock"
            assert oci_path.read_bytes() == bytes_a
        finally:
            release_a.write_text("go")
            for proc in (proc_a, proc_b):
                if proc is None:
                    continue
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)

        out_a, err_a = proc_a.communicate(timeout=5)
        assert proc_b is not None
        out_b, err_b = proc_b.communicate(timeout=5)
        assert proc_a.returncode == 0, f"proc_a failed: stdout={out_a!r} stderr={err_a!r}"
        assert proc_b.returncode == 0, f"proc_b failed: stdout={out_b!r} stderr={err_b!r}"

        target = OciTarget(path=str(oci_path))
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert oci_path.read_bytes() == bytes_b
            sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
            assert sidecar["hash"] == hash_b
            assert target.exists(hash=hash_b, client=None) is True
            assert target.exists(hash=hash_a, client=None) is False
        assert integrity_reasons(caplog) == []

    @pytest.mark.asyncio
    async def test_mixed_artifact_and_sidecar_generations_fail_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            payload = b"artifact-a-bytes" if hash_a in tag else b"artifact-b-bytes"
            Path(output_path).write_bytes(payload)

        backend.solve_and_export.side_effect = produce_for_tag
        target = OciTarget(path=str(oci_path))

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_a}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        sidecar_a_text = sidecar_path.read_text()

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_b}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        sidecar_path.write_text(sidecar_a_text)

        assert oci_path.read_bytes() == b"artifact-b-bytes"
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash=hash_a, client=None) is False
            assert target.exists(hash=hash_b, client=None) is False
        assert "artifact_sha256_mismatch" in integrity_reasons(caplog)
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    def test_file_targets_implement_preflight_protocol(self, tmp_path: Path) -> None:
        assert isinstance(OciTarget(path=str(tmp_path / "image.tar")), PreflightTarget)
        assert isinstance(
            FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4")), PreflightTarget
        )
        assert not isinstance(DockerTarget(name="example/app"), PreflightTarget)

    @pytest.mark.parametrize(
        "target_kind",
        ["oci", "rootfs_mke2fs", "rootfs_oci2rootfs"],
        ids=["oci", "rootfs-mke2fs", "rootfs-oci2rootfs"],
    )
    @pytest.mark.asyncio
    async def test_direct_export_fails_fast_without_posix_flock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target_kind: str
    ) -> None:
        monkeypatch.setattr(targets_mod, "_fcntl", None)
        backend = AsyncMock()
        target: OciTarget | FirecrackerRootfsTarget
        if target_kind == "oci":
            artifact_path = tmp_path / "nested" / "image.tar"
            target = OciTarget(path=str(artifact_path))
            tag = "containerspec-oci:sha-abc123def4567890"
        elif target_kind == "rootfs_mke2fs":
            artifact_path = tmp_path / "nested" / "rootfs.ext4"
            target = FirecrackerRootfsTarget(path=str(artifact_path), size_mb=64)
            tag = "containerspec-rootfs:sha-abc123def4567890"
        else:
            artifact_path = tmp_path / "nested" / "rootfs.ext4"
            target = FirecrackerRootfsTarget(
                path=str(artifact_path), size_mb=64, converter="oci2rootfs"
            )
            tag = "containerspec-rootfs:sha-abc123def4567890"

        with (
            patch("containerspec.targets.check_mke2fs") as mock_check_mke2fs,
            patch("containerspec.targets.create_ext4", new_callable=AsyncMock) as mock_create_ext4,
            patch(
                "containerspec.targets.convert_oci_to_rootfs", new_callable=AsyncMock
            ) as mock_convert,
            pytest.raises(RuntimeError, match=r"POSIX fcntl\.flock"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag=tag,
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        backend.solve_and_export.assert_not_awaited()
        mock_check_mke2fs.assert_not_called()
        mock_create_ext4.assert_not_awaited()
        mock_convert.assert_not_awaited()
        assert not artifact_path.parent.exists()

    @pytest.mark.parametrize("target_kind", ["oci", "rootfs"], ids=["oci", "rootfs"])
    @pytest.mark.asyncio
    async def test_image_spec_build_fails_fast_without_posix_flock(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        target_kind: str,
    ) -> None:
        monkeypatch.setattr(targets_mod, "_fcntl", None)
        debug_tmp = tmp_path / "debug-tmp"
        debug_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(debug_tmp))
        src = tmp_path / "app.py"
        src.write_text("print('hello')\n")
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        target: OciTarget | FirecrackerRootfsTarget = (
            OciTarget(path=str(tmp_path / "image.tar"))
            if target_kind == "oci"
            else FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)
        )
        backend = AsyncMock()

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch.object(ImageSpec, "_prepare_build_context") as mock_stage,
            patch("containerspec.targets.check_mke2fs") as mock_check_mke2fs,
            patch("containerspec.targets.create_ext4", new_callable=AsyncMock) as mock_create_ext4,
            pytest.raises(BuildError, match=r"POSIX fcntl\.flock") as exc_info,
        ):
            await spec.build(target, client=None, backend=backend)

        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert "POSIX fcntl.flock" in str(exc_info.value.__cause__)
        assert len(log_records(caplog, "containerspec.build.failed")) == 1
        assert list(debug_tmp.glob("containerspec-failed-*.Dockerfile")) == []
        mock_stage.assert_not_called()
        backend.solve_and_export.assert_not_awaited()
        mock_check_mke2fs.assert_not_called()
        mock_create_ext4.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_image_spec_build_returns_cached_artifact_without_posix_flock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        oci_path = tmp_path / "image.tar"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = OciTarget(path=str(oci_path))

        backend = AsyncMock()
        backend.supports_buildkit = True

        async def produce_oci(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            assert isinstance(output_path, str)
            Path(output_path).write_bytes(b"cached-oci-bytes")

        backend.solve_and_export.side_effect = produce_oci

        first = await spec.build(target, client=None, backend=backend)
        assert first.path == str(oci_path)
        assert oci_path.read_bytes() == b"cached-oci-bytes"
        backend.solve_and_export.assert_awaited_once()

        monkeypatch.setattr(targets_mod, "_fcntl", None)
        backend.solve_and_export.reset_mock()
        with patch.object(ImageSpec, "_prepare_build_context") as mock_stage:
            second = await spec.build(target, client=None, backend=backend)

        assert second == OciArtifact(path=str(oci_path), hash=first.hash)
        mock_stage.assert_not_called()
        backend.solve_and_export.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_publication_retains_sibling_lockfile_with_stable_inode(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "image.tar"
        lock_path = tmp_path / f".{oci_path.name}.containerspec.lock"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            payload = b"first-publication" if hash_a in tag else b"second-publication"
            Path(output_path).write_bytes(payload)

        backend.solve_and_export.side_effect = produce_for_tag
        target = OciTarget(path=str(oci_path))

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_a}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        assert lock_path.is_file()
        first_stat = lock_path.stat()

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_b}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        assert lock_path.is_file()
        second_stat = lock_path.stat()
        assert (second_stat.st_dev, second_stat.st_ino) == (first_stat.st_dev, first_stat.st_ino)
        assert oci_path.read_bytes() == b"second-publication"
        assert target.exists(hash=hash_b, client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []


class TestCacheVerificationTelemetry:
    @pytest.mark.parametrize("tamper", [False, True], ids=["matched", "mismatched"])
    def test_cache_verification_emits_start_and_complete_events(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        tamper: bool,
    ) -> None:
        oci_path = tmp_path / "image.tar"
        payload = b"original-payload-bytes"
        oci_path.write_bytes(payload)
        write_artifact_sidecar(
            tmp_path / "image.tar.containerspec.json",
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        if tamper:
            oci_path.write_bytes(b"tampered-payload-bytes")

        ticks = iter([10.0, 10.025])
        monkeypatch.setattr(targets_mod.time, "monotonic", lambda: next(ticks))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            exists = OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None)

        assert exists is (not tamper)
        (start_rec,) = log_records(caplog, "containerspec.cache.verify_start")
        assert start_rec.levelno == logging.DEBUG
        assert getattr(start_rec, "artifact", None) == str(oci_path)
        assert getattr(start_rec, "hash", None) == "abc123def4567890"
        assert getattr(start_rec, "size", None) == len(payload)

        (complete_rec,) = log_records(caplog, "containerspec.cache.verify_complete")
        assert complete_rec.levelno == logging.DEBUG
        assert getattr(complete_rec, "artifact", None) == str(oci_path)
        assert getattr(complete_rec, "hash", None) == "abc123def4567890"
        assert getattr(complete_rec, "size", None) == len(payload)
        assert getattr(complete_rec, "elapsed_seconds", None) == 0.025
        assert getattr(complete_rec, "matched", None) is (not tamper)
        assert log_records(caplog, "containerspec.cache.verify_slow") == []

    def test_slow_cache_verification_emits_warning_when_threshold_exceeded(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        oci_path = tmp_path / "image.tar"
        payload = b"large-artifact-payload"
        oci_path.write_bytes(payload)
        write_artifact_sidecar(
            tmp_path / "image.tar.containerspec.json",
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )

        monkeypatch.setattr(targets_mod, "_SLOW_VERIFY_SECONDS", 0.5)
        ticks = iter([20.0, 20.75])
        monkeypatch.setattr(targets_mod.time, "monotonic", lambda: next(ticks))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is True
            )

        (slow_rec,) = log_records(caplog, "containerspec.cache.verify_slow")
        assert slow_rec.levelno == logging.WARNING
        assert getattr(slow_rec, "artifact", None) == str(oci_path)
        assert getattr(slow_rec, "hash", None) == "abc123def4567890"
        assert getattr(slow_rec, "size", None) == len(payload)
        assert getattr(slow_rec, "elapsed_seconds", None) == 0.75
