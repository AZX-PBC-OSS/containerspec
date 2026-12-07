from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from containerspec.rootfs import (
    MissingToolError,
    _file_sha256,
    _terminate_process,
    check_buildah,
    check_mke2fs,
    convert_oci_to_rootfs,
    create_ext4,
    write_sidecar,
)


class TestTerminateProcess:
    @pytest.mark.asyncio
    async def test_escalates_to_kill_when_sigterm_is_ignored(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        wait_cancelled = asyncio.Event()

        async def never_exits() -> int:
            try:
                await asyncio.Event().wait()
            finally:
                wait_cancelled.set()
            return 0

        proc = MagicMock()
        proc.wait = AsyncMock(side_effect=never_exits)
        monkeypatch.setattr("containerspec.rootfs._TERMINATE_GRACE_SECONDS", 0.01)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            await _terminate_process(proc)

        await asyncio.wait_for(wait_cancelled.wait(), timeout=1)
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        (unreaped,) = [
            r for r in caplog.records if r.message == "containerspec.process.reap_failed"
        ]
        assert getattr(unreaped, "grace_seconds", None) == 0.01

    @pytest.mark.asyncio
    async def test_kill_fallback_returns_after_the_child_is_reaped(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = MagicMock()
        kill_called = asyncio.Event()
        reaped = asyncio.Event()

        async def wait() -> int:
            await asyncio.wait_for(kill_called.wait(), timeout=5)
            reaped.set()
            return -9

        proc.wait = AsyncMock(side_effect=wait)
        proc.kill.side_effect = kill_called.set
        monkeypatch.setattr("containerspec.rootfs._TERMINATE_GRACE_SECONDS", 0.01)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            await _terminate_process(proc)

        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        assert reaped.is_set()
        assert not [r for r in caplog.records if r.message == "containerspec.process.reap_failed"]

    @pytest.mark.asyncio
    async def test_tolerates_a_process_that_already_exited(self) -> None:
        proc = MagicMock()
        proc.terminate.side_effect = ProcessLookupError
        proc.wait = AsyncMock(return_value=0)

        await _terminate_process(proc)

        proc.kill.assert_not_called()


class TestCheckMke2fs:
    def test_raises_when_mke2fs_not_found(self) -> None:
        with (
            patch("containerspec.rootfs.shutil.which", return_value=None),
            pytest.raises(MissingToolError, match="mke2fs not found"),
        ):
            check_mke2fs()

    def test_passes_when_mke2fs_found(self) -> None:
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/sbin/mke2fs"):
            check_mke2fs()


class TestCheckBuildah:
    def test_raises_when_buildah_not_found(self) -> None:
        with (
            patch("containerspec.rootfs.shutil.which", return_value=None),
            pytest.raises(MissingToolError, match="buildah not found"),
        ):
            check_buildah()

    def test_passes_when_buildah_found(self) -> None:
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            check_buildah()


class TestCreateExt4:
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_calls_mke2fs_with_correct_args(self, mock_exec: MagicMock) -> None:
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        mock_exec.return_value = proc
        with patch("containerspec.rootfs.check_mke2fs"):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)
        cmd = list(mock_exec.call_args.args)
        assert "mke2fs" in cmd[0]
        assert "-t" in cmd
        assert "ext4" in cmd
        assert "-d" in cmd
        assert "/tmp/rootfs" in cmd
        assert "/tmp/rootfs.ext4" in cmd
        assert "512M" in cmd

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_on_nonzero_exit_includes_stderr(self, mock_exec: MagicMock) -> None:
        proc = AsyncMock()
        proc.returncode = 1
        proc.communicate.return_value = (b"", b"mke2fs: bad blocks")
        mock_exec.return_value = proc
        with (
            patch("containerspec.rootfs.check_mke2fs"),
            pytest.raises(RuntimeError, match="mke2fs failed"),
        ):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_error_message_contains_stderr(self, mock_exec: MagicMock) -> None:
        proc = AsyncMock()
        proc.returncode = 2
        proc.communicate.return_value = (b"", b"disk full error")
        mock_exec.return_value = proc
        with (
            patch("containerspec.rootfs.check_mke2fs"),
            pytest.raises(RuntimeError, match="disk full error"),
        ):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_cancelling_terminates_and_reaps_mke2fs(
        self, mock_exec: MagicMock, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        proc, started = running_proc
        mock_exec.return_value = proc
        with patch("containerspec.rootfs.check_mke2fs"):
            task = asyncio.create_task(
                create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        proc.terminate.assert_called_once_with()
        proc.wait.assert_awaited()
        proc.kill.assert_not_called()


class TestWriteSidecar:
    def test_writes_valid_json(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(str(sidecar_path), hash_16="abc123def4567890", spec_json='{"base": {}}')
        data = json.loads(sidecar_path.read_text())
        assert data["hash"] == "abc123def4567890"
        assert data["spec"] == {"base": {}}

    def test_atomic_write(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(str(sidecar_path), hash_16="abc123def4567890", spec_json="{}")
        assert sidecar_path.exists()
        assert not (tmp_path / "rootfs.ext4.containerspec.json.tmp").exists()

    def test_stores_bare_hash_not_tag(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(str(sidecar_path), hash_16="0123456789abcdef", spec_json="{}")
        data = json.loads(sidecar_path.read_text())
        # Bare 16-char hash — no "sha-" prefix, no full tag.
        assert data["hash"] == "0123456789abcdef"
        assert "sha-" not in data["hash"]

    def test_records_artifact_size_sha256_and_target_params(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        payload = b"x" * 200_000
        artifact.write_bytes(payload)
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"

        write_sidecar(
            str(sidecar_path),
            hash_16="0123456789abcdef",
            spec_json='{"base": {}}',
            artifact_path=str(artifact),
            target_params={"size_mb": 512},
        )

        data = json.loads(sidecar_path.read_text())
        assert data["artifact_size"] == len(payload)
        assert data["artifact_sha256"] == hashlib.sha256(payload).hexdigest()
        assert data["target_params"] == {"size_mb": 512}

    def test_missing_artifact_raises_and_writes_no_sidecar(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        with pytest.raises(FileNotFoundError):
            write_sidecar(
                str(sidecar_path),
                hash_16="0123456789abcdef",
                spec_json="{}",
                artifact_path=str(tmp_path / "missing.ext4"),
            )
        assert not sidecar_path.exists()

    def test_empty_artifact_raises_and_leaves_existing_sidecar_untouched(
        self, tmp_path: Path
    ) -> None:
        artifact = tmp_path / "rootfs.ext4"
        artifact.write_bytes(b"")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        sidecar_path.write_text('{"hash": "previously-published"}')

        with pytest.raises(ValueError, match="empty"):
            write_sidecar(
                str(sidecar_path),
                hash_16="0123456789abcdef",
                spec_json="{}",
                artifact_path=str(artifact),
            )

        assert sidecar_path.read_text() == '{"hash": "previously-published"}'
        assert list(tmp_path.glob(".containerspec-*.tmp")) == []

    def test_directory_artifact_raises(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        artifact.mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            write_sidecar(
                str(tmp_path / "rootfs.ext4.containerspec.json"),
                hash_16="0123456789abcdef",
                spec_json="{}",
                artifact_path=str(artifact),
            )

    def test_symlink_artifact_raises(self, tmp_path: Path) -> None:
        linked = tmp_path / "real.ext4"
        linked.write_bytes(b"payload")
        link = tmp_path / "rootfs.ext4"
        link.symlink_to(linked)
        with pytest.raises(ValueError, match="not a regular file"):
            write_sidecar(
                str(tmp_path / "rootfs.ext4.containerspec.json"),
                hash_16="0123456789abcdef",
                spec_json="{}",
                artifact_path=str(link),
            )

    def test_records_precomputed_artifact_integrity_fields(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        digest = hashlib.sha256(b"staged bytes").hexdigest()

        write_sidecar(
            str(sidecar_path),
            hash_16="0123456789abcdef",
            spec_json="{}",
            artifact_size=12,
            artifact_sha256=digest,
        )

        data = json.loads(sidecar_path.read_text())
        assert data["artifact_size"] == 12
        assert data["artifact_sha256"] == digest

    @pytest.mark.parametrize(
        ("fields", "match"),
        [
            pytest.param({"artifact_size": 12}, "together", id="size-only"),
            pytest.param({"artifact_sha256": "ab" * 32}, "together", id="digest-only"),
            pytest.param(
                {"artifact_size": 0, "artifact_sha256": "ab" * 32}, "positive", id="zero-size"
            ),
            pytest.param({"artifact_size": 12, "artifact_sha256": ""}, "non-empty", id="no-digest"),
        ],
    )
    def test_rejects_incomplete_or_invalid_precomputed_integrity_fields(
        self, tmp_path: Path, fields: dict[str, object], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            write_sidecar(
                str(tmp_path / "rootfs.ext4.containerspec.json"),
                hash_16="0123456789abcdef",
                spec_json="{}",
                **fields,
            )

    def test_rejects_artifact_path_with_precomputed_integrity_fields(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        artifact.write_bytes(b"payload")
        with pytest.raises(ValueError, match="mutually exclusive"):
            write_sidecar(
                str(tmp_path / "rootfs.ext4.containerspec.json"),
                hash_16="0123456789abcdef",
                spec_json="{}",
                artifact_path=str(artifact),
                artifact_size=7,
                artifact_sha256="ab" * 32,
            )

    def test_cleans_up_temp_file_on_replace_failure(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        with (
            patch("containerspec.rootfs.os.replace", side_effect=OSError("disk full")),
            pytest.raises(OSError, match="disk full"),
        ):
            write_sidecar(str(sidecar_path), hash_16="0123456789abcdef", spec_json="{}")
        assert list(tmp_path.iterdir()) == []

    def test_cleans_up_temp_file_on_base_exception(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        with (
            patch("containerspec.rootfs.os.replace", side_effect=KeyboardInterrupt()),
            pytest.raises(KeyboardInterrupt),
        ):
            write_sidecar(str(sidecar_path), hash_16="0123456789abcdef", spec_json="{}")
        assert list(tmp_path.iterdir()) == []

    def test_closes_fd_and_removes_temp_file_when_fdopen_fails(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        with (
            patch("containerspec.rootfs.os.fdopen", side_effect=OSError("fdopen failed")),
            patch("containerspec.rootfs.os.close", wraps=os.close) as mock_close,
            pytest.raises(OSError, match="fdopen failed"),
        ):
            write_sidecar(str(sidecar_path), hash_16="0123456789abcdef", spec_json="{}")
        mock_close.assert_called_once()
        assert list(tmp_path.iterdir()) == []


class TestFileSha256:
    def test_streams_large_file_across_multiple_chunks(self, tmp_path: Path) -> None:
        artifact = tmp_path / "large.bin"
        payload = bytes(range(256)) * 1024  # 256 KiB (> 64 KiB chunk size)
        artifact.write_bytes(payload)
        assert _file_sha256(artifact) == hashlib.sha256(payload).hexdigest()


class TestConvertOciToRootfs:
    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_runs_docker_with_oci2rootfs(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        mock_exec.return_value = proc
        await convert_oci_to_rootfs(
            oci_tar_path="/tmp/oci.tar",
            dest="/tmp/rootfs.ext4",
            size_mb=512,
        )
        assert mock_exec.call_count == 2
        docker_cmd = list(mock_exec.call_args_list[1].args)
        assert docker_cmd[0] == "docker"
        assert "run" in docker_cmd
        assert "--rm" in docker_cmd
        assert "oci2rootfs:latest" in docker_cmd
        assert "/oci" in docker_cmd
        assert "--output" in docker_cmd
        assert "/output/rootfs.ext4" in docker_cmd
        assert "--size" in docker_cmd
        assert "512M" in docker_cmd
        mock_move.assert_called_once()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_extracts_oci_tarball_first(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        mock_exec.return_value = proc
        await convert_oci_to_rootfs(
            oci_tar_path="/tmp/oci.tar",
            dest="/tmp/rootfs.ext4",
            size_mb=256,
        )
        first_cmd = list(mock_exec.call_args_list[0].args)
        assert first_cmd[0] == "tar"
        assert "xf" in first_cmd
        assert "/tmp/oci.tar" in first_cmd
        assert "-C" in first_cmd

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_on_nonzero_docker_exit(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        proc_ok = AsyncMock()
        proc_ok.returncode = 0
        proc_ok.communicate.return_value = (b"", b"")
        proc_fail = AsyncMock()
        proc_fail.returncode = 1
        proc_fail.communicate.return_value = (b"", b"oci2rootfs boom")
        mock_exec.side_effect = [proc_ok, proc_fail]
        with pytest.raises(RuntimeError, match="oci2rootfs failed"):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
            )
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_tar_extract_failure_raises(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        proc_fail = AsyncMock()
        proc_fail.returncode = 1
        proc_fail.communicate.return_value = (b"", b"tar: bad archive")
        mock_exec.return_value = proc_fail
        with pytest.raises(RuntimeError, match="tar extract failed"):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
            )
        assert mock_exec.call_count == 1
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_cancelling_terminates_the_running_container(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        running_proc: tuple[MagicMock, asyncio.Event],
    ) -> None:
        extract = AsyncMock()
        extract.returncode = 0
        extract.communicate.return_value = (b"", b"")
        convert, started = running_proc
        mock_exec.side_effect = [extract, convert]

        task = asyncio.create_task(
            convert_oci_to_rootfs(oci_tar_path="/tmp/oci.tar", dest="/tmp/rootfs.ext4", size_mb=512)
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        convert.terminate.assert_called_once_with()
        convert.wait.assert_awaited()
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_converter_image_passed_through(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")
        mock_exec.return_value = proc
        await convert_oci_to_rootfs(
            oci_tar_path="/tmp/oci.tar",
            dest="/tmp/rootfs.ext4",
            size_mb=64,
            converter_image="myreg/oci2rootfs:v2",
        )
        docker_cmd = list(mock_exec.call_args_list[1].args)
        assert "myreg/oci2rootfs:v2" in docker_cmd

    @pytest.mark.asyncio
    async def test_removes_read_only_work_dir_subtree(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-work"
        work_dir.mkdir()
        dest = tmp_path / "rootfs.ext4"

        async def fake_exec(*cmd: str, **kwargs: object) -> AsyncMock:
            proc = AsyncMock()
            proc.returncode = 0
            proc.communicate.return_value = (b"", b"")
            if cmd[0] == "tar":
                locked = work_dir / "oci" / "blobs"
                locked.mkdir(parents=True)
                (locked / "layer.tar").write_bytes(b"layer")
                os.chmod(locked, 0o555)  # noqa: S103  # test fixture simulating read-only archive dir
            elif cmd[0] == "docker":
                (work_dir / "output" / "rootfs.ext4").write_bytes(b"ext4-bytes")
            return proc

        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
                patch("containerspec.rootfs.asyncio.create_subprocess_exec", side_effect=fake_exec),
            ):
                await convert_oci_to_rootfs(
                    oci_tar_path=str(tmp_path / "oci.tar"),
                    dest=str(dest),
                    size_mb=64,
                )
        finally:
            locked = work_dir / "oci" / "blobs"
            if locked.exists():
                os.chmod(locked, 0o700)
            shutil.rmtree(work_dir, ignore_errors=True)

        assert not work_dir.exists()
        assert dest.read_bytes() == b"ext4-bytes"
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

    @pytest.mark.asyncio
    async def test_logs_warning_when_work_dir_cleanup_fails(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-stuck"
        work_dir.mkdir()
        proc = AsyncMock()
        proc.returncode = 0
        proc.communicate.return_value = (b"", b"")

        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
                patch("containerspec.rootfs.asyncio.create_subprocess_exec", return_value=proc),
                patch("containerspec.rootfs.shutil.move"),
                patch(
                    "containerspec._staging.shutil.rmtree",
                    side_effect=PermissionError("denied"),
                ),
            ):
                await convert_oci_to_rootfs(
                    oci_tar_path="/tmp/oci.tar",
                    dest=str(tmp_path / "rootfs.ext4"),
                    size_mb=64,
                )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

        (failure,) = [
            r for r in caplog.records if r.message == "containerspec.oci2rootfs.cleanup_failed"
        ]
        assert getattr(failure, "path", None) == str(work_dir)
        assert "denied" in getattr(failure, "error", "")
