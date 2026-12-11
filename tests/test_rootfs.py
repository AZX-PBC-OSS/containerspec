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

from containerspec import BuildError
from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import (
    _OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS,
    MissingToolError,
    check_buildah,
    check_mke2fs,
    convert_oci_to_rootfs,
    create_ext4,
    write_sidecar,
)
from containerspec.validation import SpecValidationError
from tests.conftest import FakeClock, log_records, make_proc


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
        mock_exec.return_value = make_proc(returncode=0)
        with patch("containerspec.rootfs.check_mke2fs", autospec=True):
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
    async def test_raises_on_nonzero_exit_includes_stderr(
        self, mock_exec: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        assert issubclass(BuildError, RuntimeError)
        mock_exec.return_value = make_proc(returncode=1, stderr=b"mke2fs: bad blocks")
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            pytest.raises(BuildError, match="mke2fs failed") as exc_info,
        ):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)
        err = exc_info.value
        assert err.cmd == [
            "mke2fs",
            "-t",
            "ext4",
            "-d",
            "/tmp/rootfs",
            "/tmp/rootfs.ext4",
            "512M",
        ]
        assert err.returncode == 1
        assert err.stderr == "mke2fs: bad blocks"
        (failed_log,) = log_records(caplog, "containerspec.mke2fs.failed")
        assert getattr(failed_log, "rc", None) == 1
        assert getattr(failed_log, "stderr", None) == "mke2fs: bad blocks"

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_error_message_contains_stderr(
        self, mock_exec: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_exec.return_value = make_proc(returncode=2, stderr=b"disk full error \xff")
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            pytest.raises(BuildError, match="disk full error") as exc_info,
        ):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)
        err = exc_info.value
        assert err.cmd == [
            "mke2fs",
            "-t",
            "ext4",
            "-d",
            "/tmp/rootfs",
            "/tmp/rootfs.ext4",
            "512M",
        ]
        assert err.returncode == 2
        assert err.stderr == "disk full error \ufffd"
        (failed_log,) = log_records(caplog, "containerspec.mke2fs.failed")
        assert getattr(failed_log, "rc", None) == 2
        assert getattr(failed_log, "stderr", None) == "disk full error \ufffd"

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_buildah_unshare_prefixes_mke2fs_and_keeps_label(
        self, mock_exec: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_exec.return_value = make_proc(returncode=0)
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            patch("containerspec.rootfs.check_buildah", autospec=True) as check_buildah,
        ):
            await create_ext4(
                rootfs_dir="/tmp/rootfs",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
                buildah_unshare=True,
            )
        check_buildah.assert_called_once_with()
        assert list(mock_exec.call_args.args) == [
            "buildah",
            "unshare",
            "--",
            "mke2fs",
            "-t",
            "ext4",
            "-d",
            "/tmp/rootfs",
            "/tmp/rootfs.ext4",
            "512M",
        ]
        assert log_records(caplog, "containerspec.mke2fs.run")

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_default_keeps_host_mke2fs_without_buildah_check(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.return_value = make_proc(returncode=0)
        with (
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            patch("containerspec.rootfs.check_buildah", autospec=True) as check_buildah,
        ):
            await create_ext4(rootfs_dir="/tmp/rootfs", dest="/tmp/rootfs.ext4", size_mb=512)
        check_buildah.assert_not_called()
        assert next(iter(mock_exec.call_args.args)) == "mke2fs"

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_buildah_unshare_requires_buildah_before_running_mke2fs(
        self, mock_exec: MagicMock
    ) -> None:
        with (
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            patch(
                "containerspec.rootfs.check_buildah",
                autospec=True,
                side_effect=MissingToolError("buildah not found"),
            ),
            pytest.raises(MissingToolError, match="buildah not found"),
        ):
            await create_ext4(
                rootfs_dir="/tmp/rootfs",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
                buildah_unshare=True,
            )
        mock_exec.assert_not_called()

    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_cancelling_terminates_and_reaps_mke2fs(
        self, mock_exec: MagicMock, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        proc, started = running_proc
        mock_exec.return_value = proc
        with patch("containerspec.rootfs.check_mke2fs", autospec=True):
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

    def test_records_precomputed_artifact_integrity_fields_and_target_params(
        self, tmp_path: Path
    ) -> None:
        artifact = tmp_path / "rootfs.ext4"
        payload = b"x" * 200_000
        artifact.write_bytes(payload)
        size, digest = validate_and_hash_artifact(artifact)
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"

        write_sidecar(
            str(sidecar_path),
            hash_16="0123456789abcdef",
            spec_json='{"base": {}}',
            artifact_size=size,
            artifact_sha256=digest,
            target_params={"size_mb": 512},
        )

        data = json.loads(sidecar_path.read_text())
        assert data["artifact_size"] == len(payload)
        assert data["artifact_sha256"] == hashlib.sha256(payload).hexdigest()
        assert data["target_params"] == {"size_mb": 512}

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
        with pytest.raises(ValueError, match=match) as exc_info:
            write_sidecar(
                str(tmp_path / "rootfs.ext4.containerspec.json"),
                hash_16="0123456789abcdef",
                spec_json="{}",
                **fields,  # type: ignore[arg-type]
            )

        # Sidecar integrity is a host-side invariant, not caller spec validation.
        assert not isinstance(exc_info.value, SpecValidationError)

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

    def test_cleans_up_temp_file_when_write_fails(self, tmp_path: Path) -> None:
        import tempfile

        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        real_ntf = tempfile.NamedTemporaryFile

        def failing_ntf(*args: object, **kwargs: object) -> object:
            handle = real_ntf(*args, **kwargs)  # type: ignore[call-overload]

            class _FailingWriter:
                name = handle.name

                def __enter__(self) -> _FailingWriter:
                    return self

                def __exit__(self, *exc: object) -> None:
                    handle.close()

                def write(self, _data: str) -> int:
                    raise OSError("disk full")

            return _FailingWriter()

        with (
            patch("containerspec.rootfs.tempfile.NamedTemporaryFile", side_effect=failing_ntf),
            pytest.raises(OSError, match="disk full"),
        ):
            write_sidecar(str(sidecar_path), hash_16="0123456789abcdef", spec_json="{}")
        assert list(tmp_path.iterdir()) == []

    def test_writes_non_ascii_utf8_spec_json(self, tmp_path: Path) -> None:
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(
            str(sidecar_path),
            hash_16="0123456789abcdef",
            spec_json=json.dumps({"note": "café 日本語"}),
        )
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert data["spec"]["note"] == "café 日本語"


class TestConvertOciToRootfs:
    @pytest.mark.parametrize(
        "converter_image",
        [
            pytest.param("bad image", id="space"),
            pytest.param("img\nUSER root", id="newline-injection"),
            pytest.param("img@", id="missing-digest"),
        ],
    )
    @pytest.mark.asyncio
    async def test_rejects_an_invalid_converter_image_before_running(
        self, converter_image: str
    ) -> None:
        with (
            patch("containerspec.rootfs.asyncio.create_subprocess_exec") as mock_exec,
            pytest.raises(ValueError, match="converter_image"),
        ):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
                converter_image=converter_image,
            )

        mock_exec.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_runs_docker_with_oci2rootfs(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        mock_exec.side_effect = lambda *_a, **_kw: make_proc(returncode=0)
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
        assert "--name" in docker_cmd
        name_val = docker_cmd[docker_cmd.index("--name") + 1]
        assert name_val.startswith("containerspec-oci2rootfs-")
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
        mock_exec.side_effect = lambda *_a, **_kw: make_proc(returncode=0)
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
    async def test_raises_on_nonzero_docker_exit_and_removes_container_before_work_dir(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-fail"
        work_dir.mkdir()
        events: list[str] = []

        proc_ok = make_proc(returncode=0)
        proc_fail = make_proc(returncode=1, stderr=b"oci2rootfs boom")
        proc_rm = make_proc(returncode=0)

        async def rm_wait() -> int:
            assert work_dir.exists()
            events.append("docker_rm")
            return 0

        proc_rm.wait = AsyncMock(side_effect=rm_wait)
        mock_exec.side_effect = [proc_ok, proc_fail, proc_rm]

        from containerspec._staging import remove_tree_async as real_remove_tree_async

        async def tracking_remove(
            path: str, *, event_prefix: str = "containerspec.context"
        ) -> None:
            events.append("remove_work_dir")
            await real_remove_tree_async(path, event_prefix=event_prefix)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
            patch(
                "containerspec.rootfs.remove_tree_async",
                autospec=True,
                side_effect=tracking_remove,
            ),
            pytest.raises(BuildError, match=r"oci2rootfs\.convert failed") as exc_info,
        ):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
            )

        assert mock_exec.call_count == 3
        run_cmd = list(mock_exec.call_args_list[1].args)
        err = exc_info.value
        assert err.cmd == run_cmd
        assert err.returncode == 1
        assert err.stderr == "oci2rootfs boom"
        (failed_log,) = log_records(caplog, "containerspec.oci2rootfs.convert.failed")
        assert getattr(failed_log, "rc", None) == 1
        assert getattr(failed_log, "stderr", None) == "oci2rootfs boom"
        container_name = run_cmd[run_cmd.index("--name") + 1]
        rm_cmd = list(mock_exec.call_args_list[2].args)
        assert rm_cmd == ["docker", "rm", "-f", container_name]
        assert events == ["docker_rm", "remove_work_dir"]
        assert not work_dir.exists()
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_tar_extract_failure_raises(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_exec.return_value = make_proc(returncode=1, stderr=b"tar: bad archive")
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            pytest.raises(BuildError, match=r"oci2rootfs\.extract failed") as exc_info,
        ):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar",
                dest="/tmp/rootfs.ext4",
                size_mb=512,
            )
        assert mock_exec.call_count == 1
        err = exc_info.value
        assert err.cmd == list(mock_exec.call_args.args)
        assert err.returncode == 1
        assert err.stderr == "tar: bad archive"
        (failed_log,) = log_records(caplog, "containerspec.oci2rootfs.extract.failed")
        assert getattr(failed_log, "rc", None) == 1
        assert getattr(failed_log, "stderr", None) == "tar: bad archive"
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_cancelling_reaps_cli_and_force_removes_daemon_container_before_work_dir(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        running_proc: tuple[MagicMock, asyncio.Event],
        tmp_path: Path,
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-cancel"
        work_dir.mkdir()
        extract = make_proc(returncode=0)
        convert, started = running_proc
        rm_started = asyncio.Event()
        release_rm = asyncio.Event()
        events: list[str] = []

        rm_proc = make_proc(returncode=0)

        async def rm_wait() -> int:
            assert work_dir.exists()
            events.append("docker_rm_start")
            rm_started.set()
            await asyncio.wait_for(release_rm.wait(), timeout=5)
            events.append("docker_rm_done")
            return 0

        rm_proc.wait = AsyncMock(side_effect=rm_wait)
        mock_exec.side_effect = [extract, convert, rm_proc]

        from containerspec._staging import remove_tree_async as real_remove_tree_async

        async def tracking_remove(
            path: str, *, event_prefix: str = "containerspec.context"
        ) -> None:
            events.append("remove_work_dir")
            await real_remove_tree_async(path, event_prefix=event_prefix)

        with (
            patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
            patch(
                "containerspec.rootfs.remove_tree_async",
                autospec=True,
                side_effect=tracking_remove,
            ),
        ):
            task = asyncio.create_task(
                convert_oci_to_rootfs(
                    oci_tar_path="/tmp/oci.tar", dest="/tmp/rootfs.ext4", size_mb=512
                )
            )
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            # Wait until daemon removal is in flight, then send a repeat cancel
            # to prove docker rm -f is shielded until completion.
            await asyncio.wait_for(rm_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release_rm.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        convert.terminate.assert_called_once_with()
        convert.wait.assert_awaited()
        run_cmd = list(mock_exec.call_args_list[1].args)
        container_name = run_cmd[run_cmd.index("--name") + 1]
        rm_cmd = list(mock_exec.call_args_list[2].args)
        assert rm_cmd == ["docker", "rm", "-f", container_name]
        assert events == ["docker_rm_start", "docker_rm_done", "remove_work_dir"]
        assert not work_dir.exists()
        mock_move.assert_not_called()

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_no_such_container_on_rm_is_quiet_and_removes_work_dir(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-gone"
        work_dir.mkdir()
        proc_ok = make_proc(returncode=0)
        proc_fail = make_proc(returncode=1, stderr=b"oci2rootfs boom")
        proc_rm = make_proc(returncode=1, stderr=b"Error response from daemon: No such container")
        mock_exec.side_effect = [proc_ok, proc_fail, proc_rm]

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
            pytest.raises(BuildError, match=r"oci2rootfs\.convert failed") as exc_info,
        ):
            await convert_oci_to_rootfs(
                oci_tar_path="/tmp/oci.tar", dest="/tmp/rootfs.ext4", size_mb=512
            )

        err = exc_info.value
        assert err.cmd == list(mock_exec.call_args_list[1].args)
        assert err.returncode == 1
        assert err.stderr == "oci2rootfs boom"
        (failed_log,) = log_records(caplog, "containerspec.oci2rootfs.convert.failed")
        assert getattr(failed_log, "rc", None) == 1
        assert getattr(failed_log, "stderr", None) == "oci2rootfs boom"
        assert not work_dir.exists()
        assert not log_records(caplog, "containerspec.oci2rootfs.cleanup_failed")

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rm_failure_warns_and_retains_work_dir(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-retain-err"
        work_dir.mkdir()
        proc_ok = make_proc(returncode=0)
        proc_fail = make_proc(returncode=1, stderr=b"oci2rootfs boom")
        proc_rm = make_proc(
            returncode=1,
            stderr=b"permission denied connecting to docker; ENV PASSWORD=redacted\n",
        )
        mock_exec.side_effect = [proc_ok, proc_fail, proc_rm]

        from containerspec._process import bind_output_redaction

        rules = {
            "ENV PASSWORD=redacted": "ENV PASSWORD=<redacted>",
            "redacted": "<redacted>",
        }
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                bind_output_redaction(rules),
                patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
                pytest.raises(BuildError, match=r"oci2rootfs\.convert failed") as exc_info,
            ):
                await convert_oci_to_rootfs(
                    oci_tar_path="/tmp/oci.tar", dest="/tmp/rootfs.ext4", size_mb=512
                )

            err = exc_info.value
            assert err.cmd == list(mock_exec.call_args_list[1].args)
            assert err.returncode == 1
            assert err.stderr == "oci2rootfs boom"
            (failed_log,) = log_records(caplog, "containerspec.oci2rootfs.convert.failed")
            assert getattr(failed_log, "rc", None) == 1
            assert getattr(failed_log, "stderr", None) == "oci2rootfs boom"
            (rm_failed_log,) = log_records(caplog, "containerspec.oci2rootfs.rm.failed")
            assert getattr(rm_failed_log, "rc", None) == 1
            assert work_dir.exists()
            (warning,) = log_records(caplog, "containerspec.oci2rootfs.cleanup_failed")
            assert getattr(warning, "work_dir", None) == str(work_dir)
            assert getattr(warning, "container", "").startswith("containerspec-oci2rootfs-")
            rm_error = getattr(warning, "error", "")
            assert "permission denied" in rm_error
            assert "ENV PASSWORD=<redacted>" in rm_error
            assert "<<redacted>>" not in rm_error
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rm_timeout_warns_and_retains_work_dir(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
        running_proc: tuple[MagicMock, asyncio.Event],
        fake_clock: FakeClock,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-retain-timeout"
        work_dir.mkdir()
        proc_ok = make_proc(returncode=0)
        proc_fail = make_proc(returncode=1, stderr=b"oci2rootfs boom")
        hung_rm, rm_started = running_proc
        mock_exec.side_effect = [proc_ok, proc_fail, hung_rm]

        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
            ):
                task = asyncio.create_task(
                    convert_oci_to_rootfs(
                        oci_tar_path="/tmp/oci.tar", dest="/tmp/rootfs.ext4", size_mb=512
                    )
                )
                await asyncio.wait_for(rm_started.wait(), timeout=5)
                fake_clock.advance(_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS)
                with pytest.raises(BuildError, match=r"oci2rootfs\.convert failed") as exc_info:
                    await asyncio.wait_for(task, timeout=5)

            err = exc_info.value
            assert err.cmd == list(mock_exec.call_args_list[1].args)
            assert err.returncode == 1
            assert err.stderr == "oci2rootfs boom"
            (failed_log,) = log_records(caplog, "containerspec.oci2rootfs.convert.failed")
            assert getattr(failed_log, "rc", None) == 1
            assert getattr(failed_log, "stderr", None) == "oci2rootfs boom"
            assert work_dir.exists()
            hung_rm.terminate.assert_called_once_with()
            (warning,) = log_records(caplog, "containerspec.oci2rootfs.cleanup_failed")
            assert getattr(warning, "work_dir", None) == str(work_dir)
            assert "timed out" in getattr(warning, "error", "")
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    @patch("shutil.move")
    @patch("containerspec.rootfs.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_converter_image_passed_through(
        self,
        mock_exec: MagicMock,
        mock_move: MagicMock,
    ) -> None:
        mock_exec.side_effect = lambda *_a, **_kw: make_proc(returncode=0)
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

        async def fake_exec(*cmd: str, **kwargs: object) -> MagicMock:
            proc = make_proc(returncode=0)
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
            assert not work_dir.exists()
            assert dest.read_bytes() == b"ext4-bytes"
            assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        finally:
            locked = work_dir / "oci" / "blobs"
            if locked.exists():
                os.chmod(locked, 0o700)
            shutil.rmtree(work_dir, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_logs_warning_when_work_dir_cleanup_fails(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        work_dir = tmp_path / "oci2rootfs-stuck"
        work_dir.mkdir()

        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
                patch(
                    "containerspec.rootfs.asyncio.create_subprocess_exec",
                    side_effect=lambda *_a, **_kw: make_proc(returncode=0),
                ),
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

        (failure,) = log_records(caplog, "containerspec.oci2rootfs.cleanup_failed")
        assert getattr(failure, "path", None) == str(work_dir)
        assert "denied" in getattr(failure, "error", "")

    @pytest.mark.asyncio
    async def test_cancellation_during_work_dir_cleanup_after_success_raises_cancelled(
        self, tmp_path: Path
    ) -> None:
        import threading

        from containerspec._staging import remove_tree

        work_dir = tmp_path / "oci2rootfs-cancel-cleanup"
        work_dir.mkdir()
        dest = tmp_path / "rootfs.ext4"

        async def fake_exec(*cmd: str, **kwargs: object) -> MagicMock:
            proc = make_proc(returncode=0)
            if cmd[0] == "docker":
                (work_dir / "output" / "rootfs.ext4").write_bytes(b"ext4-bytes")
            return proc

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5), "test did not release work_dir cleanup"
            remove_tree(path, event_prefix=event_prefix)

        with (
            patch("containerspec.rootfs.tempfile.mkdtemp", return_value=str(work_dir)),
            patch("containerspec.rootfs.asyncio.create_subprocess_exec", side_effect=fake_exec),
            patch("containerspec._staging.remove_tree", autospec=True, side_effect=gated_remove),
        ):
            task = asyncio.create_task(
                convert_oci_to_rootfs(
                    oci_tar_path=str(tmp_path / "oci.tar"),
                    dest=str(dest),
                    size_mb=64,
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

        assert dest.read_bytes() == b"ext4-bytes"
        assert not work_dir.exists()
