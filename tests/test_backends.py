from __future__ import annotations

import asyncio
import logging
import os
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from containerspec import (
    BuildahBackend,
    BuildBackend,
    BuildError,
    BuildKitBackend,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfsTarget,
    MissingToolError,
)
from containerspec.backends import _run_command


def _ok_proc() -> AsyncMock:
    """A subprocess mock whose communicate() succeeds with empty output."""
    proc = AsyncMock()
    proc.returncode = 0
    proc.communicate.return_value = (b"", b"")
    return proc


class TestBuildKitBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildKitBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_solve_and_export_calls_buildx(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}"},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        assert cmd[0] == "docker"
        assert "buildx" in cmd
        assert "build" in cmd
        assert "--output" in cmd
        # Dockerfile is passed via -f <tempfile>, never via stdin.
        assert "-f" in cmd
        assert "stdin" not in mock_exec.call_args.kwargs

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rendered_dockerfile_wins_over_cwd_dockerfile(
        self, mock_exec: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stray Dockerfile in the build context must not hijack the build."""
        (tmp_path / "Dockerfile").write_text("FROM decoy:latest\n")
        monkeypatch.chdir(tmp_path)
        built_content: list[str] = []

        def capture(*cmd: str, **kwargs: object) -> AsyncMock:
            dockerfile_arg = cmd[cmd.index("-f") + 1]
            built_content.append(Path(dockerfile_arg).read_text())
            return _ok_proc()

        mock_exec.side_effect = capture
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM rendered:latest\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        assert built_content == ["FROM rendered:latest\n"]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_docker_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=docker"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="oci",
            output_path="/tmp/tar.tar",
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=oci,dest=/tmp/tar.tar"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_local_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="local",
            output_path="/tmp/rootfs",
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=local,dest=/tmp/rootfs"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_on_nonzero_exit(self, mock_exec: MagicMock) -> None:
        proc = AsyncMock()
        proc.returncode = 1
        proc.communicate.return_value = (b"", b"buildx exploded")
        mock_exec.return_value = proc
        backend = BuildKitBackend()
        with pytest.raises(BuildError, match="buildx failed"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=True,
            )

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_dockerfile_via_temp_file_not_stdin(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        f_idx = cmd.index("-f")
        temp_path = cmd[f_idx + 1]
        # The -f argument is a path to a now-cleaned-up temp Dockerfile.
        assert isinstance(temp_path, str)
        assert "containerspec-" in temp_path
        # No stdin piping — the dockerfile travels via -f.
        assert "stdin" not in mock_exec.call_args.kwargs

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_pull_flag_added(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--pull" in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_no_pull_flag_when_false(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--pull" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_labels_passed_as_label_flags(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}", "foo": "bar"},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--label" in cmd
        label_idx = cmd.index("--label")
        assert cmd[label_idx + 1] == "containerspec.image_spec={}"
        assert cmd[label_idx + 3] == "foo=bar"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_builder_flag_when_set(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        backend = BuildKitBackend(builder="mybuilder")
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        builder_idx = cmd.index("--builder")
        assert cmd[builder_idx + 1] == "mybuilder"


_TEMP_BUILDAH_TAG_RE = re.compile(r"^localhost/containerspec-build:[0-9a-f]{12}$")


class TestBuildahBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildahBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_calls_buildah_bud_then_push_and_reclaims_temp_image_for_oci(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.return_value = _ok_proc()
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={"foo": "bar"},
                pull=True,
            )
        assert mock_exec.await_count == 3
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert bud_cmd[0] == "buildah"
        assert "bud" in bud_cmd
        assert "-f" in bud_cmd
        t_idx = bud_cmd.index("-t")
        temp_tag = bud_cmd[t_idx + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        assert "--pull" in bud_cmd
        assert "--label" in bud_cmd
        label_idx = bud_cmd.index("--label")
        assert bud_cmd[label_idx + 1] == "foo=bar"
        assert bud_cmd[-1] == "."

        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd[0] == "buildah"
        assert "push" in push_cmd
        assert "oci-archive:/tmp/tar.tar" in push_cmd
        assert temp_tag in push_cmd

        rmi_cmd = list(mock_exec.call_args_list[2].args)
        assert rmi_cmd == ["buildah", "rmi", "-f", temp_tag]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_push_uses_valid_buildah_argv(self, mock_exec: MagicMock) -> None:
        """buildah push must use `-f oci` (a manifest type) and an oci-archive: dest.

        `-f oci-archive` is invalid (oci-archive is a transport, not a format),
        and the destination needs the `oci-archive:` transport prefix or buildah
        pushes to a registry instead of writing a tarball.
        """
        mock_exec.return_value = _ok_proc()
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )
        bud_cmd = list(mock_exec.call_args_list[0].args)
        temp_tag = bud_cmd[bud_cmd.index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd == [
            "buildah",
            "push",
            "-f",
            "oci",
            temp_tag,
            "oci-archive:/tmp/tar.tar",
        ]
        rmi_cmd = list(mock_exec.call_args_list[2].args)
        assert rmi_cmd == ["buildah", "rmi", "-f", temp_tag]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_output_path_with_colon_raises(self, mock_exec: MagicMock) -> None:
        """A ':' in the OCI output path would be mis-split by the oci-archive transport.

        buildah's oci-archive:path[:reference] parses at the first colon, so a
        colon in the path silently truncates it — reject before invoking buildah,
        ahead of the build itself so the failure is instant.
        """
        mock_exec.return_value = _ok_proc()
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            pytest.raises(BuildError, match="colon"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/build:v2/out.tar",
                labels={},
                pull=False,
            )
        # Pure input validation — must fail before any buildah command runs.
        mock_exec.assert_not_called()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_builds_passed_dockerfile_not_context_dockerfile(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        """Buildah must build the passed dockerfile arg, never sniff the context dir.

        A Dockerfile sitting in context_path must not hijack the build. build()
        forwards the rewritten Dockerfile as the arg; the backend must hand
        buildah exactly that.
        """
        (tmp_path / "Dockerfile").write_text("FROM decoy:latest\n")
        built_content: list[str] = []

        def capture(*cmd: str, **kwargs: object) -> AsyncMock:
            if "bud" in cmd:
                built_content.append(Path(cmd[cmd.index("-f") + 1]).read_text())
            return _ok_proc()

        mock_exec.side_effect = capture
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM rendered:latest\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                context_path=str(tmp_path),
            )
        assert built_content == ["FROM rendered:latest\n"]
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert bud_cmd[-1] == str(tmp_path)

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_for_docker_output(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = _ok_proc()
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            with pytest.raises(BuildError, match="output_type='docker'"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="docker",
                    output_path=None,
                    labels={},
                    pull=True,
                )
        # The docker output_type is rejected before any subprocess runs.
        mock_exec.assert_not_called()

    @pytest.mark.asyncio
    async def test_raises_missing_tool_when_buildah_absent(self) -> None:
        with patch("containerspec.rootfs.shutil.which", return_value=None):
            backend = BuildahBackend()
            with pytest.raises(MissingToolError, match="buildah not found"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=True,
                )

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_on_nonzero_exit(self, mock_exec: MagicMock) -> None:
        proc = AsyncMock()
        proc.returncode = 1
        proc.communicate.return_value = (b"", b"buildah blew up")
        mock_exec.return_value = proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            with pytest.raises(BuildError, match=r"buildah\.bud failed"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                )

    @pytest.mark.asyncio
    async def test_local_output_type_calls_export_filesystem(self) -> None:
        with (
            patch(
                "containerspec.backends._run_command",
                new_callable=AsyncMock,
                return_value=(0, b"", b""),
            ) as mock_run,
            patch.object(
                BuildahBackend, "_export_filesystem", new_callable=AsyncMock
            ) as mock_export,
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
        ):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="local",
                output_path="/tmp/rootfs",
                labels={},
                pull=False,
            )
        assert mock_run.await_count == 2
        bud_cmd = mock_run.call_args_list[0].args[0]
        temp_tag = bud_cmd[bud_cmd.index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        mock_export.assert_awaited_once_with(tag=temp_tag, dest="/tmp/rootfs")
        assert mock_run.call_args_list[1].args[0] == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_export_filesystem_mount_copy_umount_rm_sequence(self) -> None:
        backend = BuildahBackend()
        with patch("containerspec.backends._run_command", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                (0, b"containerspec-export-ignored\n", b""),
                (0, b"/mnt/point\n", b""),
                (0, b"", b""),
                (0, b"", b""),
                (0, b"", b""),
            ]
            await backend._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert mock_run.await_count == 5
        cmds = [call.args[0] for call in mock_run.call_args_list]
        assert cmds[0][:3] == ["buildah", "from", "--name"]
        container_name = cmds[0][3]
        assert container_name.startswith("containerspec-export-")
        assert cmds[0] == ["buildah", "from", "--name", container_name, "x:sha-abc"]
        assert cmds[1] == ["buildah", "mount", container_name]
        assert cmds[2] == ["cp", "-a", "/mnt/point/.", "/tmp/rootfs/"]
        assert cmds[3] == ["buildah", "umount", container_name]
        assert cmds[4] == ["buildah", "rm", container_name]
        labels = [call.kwargs["label"] for call in mock_run.call_args_list]
        assert labels == [
            "buildah.from",
            "buildah.mount",
            "buildah.copy",
            "buildah.umount",
            "buildah.rm",
        ]


async def _wait_for_marker(marker: Path, *, timeout: float = 5.0) -> None:
    """Wait until a subprocess test double creates ``marker``."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not marker.exists():
        if loop.time() >= deadline:
            raise TimeoutError(f"marker {marker} was not created within {timeout}s")
        await asyncio.sleep(0.01)


class TestBuildahExportTeardown:
    """``BuildahBackend._export_filesystem`` teardown, with buildah doubled by a script."""

    @staticmethod
    def _install_fake_tools(
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        cp_behavior: str,
        umount_behavior: str = "ok",
        rm_behavior: str = "fail",
    ) -> tuple[Path, Path, Path]:
        mountpoint = tmp_path / "mp"
        mountpoint.mkdir()
        (mountpoint / "payload").write_bytes(b"rootfs bytes")
        invocations = tmp_path / "invocations"
        cp_started = tmp_path / "cp_started"
        umount_started = tmp_path / "umount_started"
        bindir = tmp_path / "bin"
        bindir.mkdir()

        if umount_behavior == "fail":
            umount_case = "  umount) exit 1 ;;\n"
        elif umount_behavior == "hang":
            umount_case = f"  umount) touch {umount_started}; exec sleep 60 ;;\n"
        else:
            umount_case = "  umount) exit 0 ;;\n"

        rm_case = "  rm) exit 125 ;;\n" if rm_behavior == "fail" else "  rm) exit 0 ;;\n"

        buildah = bindir / "buildah"
        buildah.write_text(
            "#!/bin/sh\n"
            f'echo "$@" >> {invocations}\n'
            'case "$1" in\n'
            '  from) echo "$3" ;;\n'
            f"  mount) echo {mountpoint} ;;\n"
            f"{umount_case}"
            f"{rm_case}"
            "esac\n"
            "exit 0\n"
        )
        buildah.chmod(0o755)

        if cp_behavior == "hang":
            cp_body = f"touch {cp_started}\nexec sleep 60\n"
        elif cp_behavior == "fail":
            cp_body = "exit 1\n"
        else:
            cp_body = "exit 0\n"

        cp = bindir / "cp"
        cp.write_text("#!/bin/sh\n" + f'echo "$@" >> {invocations}\n' + cp_body)
        cp.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")
        return invocations, cp_started, umount_started

    @pytest.mark.asyncio
    async def test_failed_export_reports_export_failure_after_unmounting_and_removing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        invocations, _, _ = self._install_fake_tools(
            tmp_path, monkeypatch, cp_behavior="fail", rm_behavior="fail"
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(BuildError) as raised,
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        commands = invocations.read_text().splitlines()
        umount_indices = [i for i, c in enumerate(commands) if c.startswith("umount ")]
        rm_indices = [i for i, c in enumerate(commands) if c.startswith("rm ")]
        rmi_indices = [i for i, c in enumerate(commands) if c.startswith("rmi -f ")]
        assert umount_indices == [len(commands) - 3]
        assert rm_indices == [len(commands) - 2]
        assert rmi_indices == [len(commands) - 1]
        assert "buildah.copy" in str(raised.value)
        cleanup_warnings = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert len(cleanup_warnings) == 1
        assert getattr(cleanup_warnings[0], "label", None) == "buildah.rm"

    @pytest.mark.asyncio
    async def test_cancelling_export_unmounts_removes_and_raises_cancelled_error(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        invocations, cp_started, _ = self._install_fake_tools(
            tmp_path, monkeypatch, cp_behavior="hang", rm_behavior="fail"
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    output_type="local",
                    output_path=str(dest),
                    labels={},
                    pull=False,
                )
            )
            await _wait_for_marker(cp_started, timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        commands = invocations.read_text().splitlines()
        from_line = next(c for c in commands if c.startswith("from --name "))
        container_name = from_line.split()[2]
        assert container_name.startswith("containerspec-export-")
        assert any(c == f"umount {container_name}" for c in commands)
        assert any(c == f"rm {container_name}" for c in commands)
        assert any(c.startswith("rmi -f localhost/containerspec-build:") for c in commands)
        assert [r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"]

    @pytest.mark.asyncio
    async def test_happy_path_umount_failure_still_runs_rm_and_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        invocations, _, _ = self._install_fake_tools(
            tmp_path, monkeypatch, cp_behavior="ok", umount_behavior="fail", rm_behavior="ok"
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(BuildError, match=r"buildah\.umount"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        commands = invocations.read_text().splitlines()
        from_line = next(c for c in commands if c.startswith("from --name "))
        container_name = from_line.split()[2]
        assert any(c == f"rm {container_name}" for c in commands)
        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.umount"

    @pytest.mark.asyncio
    async def test_happy_path_rm_failure_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        self._install_fake_tools(
            tmp_path, monkeypatch, cp_behavior="ok", umount_behavior="ok", rm_behavior="fail"
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(BuildError, match=r"buildah\.rm"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rm"

    @pytest.mark.asyncio
    async def test_cleanup_timeout_terminates_hung_umount_still_runs_rm_and_raises(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        invocations, _, umount_started = self._install_fake_tools(
            tmp_path, monkeypatch, cp_behavior="ok", umount_behavior="hang", rm_behavior="ok"
        )
        monkeypatch.setattr("containerspec.backends._BUILDAH_CLEANUP_TIMEOUT_SECONDS", 0.3)
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(BuildError, match=r"buildah\.umount timed out after 0\.3s"),
        ):
            await asyncio.wait_for(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    output_type="local",
                    output_path=str(dest),
                    labels={},
                    pull=False,
                ),
                timeout=5,
            )

        assert umount_started.exists()
        commands = invocations.read_text().splitlines()
        from_line = next(c for c in commands if c.startswith("from --name "))
        container_name = from_line.split()[2]
        assert any(c == f"rm {container_name}" for c in commands)
        (warning,) = [
            r
            for r in caplog.records
            if r.message == "containerspec.buildah.cleanup_failed"
            and getattr(r, "label", None) == "buildah.umount"
        ]
        assert "timed out" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_completes_umount_and_rm_then_raises(self) -> None:
        umount_started = asyncio.Event()
        release_umount = asyncio.Event()
        labels_seen: list[str] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            labels_seen.append(label)
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                return (0, b"/mnt/point\n", b"")
            if label == "buildah.umount":
                umount_started.set()
                await asyncio.wait_for(release_umount.wait(), timeout=5)
                return (0, b"", b"")
            return (0, b"", b"")

        with patch("containerspec.backends._run_command", side_effect=fake_run_command):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(umount_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()

            release_umount.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert labels_seen == [
            "buildah.from",
            "buildah.mount",
            "buildah.copy",
            "buildah.umount",
            "buildah.rm",
        ]

    @pytest.mark.asyncio
    async def test_cancellation_during_mount_still_attempts_umount_and_rm(self) -> None:
        mount_started = asyncio.Event()
        labels_seen: list[str] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            labels_seen.append(label)
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                mount_started.set()
                await asyncio.Event().wait()
            return (0, b"", b"")

        with patch("containerspec.backends._run_command", side_effect=fake_run_command):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(mount_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert labels_seen == [
            "buildah.from",
            "buildah.mount",
            "buildah.umount",
            "buildah.rm",
        ]

    @pytest.mark.asyncio
    async def test_cancellation_during_from_skips_umount_and_removes_named_container(self) -> None:
        from_started = asyncio.Event()
        cmds_seen: list[tuple[str, list[str]]] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            cmds_seen.append((label, list(cmd)))
            if label == "buildah.from":
                from_started.set()
                await asyncio.Event().wait()
            return (0, b"", b"")

        with patch("containerspec.backends._run_command", side_effect=fake_run_command):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(from_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [label for label, _ in cmds_seen] == ["buildah.from", "buildah.rm"]
        from_cmd = cmds_seen[0][1]
        rm_cmd = cmds_seen[1][1]
        assert from_cmd[:3] == ["buildah", "from", "--name"]
        container_name = from_cmd[3]
        assert container_name.startswith("containerspec-export-")
        assert rm_cmd == ["buildah", "rm", container_name]

    @pytest.mark.asyncio
    async def test_failed_from_with_missing_container_rm_propagates_without_cleanup_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.from":
                raise BuildError(
                    "buildah.from failed", cmd=cmd, stderr="image not found", returncode=125
                )
            if label == "buildah.rm":
                raise BuildError(
                    "buildah.rm failed",
                    cmd=cmd,
                    stderr="error removing container: container not known",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.from failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert not [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]

    @pytest.mark.asyncio
    async def test_failed_from_with_unexpected_rm_error_logs_warning_and_preserves_primary_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.from":
                raise BuildError("buildah.from failed", cmd=cmd, stderr="disk full", returncode=125)
            if label == "buildah.rm":
                raise BuildError(
                    "buildah.rm failed",
                    cmd=cmd,
                    stderr="permission denied removing storage",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.from failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rm"
        assert "permission denied" in getattr(warning, "error", "")

    @pytest.mark.parametrize(
        ("bad_stage", "bad_stdout", "expected_labels"),
        [
            pytest.param("buildah.from", b"", ["buildah.from", "buildah.rm"], id="from-empty"),
            pytest.param(
                "buildah.from",
                b"line1\nline2\n",
                ["buildah.from", "buildah.rm"],
                id="from-multiline",
            ),
            pytest.param(
                "buildah.mount",
                b"   \n",
                ["buildah.from", "buildah.mount", "buildah.umount", "buildah.rm"],
                id="mount-empty",
            ),
            pytest.param(
                "buildah.mount",
                b"/mnt/a\n/mnt/b\n",
                ["buildah.from", "buildah.mount", "buildah.umount", "buildah.rm"],
                id="mount-multiline",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_invalid_single_line_stdout_rejects_and_runs_teardown(
        self, bad_stage: str, bad_stdout: bytes, expected_labels: list[str]
    ) -> None:
        labels_seen: list[str] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            labels_seen.append(label)
            if label == bad_stage:
                return (0, bad_stdout, b"")
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                return (0, b"/mnt/point\n", b"")
            return (0, b"", b"")

        with (
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match="returned unexpected output"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert labels_seen == expected_labels


class TestBuildahImageReclamation:
    """Temporary buildah image reclamation across success, failure, timeout, and concurrency."""

    @pytest.mark.parametrize(
        "missing_stderr",
        [
            "Error: image not known",
            "Error removing image: image is not known",
            "Error: no such image",
        ],
        ids=["image-not-known", "image-is-not-known", "no-such-image"],
    )
    @pytest.mark.asyncio
    async def test_failed_bud_with_missing_image_rmi_is_quiet_and_preserves_bud_error(
        self, missing_stderr: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        cmds_seen: list[tuple[str, list[str]]] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            cmds_seen.append((label, list(cmd)))
            if label == "buildah.bud":
                raise BuildError(
                    "buildah.bud failed with exit code 1",
                    cmd=cmd,
                    stderr="RUN false failed",
                    returncode=1,
                )
            if label == "buildah.rmi":
                raise BuildError(
                    "buildah.rmi failed with exit code 125",
                    cmd=cmd,
                    stderr=missing_stderr,
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.bud failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        assert [label for label, _ in cmds_seen] == ["buildah.bud", "buildah.rmi"]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert cmds_seen[1][1] == ["buildah", "rmi", "-f", temp_tag]
        assert not [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]

    @pytest.mark.asyncio
    async def test_failed_bud_with_unexpected_rmi_error_warns_and_preserves_bud_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.bud":
                raise BuildError(
                    "buildah.bud failed with exit code 1",
                    cmd=cmd,
                    stderr="RUN false failed",
                    returncode=1,
                )
            if label == "buildah.rmi":
                raise BuildError(
                    "buildah.rmi failed with exit code 125",
                    cmd=cmd,
                    stderr="permission denied removing image store",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.bud failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rmi"
        assert "permission denied" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_push_failure_reclaims_temporary_image(self) -> None:
        cmds_seen: list[tuple[str, list[str]]] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            cmds_seen.append((label, list(cmd)))
            if label == "buildah.push.oci":
                raise BuildError(
                    "buildah.push.oci failed with exit code 1",
                    cmd=cmd,
                    stderr="disk full",
                    returncode=1,
                )
            return (0, b"", b"")

        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.push\.oci failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        assert [label for label, _ in cmds_seen] == [
            "buildah.bud",
            "buildah.push.oci",
            "buildah.rmi",
        ]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert cmds_seen[2][1] == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_cancellation_during_bud_reclaims_temporary_image_and_raises_cancelled(
        self,
    ) -> None:
        bud_started = asyncio.Event()
        cmds_seen: list[tuple[str, list[str]]] = []

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            cmds_seen.append((label, list(cmd)))
            if label == "buildah.bud":
                bud_started.set()
                await asyncio.Event().wait()
            return (0, b"", b"")

        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
        ):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                )
            )
            await asyncio.wait_for(bud_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [label for label, _ in cmds_seen] == ["buildah.bud", "buildah.rmi"]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        assert cmds_seen[1][1] == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_happy_path_rmi_failure_raises_build_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.rmi":
                raise BuildError(
                    "buildah.rmi failed with exit code 125",
                    cmd=cmd,
                    stderr="image is in use by a container",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.rmi failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rmi"

    @pytest.mark.asyncio
    async def test_happy_path_rmi_timeout_raises_build_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr("containerspec.backends._BUILDAH_CLEANUP_TIMEOUT_SECONDS", 0.05)

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.rmi":
                await asyncio.Event().wait()
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.rmi timed out after 0\.05s"),
        ):
            await asyncio.wait_for(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                ),
                timeout=5,
            )

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rmi"
        assert "timed out" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_concurrent_builds_use_distinct_temporary_tags(self) -> None:
        bud_tags: list[str] = []
        rmi_tags: list[str] = []
        both_building = asyncio.Event()

        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.bud":
                bud_tags.append(cmd[cmd.index("-t") + 1])
                if len(bud_tags) == 2:
                    both_building.set()
                await asyncio.wait_for(both_building.wait(), timeout=5)
            elif label == "buildah.rmi":
                rmi_tags.append(cmd[3])
            return (0, b"", b"")

        backend = BuildahBackend()
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
        ):
            await asyncio.gather(
                backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="same:sha-1234",
                    output_type="oci",
                    output_path="/tmp/a.tar",
                    labels={},
                    pull=False,
                ),
                backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="same:sha-1234",
                    output_type="oci",
                    output_path="/tmp/b.tar",
                    labels={},
                    pull=False,
                ),
            )

        assert len(bud_tags) == 2
        assert len(set(bud_tags)) == 2
        assert all(_TEMP_BUILDAH_TAG_RE.fullmatch(t) for t in bud_tags)
        assert sorted(rmi_tags) == sorted(bud_tags)


class TestCommandCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_a_running_command_terminates_and_reaps_the_child(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        """Cancellation must not orphan docker buildx / buildah."""
        proc, started = running_proc
        with patch("containerspec.backends.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(_run_command(["buildah", "bud"], label="buildah.bud"))
            await asyncio.wait_for(started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        proc.terminate.assert_called_once_with()
        proc.wait.assert_awaited()
        proc.kill.assert_not_called()

    @pytest.mark.asyncio
    async def test_repeated_cancellation_still_waits_for_the_child_to_exit(self) -> None:
        """A repeated abort must not abandon teardown while the child is being reaped."""
        proc = MagicMock()
        communicate_started = asyncio.Event()
        wait_started = asyncio.Event()
        finish_wait = asyncio.Event()
        wait_finished = asyncio.Event()

        async def communicate() -> tuple[bytes, bytes]:
            communicate_started.set()
            await asyncio.Event().wait()

        async def wait() -> int:
            wait_started.set()
            await asyncio.wait_for(finish_wait.wait(), timeout=5)
            wait_finished.set()
            return -15

        proc.communicate = AsyncMock(side_effect=communicate)
        proc.wait = AsyncMock(side_effect=wait)
        with patch("containerspec.backends.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(_run_command(["buildah", "bud"], label="buildah.bud"))
            await asyncio.wait_for(communicate_started.wait(), timeout=5)
            task.cancel()
            await asyncio.wait_for(wait_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            finish_wait.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        proc.terminate.assert_called_once_with()
        assert wait_finished.is_set()


class TestDockerBackend:
    def test_supports_buildkit_is_false(self) -> None:
        backend = DockerBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is False

    @pytest.mark.asyncio
    async def test_build_calls_images_build(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        backend = DockerBackend(client=client)
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}"},
            pull=True,
        )
        client.images.build.assert_called_once()
        kwargs = client.images.build.call_args.kwargs
        assert kwargs["tag"] == "x:sha-abc"
        assert kwargs["pull"] is True
        assert kwargs["rm"] is True
        assert kwargs["labels"] == {"containerspec.image_spec": "{}"}

    @pytest.mark.asyncio
    async def test_staged_context_uses_context_dockerfile(self, tmp_path: Path) -> None:
        """With a staged context, the daemon must build the context's own Dockerfile.

        docker-py resolves ``dockerfile=`` inside the context tarball, so an
        absolute host path there is never found.
        """
        (tmp_path / "Dockerfile").write_text("FROM base\nCOPY ctx_ab12cd34_app.py /app.py\n")
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        backend = DockerBackend(client=client)
        await backend.solve_and_export(
            dockerfile="FROM base\nCOPY ./app.py /app.py\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(tmp_path),
        )
        kwargs = client.images.build.call_args.kwargs
        assert kwargs["path"] == str(tmp_path)
        assert kwargs["dockerfile"] == "Dockerfile"

    @pytest.mark.asyncio
    async def test_raises_builderror_for_non_docker_output(self) -> None:
        client = MagicMock()
        backend = DockerBackend(client=client)
        with pytest.raises(BuildError, match="output_type='oci'"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=True,
            )
        client.images.build.assert_not_called()

    @pytest.mark.asyncio
    async def test_creates_client_lazily_off_the_event_loop(self) -> None:
        loop_thread = threading.get_ident()
        factory_threads: list[int] = []
        fake_client = MagicMock()
        fake_client.images.build.return_value = (MagicMock(), [])
        fake_docker = MagicMock()

        def from_env() -> MagicMock:
            factory_threads.append(threading.get_ident())
            return fake_client

        fake_docker.from_env.side_effect = from_env
        backend = DockerBackend(client=None)
        with patch.dict(sys.modules, {"docker": fake_docker}):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=True,
            )
        assert factory_threads
        assert factory_threads[0] != loop_thread
        assert backend.client is fake_client
        fake_client.images.build.assert_called_once()

    @pytest.mark.asyncio
    async def test_translates_docker_build_error_with_generator_build_log(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        def log_gen() -> Iterator[dict[str, object]]:
            yield {"stream": "Step 1/2 : FROM alpine:3.20\n"}
            yield {"stream": "retrying...\n"}
            yield {"stream": "retrying...\n"}
            yield {
                "error": "The command '/bin/sh -c false' returned a non-zero code: 2",
                "errorDetail": {
                    "code": 2,
                    "message": "The command '/bin/sh -c false' returned a non-zero code: 2",
                },
            }

        docker_exc = DockerBuildError(
            "The command '/bin/sh -c false' returned a non-zero code: 2",
            log_gen(),
        )
        client = MagicMock()
        client.images.build.side_effect = docker_exc
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine:3.20\nRUN false\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.__cause__ is docker_exc
        assert err.cmd is None
        assert err.returncode == 2
        assert err.reason == (
            "docker build failed: The command '/bin/sh -c false' returned a non-zero code: 2"
        )
        assert err.stderr is not None
        assert err.stderr.splitlines() == [
            "Step 1/2 : FROM alpine:3.20",
            "retrying...",
            "retrying...",
            "The command '/bin/sh -c false' returned a non-zero code: 2",
        ]

    @pytest.mark.asyncio
    async def test_docker_build_error_preserves_distinct_error_detail_and_ignores_bool_code(
        self,
    ) -> None:
        from docker.errors import BuildError as DockerBuildError

        def log_gen() -> Iterator[dict[str, object]]:
            yield {"stream": "Step 1/1 : RUN oops\n"}
            yield {
                "error": "outer error",
                "errorDetail": {"code": True, "message": "distinct detail message"},
            }

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("outer error", log_gen())
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine:3.20\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.returncode is None
        assert err.stderr == "Step 1/1 : RUN oops\nouter error\ndistinct detail message"

    @pytest.mark.asyncio
    async def test_docker_build_error_empty_log_falls_back_to_reason(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("manifest unknown", (x for x in ()))
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM missing:latest\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.returncode is None
        assert err.stderr == "manifest unknown"
        assert err.reason == "docker build failed: manifest unknown"

    @pytest.mark.asyncio
    async def test_docker_build_error_broken_log_iterator_does_not_mask_failure(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        def broken_after_one() -> Iterator[dict[str, object]]:
            yield {"stream": "Step 1/2 : FROM alpine\n"}
            raise OSError("socket reset")

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("build failed", broken_after_one())
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.stderr is not None
        assert "Step 1/2 : FROM alpine" in err.stderr
        assert "socket reset" in err.stderr

        def broken_immediately() -> Iterator[dict[str, object]]:
            raise RuntimeError("broken stream")
            yield {}

        client.images.build.side_effect = DockerBuildError("primary reason", broken_immediately())
        with pytest.raises(BuildError) as exc_info2:
            await backend.solve_and_export(
                dockerfile="FROM alpine\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )
        assert exc_info2.value.stderr == "primary reason"

    def test_format_docker_build_log_caps_output_at_max_chars(self) -> None:
        from containerspec.backends import _format_docker_build_log

        def huge_gen() -> Iterator[dict[str, object]]:
            for i in range(1000):
                yield {"stream": f"line-{i:04d}-{'x' * 50}\n"}

        text, rc = _format_docker_build_log(huge_gen(), max_chars=80)
        assert rc is None
        assert text is not None
        assert len(text) <= 80
        assert "truncated" in text


class TestBuildError:
    def test_defaults(self) -> None:
        from containerspec._process import BuildError as ProcessBuildError
        from containerspec.backends import BuildError as BackendsBuildError

        assert BuildError is ProcessBuildError
        assert BuildError is BackendsBuildError
        assert issubclass(BuildError, RuntimeError)

        err = BuildError("build failed")
        assert err.reason == "build failed"
        assert err.cmd is None
        assert err.stderr is None
        assert err.returncode is None
        assert err.dockerfile_path is None
        assert str(err) == "build failed"

    def test_stores_cmd_stderr_returncode_and_dockerfile_path(self) -> None:
        err = BuildError(
            "build failed",
            cmd=["docker", "buildx", "build"],
            stderr="syntax error",
            returncode=125,
            dockerfile_path="/tmp/containerspec-failed.Dockerfile",
        )
        assert err.reason == "build failed"
        assert err.cmd == ["docker", "buildx", "build"]
        assert err.stderr == "syntax error"
        assert err.returncode == 125
        assert err.dockerfile_path == "/tmp/containerspec-failed.Dockerfile"
        assert "docker buildx build" in str(err)
        assert "syntax error" in str(err)


class TestArgvRedaction:
    def test_redact_cmd_handles_separate_and_equals_label_forms(self) -> None:
        from containerspec._process import redact_cmd

        payload = '{"layers":[{"type":"env","vars":{"TOKEN":"top-secret-xyz"}}]}'
        separate = redact_cmd(
            ["docker", "buildx", "build", "--label", f"containerspec.image_spec={payload}", "."]
        )
        equals = redact_cmd(
            ["docker", "buildx", "build", f"--label=containerspec.image_spec={payload}", "."]
        )
        unrelated = redact_cmd(["docker", "buildx", "build", "--label", "env=prod", "."])

        assert "top-secret-xyz" not in " ".join(separate)
        assert "top-secret-xyz" not in " ".join(equals)
        assert separate[4].startswith("containerspec.image_spec=<redacted sha256:")
        assert equals[3].startswith("--label=containerspec.image_spec=<redacted sha256:")
        assert separate[4].split("=", 1)[1] == equals[3].split("containerspec.image_spec=", 1)[1]
        assert f"len={len(payload.encode('utf-8'))}" in separate[4]
        assert unrelated == ["docker", "buildx", "build", "--label", "env=prod", "."]

    def test_redact_cmd_is_idempotent(self) -> None:
        from containerspec._process import redact_cmd

        payload = '{"layers":[{"type":"env","vars":{"TOKEN":"top-secret-xyz"}}]}'
        separate_cmd = [
            "docker",
            "buildx",
            "build",
            "--label",
            f"containerspec.image_spec={payload}",
            ".",
        ]
        equals_cmd = [
            "docker",
            "buildx",
            "build",
            f"--label=containerspec.image_spec={payload}",
            ".",
        ]
        assert redact_cmd(redact_cmd(separate_cmd)) == redact_cmd(separate_cmd)
        assert redact_cmd(redact_cmd(equals_cmd)) == redact_cmd(equals_cmd)

    @pytest.mark.asyncio
    async def test_env_and_arg_secrets_never_appear_in_logs_or_build_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from docker.errors import ImageNotFound

        from containerspec import ImageSpec

        env_secret = "super-secret-env-token-998877"  # noqa: S105
        arg_secret = "super-secret-arg-default-665544"  # noqa: S105
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"API_TOKEN": env_secret})
            .arg("BUILD_TOKEN", arg_secret)
        )
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")

        proc_fail = AsyncMock()
        proc_fail.returncode = 1
        proc_fail.communicate.return_value = (b"", b"build failed cleanly")

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.INFO, logger="containerspec"),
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

            # Outer BuildError carries direct diagnostics matching cause without double-redaction.
            cause = outer.__cause__
            assert isinstance(cause, BuildError)
            assert cause.cmd is not None
            assert outer.cmd == cause.cmd
            assert outer.stderr == cause.stderr == "build failed cleanly"
            assert outer.returncode == cause.returncode == 1
            for text in (str(outer), str(cause), " ".join(outer.cmd), " ".join(cause.cmd)):
                assert env_secret not in text
                assert arg_secret not in text

            # Exactly one ERROR log record is emitted at the build() boundary.
            error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
            assert len(error_records) == 1
            assert error_records[0].message == "containerspec.build.failed"
            assert getattr(error_records[0], "cmd", None) == cause.cmd
            assert getattr(error_records[0], "rc", None) == 1
            assert getattr(error_records[0], "stderr", None) == "build failed cleanly"

            # No log record at INFO/WARNING/ERROR leaks the secret, and every logged
            # cmd matches BuildError.cmd identically (idempotent redaction).
            logged_cmds: list[list[str]] = []
            for rec in caplog.records:
                assert env_secret not in rec.getMessage()
                assert arg_secret not in rec.getMessage()
                cmd_extra = getattr(rec, "cmd", None)
                if cmd_extra is not None:
                    joined = " ".join(cmd_extra)
                    assert env_secret not in joined
                    assert arg_secret not in joined
                    logged_cmds.append(cmd_extra)
                err_extra = getattr(rec, "error", None)
                if err_extra is not None:
                    assert env_secret not in str(err_extra)
                    assert arg_secret not in str(err_extra)

            assert logged_cmds == [cause.cmd, cause.cmd]
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)


class TestShieldedWaitPrimitives:
    @pytest.mark.asyncio
    async def test_track_abandoned_task_retains_until_done_and_logs_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._process import abandoned_tasks, track_abandoned_task

        release = asyncio.Event()

        async def failing_work() -> None:
            await asyncio.wait_for(release.wait(), timeout=5)
            raise RuntimeError("background boom")

        before = set(abandoned_tasks)
        task = asyncio.create_task(failing_work())
        track_abandoned_task(task, event="containerspec.test.abandoned", extra={"label": "demo"})
        assert task in abandoned_tasks - before

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.sleep(0)

        assert task not in abandoned_tasks
        (warning,) = [r for r in caplog.records if r.message == "containerspec.test.abandoned"]
        assert getattr(warning, "label", None) == "demo"
        assert "background boom" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_run_bounded_cleanup_cancels_and_reaps_on_timeout_across_caller_cancel(
        self,
    ) -> None:
        from containerspec._process import run_bounded_cleanup

        cleanup_reaped = asyncio.Event()
        release_reap = asyncio.Event()
        reap_entered = asyncio.Event()
        started = asyncio.Event()

        async def slow_teardown() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                reap_entered.set()
                await asyncio.wait_for(release_reap.wait(), timeout=5)
                cleanup_reaped.set()
                raise

        outer = asyncio.create_task(run_bounded_cleanup(slow_teardown(), timeout=0.05))
        await asyncio.wait_for(started.wait(), timeout=5)
        outer.cancel()
        await asyncio.wait_for(reap_entered.wait(), timeout=5)
        assert not outer.done()
        release_reap.set()

        timed_out, was_cancelled, err = await asyncio.wait_for(outer, timeout=5)
        assert timed_out is True
        assert was_cancelled is True
        assert err is None
        assert cleanup_reaped.is_set()

    @pytest.mark.asyncio
    async def test_run_bounded_cleanup_bounds_post_timeout_reap_and_tracks_abandoned_task(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._process import abandoned_tasks, run_bounded_cleanup

        reap_entered = asyncio.Event()
        release_reap = asyncio.Event()
        reap_finished = asyncio.Event()

        async def stuck_teardown() -> None:
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                reap_entered.set()
                await asyncio.wait_for(release_reap.wait(), timeout=5)
                reap_finished.set()
                raise

        before = set(abandoned_tasks)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                timed_out, was_cancelled, err = await asyncio.wait_for(
                    run_bounded_cleanup(
                        stuck_teardown(),
                        timeout=0.02,
                        reap_timeout=0.05,
                        label="buildah.umount",
                    ),
                    timeout=5,
                )

            assert timed_out is True
            assert was_cancelled is False
            assert err is None
            assert reap_entered.is_set()
            assert not reap_finished.is_set()

            (slow_log,) = [
                r for r in caplog.records if r.message == "containerspec.cleanup.reap_slow"
            ]
            assert getattr(slow_log, "label", None) == "buildah.umount"
            assert getattr(slow_log, "reap_timeout_seconds", None) == 0.05

            tracked = abandoned_tasks - before
            assert len(tracked) == 1
        finally:
            release_reap.set()

        await asyncio.wait_for(reap_finished.wait(), timeout=5)
        await asyncio.gather(*tracked, return_exceptions=True)
        await asyncio.sleep(0)
        assert not (tracked & abandoned_tasks)


def _completed_proc(returncode: int = 0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=["docker", "buildx", "version"],
        returncode=returncode,
    )


def _probe_raising(exc: BaseException) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    def _raise(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise exc

    return _raise


class TestAutoDetect:
    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_docker_target_uses_buildkit_when_buildx_available(
        self, mock_which: MagicMock, mock_run: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=DockerTarget(name="x"))
        assert isinstance(backend, BuildKitBackend)
        mock_run.assert_called_once_with(
            ["docker", "buildx", "version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        assert not [
            r for r in caplog.records if r.message == "containerspec.backend.buildx_unavailable"
        ]

    @pytest.mark.parametrize(
        ("docker_path", "probe", "reason"),
        [
            (None, lambda *args, **kwargs: _completed_proc(0), "docker_not_on_path"),
            ("/usr/bin/docker", lambda *args, **kwargs: _completed_proc(1), "nonzero_exit"),
            (
                "/usr/bin/docker",
                _probe_raising(subprocess.TimeoutExpired(cmd="docker", timeout=5)),
                "timeout",
            ),
            ("/usr/bin/docker", _probe_raising(OSError("exec failed")), "os_error"),
        ],
        ids=["docker-missing", "buildx-nonzero-exit", "buildx-timeout", "exec-oserror"],
    )
    def test_buildx_fallback_warns_with_a_reason(
        self,
        docker_path: str | None,
        probe: Callable[..., subprocess.CompletedProcess[bytes]],
        reason: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec.backends import auto_detect_backend

        with (
            patch("containerspec.backends.shutil.which", return_value=docker_path),
            patch("containerspec.backends.subprocess.run", side_effect=probe),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            backend = auto_detect_backend(target=DockerTarget(name="x"))

        assert isinstance(backend, DockerBackend)
        (record,) = [
            r for r in caplog.records if r.message == "containerspec.backend.buildx_unavailable"
        ]
        assert getattr(record, "reason", None) == reason
        assert getattr(record, "fallback_backend", None) == "DockerBackend"

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_reuses_the_supplied_docker_client_for_the_fallback(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        """A detected fallback must build over the caller's daemon connection."""
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(1)
        from containerspec.backends import auto_detect_backend

        existing = MagicMock()
        backend = auto_detect_backend(target=DockerTarget(name="x"), client=existing)

        assert isinstance(backend, DockerBackend)
        assert backend.client is existing

    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_uses_buildah_when_available(self, mock_which: MagicMock) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/buildah" if cmd == "buildah" else None

        mock_which.side_effect = which
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, BuildahBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_buildkit(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        mock_which.side_effect = which
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, BuildKitBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_dockerbackend_when_buildx_unavailable(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        mock_which.side_effect = which
        mock_run.return_value = _completed_proc(1)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_dockerbackend(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        mock_which.return_value = None
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)
        mock_run.assert_not_called()

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_no_target_defaults_to_docker_flow(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend()
        assert isinstance(backend, BuildKitBackend)
