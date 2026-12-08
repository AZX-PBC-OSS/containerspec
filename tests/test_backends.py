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
from tests.conftest import make_proc


def _ok_proc(*_args: object, **_kwargs: object) -> MagicMock:
    """A subprocess double whose streams succeed with empty output."""
    return make_proc(returncode=0)


class TestBuildKitBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildKitBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @pytest.mark.parametrize("url", ["tcp://127.0.0.1:1234", ""])
    def test_url_raises_not_implemented_error(self, url: str) -> None:
        with pytest.raises(NotImplementedError, match=r"BuildKitBackend\(url=\.\.\.\)"):
            BuildKitBackend(url=url)

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_solve_and_export_calls_buildx(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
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

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.return_value = make_proc(returncode=1, stderr=b"buildx exploded")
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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


class TestWriteDockerfileTemp:
    def test_writes_non_ascii_utf8_content(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _write_dockerfile_temp

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        content = "# café 日本語\nFROM alpine:3.20\nENV GREETING=héllo\n"
        path = _write_dockerfile_temp(content)
        try:
            assert Path(path).read_bytes() == content.encode("utf-8")
        finally:
            Path(path).unlink(missing_ok=True)

    def test_closes_fd_and_unlinks_temp_file_when_fdopen_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _write_dockerfile_temp

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        with (
            patch("containerspec.backends.os.fdopen", side_effect=OSError("fdopen failed")),
            patch("containerspec.backends.os.close", wraps=os.close) as mock_close,
            pytest.raises(OSError, match="fdopen failed"),
        ):
            _write_dockerfile_temp("FROM alpine:3.20\n")

        mock_close.assert_called_once()
        assert list(tmp_path.iterdir()) == []

    def test_unlinks_temp_file_when_write_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _write_dockerfile_temp

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        real_fdopen = os.fdopen

        def failing_fdopen(fd: int, *args: object, **kwargs: object) -> object:
            handle = real_fdopen(fd, *args, **kwargs)  # type: ignore[arg-type]

            class _FailingWriter:
                def __enter__(self) -> _FailingWriter:
                    return self

                def __exit__(self, *exc: object) -> None:
                    handle.close()

                def write(self, _data: str) -> int:
                    raise OSError("disk full")

            return _FailingWriter()

        with (
            patch("containerspec.backends.os.fdopen", side_effect=failing_fdopen),
            pytest.raises(OSError, match="disk full"),
        ):
            _write_dockerfile_temp("FROM alpine:3.20\n")

        assert list(tmp_path.iterdir()) == []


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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = _ok_proc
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

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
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
        mock_exec.side_effect = _ok_proc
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
        mock_exec.side_effect = [
            make_proc(returncode=1, stderr=b"buildah blew up"),
            make_proc(returncode=125, stderr=b"Error: image not known"),
        ]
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
        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.rm"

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

    @pytest.mark.asyncio
    async def test_failed_mount_with_not_mounted_umount_is_quiet_and_preserves_mount_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                raise BuildError(
                    "buildah.mount failed", cmd=cmd, stderr="storage error", returncode=125
                )
            if label == "buildah.umount":
                raise BuildError(
                    "buildah.umount failed",
                    cmd=cmd,
                    stderr="Error unmounting container: container is not mounted",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.mount failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert not [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]

    @pytest.mark.asyncio
    async def test_failed_mount_with_unexpected_umount_error_warns_and_preserves_mount_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                raise BuildError(
                    "buildah.mount failed", cmd=cmd, stderr="storage error", returncode=125
                )
            if label == "buildah.umount":
                raise BuildError(
                    "buildah.umount failed",
                    cmd=cmd,
                    stderr="device or resource busy",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.mount failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.umount"
        assert "device or resource busy" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_completed_mount_with_not_mounted_umount_still_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_run_command(cmd: list[str], *, label: str) -> tuple[int, bytes, bytes]:
            if label == "buildah.from":
                return (0, f"{cmd[3]}\n".encode(), b"")
            if label == "buildah.mount":
                return (0, b"/mnt/point\n", b"")
            if label == "buildah.copy":
                raise BuildError("buildah.copy failed", cmd=cmd, stderr="io error", returncode=1)
            if label == "buildah.umount":
                raise BuildError(
                    "buildah.umount failed",
                    cmd=cmd,
                    stderr="Error unmounting container: not mounted",
                    returncode=125,
                )
            return (0, b"", b"")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.backends._run_command", side_effect=fake_run_command),
            pytest.raises(BuildError, match=r"buildah\.copy failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = [
            r for r in caplog.records if r.message == "containerspec.buildah.cleanup_failed"
        ]
        assert getattr(warning, "label", None) == "buildah.umount"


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

    def test_format_docker_build_log_preserves_tail_and_terminal_returncode(self) -> None:
        from containerspec.backends import _format_docker_build_log

        def huge_gen() -> Iterator[dict[str, object]]:
            for i in range(1000):
                yield {"stream": f"line-{i:04d}-{'x' * 50}\n"}
            yield {
                "error": "FINAL_BUILD_FAILURE",
                "errorDetail": {"code": 42, "message": "FINAL_BUILD_FAILURE"},
            }

        text, rc = _format_docker_build_log(huge_gen(), max_chars=80)
        assert rc == 42
        assert text is not None
        assert len(text) <= 80
        assert text.startswith("... (build log truncated)\n")
        assert "FINAL_BUILD_FAILURE" in text
        assert "line-0000" not in text

    def test_format_docker_build_log_zero_max_chars_still_captures_returncode(self) -> None:
        from containerspec.backends import _format_docker_build_log

        text, rc = _format_docker_build_log(
            [{"stream": "Step 1/1\n"}, {"errorDetail": {"code": 9, "message": "boom"}}],
            max_chars=0,
        )
        assert text is None
        assert rc == 9

    def test_format_docker_build_log_redacts_output_and_iterator_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        secret = "docker-log-secret-7788"  # noqa: S105

        def broken_secret_gen() -> Iterator[dict[str, object]]:
            yield {"stream": f"echoed {secret}\n"}
            raise OSError(f"stream reset after {secret}")

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
        ):
            text, rc = _format_docker_build_log(broken_secret_gen())

        assert rc is None
        assert text is not None
        assert secret not in text
        assert "echoed <redacted>" in text
        assert "stream reset after <redacted>" in text
        (err_log,) = [
            r for r in caplog.records if r.message == "containerspec.docker.build_log_error"
        ]
        assert secret not in str(getattr(err_log, "error", ""))

    def test_format_docker_build_log_redacts_iterator_error_exactly_once(self) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        rules = {
            "ENV PASSWORD=redacted": "ENV PASSWORD=<redacted>",
            "redacted": "<redacted>",
        }

        def broken_gen() -> Iterator[dict[str, object]]:
            yield {"stream": "build step\n"}
            raise OSError("stream failed with ENV PASSWORD=redacted")

        with bind_output_redaction(rules):
            text, rc = _format_docker_build_log(broken_gen())

        assert rc is None
        assert text == (
            "build step\n(build log interrupted: stream failed with ENV PASSWORD=<redacted>)"
        )

    @pytest.mark.parametrize("tail_pad", [5, 25, 50, 71], ids=["pad5", "pad25", "pad50", "pad71"])
    def test_format_docker_build_log_secret_spanning_truncation_boundary_leaks_no_suffix(
        self, tail_pad: int
    ) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        secret = "".join(f"D{i:02d}X" for i in range(25))  # 100-char unique segments
        assert len(secret) == 100

        def log_gen() -> Iterator[dict[str, object]]:
            yield {"stream": ("HEAD_NOISE_" * 15) + secret + ("p" * tail_pad) + "\n"}
            yield {
                "error": "TERMINAL_ERR",
                "errorDetail": {"code": 7, "message": "TERMINAL_ERR"},
            }

        with bind_output_redaction({secret: "<redacted>"}):
            text, rc = _format_docker_build_log(log_gen(), max_chars=120)

        assert rc == 7
        assert text is not None
        assert len(text) <= 120
        assert text.startswith("... (build log truncated)\n")
        assert "TERMINAL_ERR" in text
        assert "<redacted>" in text
        for i in range(0, len(secret) - 9):
            assert secret[i : i + 10] not in text

    def test_format_docker_build_log_secret_longer_than_budget_leaks_no_suffix(self) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        secret = "".join(f"M{i:02d}K" for i in range(50))  # 200-char secret > 80-char budget
        assert len(secret) == 200

        def log_gen() -> Iterator[dict[str, object]]:
            yield {"stream": ("HEAD_" * 20) + secret + "\n"}
            yield {
                "error": "TERMINAL_ERR",
                "errorDetail": {"code": 7, "message": "TERMINAL_ERR"},
            }

        with bind_output_redaction({secret: "<redacted>"}):
            text, rc = _format_docker_build_log(log_gen(), max_chars=80)

        assert rc == 7
        assert text is not None
        assert len(text) <= 80
        assert text.startswith("... (build log truncated)\n")
        assert "<redacted>\nTERMINAL_ERR" in text
        for i in range(0, len(secret) - 9):
            assert secret[i : i + 10] not in text

    def test_format_docker_build_log_secret_split_across_stream_chunks_leaks_no_suffix(
        self,
    ) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        secret = "".join(f"B{i:02d}Y" for i in range(25))  # 100-char secret
        short_prefix = secret[:10]

        def chunked_gen() -> Iterator[dict[str, object]]:
            yield {"stream": "NOISE-" * 30}
            for offset in range(0, len(secret), 11):
                yield {"stream": secret[offset : offset + 11]}
            yield {"stream": " post-secret\n"}
            yield {
                "error": "SPLIT_CHUNK_ERR",
                "errorDetail": {"code": 13, "message": "SPLIT_CHUNK_ERR"},
            }

        with bind_output_redaction({short_prefix: "<short>", secret: "<redacted>"}):
            text, rc = _format_docker_build_log(chunked_gen(), max_chars=120)

        assert rc == 13
        assert text is not None
        assert len(text) <= 120
        assert text.startswith("... (build log truncated)\n")
        assert "<redacted> post-secret\nSPLIT_CHUNK_ERR" in text
        assert "<short>" not in text
        for i in range(0, len(secret) - 9):
            assert secret[i : i + 10] not in text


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
        ],
        ids=["docker-missing", "buildx-nonzero-exit"],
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
        assert getattr(record, "target", None) == "DockerTarget"

    @pytest.mark.parametrize(
        ("exc", "expected_match"),
        [
            (
                subprocess.TimeoutExpired(cmd=["docker", "buildx", "version"], timeout=5),
                "timed out after 5s",
            ),
            (OSError("exec failed"), "probe failed"),
        ],
        ids=["buildx-timeout", "exec-oserror"],
    )
    @pytest.mark.parametrize(
        "target",
        [DockerTarget(name="x"), FirecrackerRootfsTarget(path="/tmp/rootfs.ext4")],
        ids=["docker-target", "rootfs-target"],
    )
    def test_buildx_liveness_or_exec_failure_raises_build_error(
        self,
        exc: Exception,
        expected_match: str,
        target: object,
    ) -> None:
        from containerspec.backends import auto_detect_backend

        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        with (
            patch("containerspec.backends.shutil.which", side_effect=which),
            patch("containerspec.backends.subprocess.run", side_effect=_probe_raising(exc)),
            pytest.raises(BuildError, match=expected_match) as exc_info,
        ):
            auto_detect_backend(target=target)

        err = exc_info.value
        assert err.__cause__ is exc
        assert err.cmd == ["docker", "buildx", "version"]
        assert "backend=DockerBackend()" in str(err)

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
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        mock_which.side_effect = which
        mock_run.return_value = _completed_proc(1)
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)
        (record,) = [
            r for r in caplog.records if r.message == "containerspec.backend.buildx_unavailable"
        ]
        assert getattr(record, "reason", None) == "nonzero_exit"
        assert getattr(record, "fallback_backend", None) == "none"
        assert getattr(record, "target", None) == "FirecrackerRootfsTarget"

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_dockerbackend(
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_which.return_value = None
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)
        mock_run.assert_not_called()
        (record,) = [
            r for r in caplog.records if r.message == "containerspec.backend.buildx_unavailable"
        ]
        assert getattr(record, "reason", None) == "docker_not_on_path"
        assert getattr(record, "fallback_backend", None) == "none"
        assert getattr(record, "target", None) == "FirecrackerRootfsTarget"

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
