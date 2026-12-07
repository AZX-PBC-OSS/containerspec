from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
from collections.abc import Callable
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


class TestBuildahBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildahBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_calls_buildah_bud_then_push_for_oci(self, mock_exec: MagicMock) -> None:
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
        assert mock_exec.await_count == 2
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert bud_cmd[0] == "buildah"
        assert "bud" in bud_cmd
        assert "-f" in bud_cmd
        t_idx = bud_cmd.index("-t")
        assert bud_cmd[t_idx + 1] == "x:sha-abc"
        assert "--pull" in bud_cmd
        assert "--label" in bud_cmd
        label_idx = bud_cmd.index("--label")
        assert bud_cmd[label_idx + 1] == "foo=bar"
        assert bud_cmd[-1] == "."

        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd[0] == "buildah"
        assert "push" in push_cmd
        assert "oci-archive:/tmp/tar.tar" in push_cmd
        assert "x:sha-abc" in push_cmd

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
        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd == [
            "buildah",
            "push",
            "-f",
            "oci",
            "x:sha-abc",
            "oci-archive:/tmp/tar.tar",
        ]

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
            ),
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
        mock_export.assert_awaited_once_with(tag="x:sha-abc", dest="/tmp/rootfs")

    @pytest.mark.asyncio
    async def test_export_filesystem_mount_copy_umount_rm_sequence(self) -> None:
        backend = BuildahBackend()
        with patch("containerspec.backends._run_command", new_callable=AsyncMock) as mock_run:
            mock_run.side_effect = [
                (0, b"my-container\n", b""),
                (0, b"/mnt/point\n", b""),
                (0, b"", b""),
                (0, b"", b""),
                (0, b"", b""),
            ]
            await backend._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert mock_run.await_count == 5
        cmds = [call.args[0] for call in mock_run.call_args_list]
        assert cmds[0] == ["buildah", "from", "x:sha-abc"]
        assert cmds[1] == ["buildah", "mount", "my-container"]
        assert cmds[2] == ["cp", "-a", "/mnt/point/.", "/tmp/rootfs/"]
        assert cmds[3] == ["buildah", "umount", "my-container"]
        assert cmds[4] == ["buildah", "rm", "my-container"]
        labels = [call.kwargs["label"] for call in mock_run.call_args_list]
        assert labels == [
            "buildah.from",
            "buildah.mount",
            "buildah.copy",
            "buildah.umount",
            "buildah.rm",
        ]


class TestCommandCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_a_running_command_terminates_and_reaps_the_child(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        """Cancellation must not orphan docker buildx / buildah."""
        proc, started = running_proc
        with patch("containerspec.backends.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(_run_command(["buildah", "bud"], label="buildah.bud"))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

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
            await finish_wait.wait()
            wait_finished.set()
            return -15

        proc.communicate = AsyncMock(side_effect=communicate)
        proc.wait = AsyncMock(side_effect=wait)
        with patch("containerspec.backends.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(_run_command(["buildah", "bud"], label="buildah.bud"))
            await communicate_started.wait()
            task.cancel()
            await wait_started.wait()
            task.cancel()
            await asyncio.sleep(0)
            finish_wait.set()
            with pytest.raises(asyncio.CancelledError):
                await task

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


class TestBuildError:
    def test_defaults(self) -> None:
        err = BuildError("build failed")
        assert err.cmd is None
        assert err.stderr is None
        assert err.dockerfile_path is None
        assert str(err) == "build failed"

    def test_stores_cmd_stderr_and_dockerfile_path(self) -> None:
        err = BuildError(
            "build failed",
            cmd=["docker", "buildx", "build"],
            stderr="syntax error",
            dockerfile_path="/tmp/containerspec-failed.Dockerfile",
        )
        assert err.cmd == ["docker", "buildx", "build"]
        assert err.stderr == "syntax error"
        assert err.dockerfile_path == "/tmp/containerspec-failed.Dockerfile"
        assert "docker buildx build" in str(err)
        assert "syntax error" in str(err)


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
