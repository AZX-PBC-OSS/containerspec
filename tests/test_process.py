"""Unit tests for subprocess lifecycle, bounded capture, shielded waits, and output redaction."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, create_autospec, patch

import pytest
import tors

from containerspec import BuildError, ImageSpec, _build
from containerspec._process import (
    TERMINATE_GRACE_SECONDS,
    BoundedRedactingTail,
    abandoned_tasks,
    bind_output_redaction,
    communicate_and_check,
    observe_abandoned_task,
    redact_buildx_csv_value,
    redact_cmd,
    redact_error,
    redact_text,
    run_bounded_cleanup,
    run_command,
    terminate_process,
    track_abandoned_task,
)
from tests.conftest import FakeClock, log_records, make_proc


async def _assert_process_gone(pid: int, *, settle_seconds: float = 2.0) -> None:
    """Assert ``pid`` leaves the process table within ``settle_seconds``.

    A descendant of a killed leader is reparented and reaped by init, not by this
    process, so a delivered ``SIGKILL`` can appear as a short-lived zombie. Polling
    bounds that wait without accepting a survivor: a grandchild that ignored
    ``SIGTERM`` keeps running for its full sleep and fails here.
    """
    deadline = asyncio.get_running_loop().time() + settle_seconds
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        if asyncio.get_running_loop().time() >= deadline:
            pytest.fail(f"process {pid} survived teardown; it is still in the process table")
        await asyncio.sleep(0.02)


async def _spawn_session_leader(*, ignore_sigterm: bool = False) -> asyncio.subprocess.Process:
    """Spawn a real process in its own session that idles until it is signalled.

    The child reports readiness before the caller signals it, so an
    ``ignore_sigterm`` leader cannot be killed by a ``SIGTERM`` that arrives while
    its interpreter is still starting up.
    """
    script = "import signal, sys, time\n"
    if ignore_sigterm:
        script += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    script += "sys.stdout.write('ready\\n')\nsys.stdout.flush()\ntime.sleep(60)\n"
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        stdout=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None
    assert await asyncio.wait_for(proc.stdout.readline(), timeout=5) == b"ready\n"
    return proc


async def _stop_session_leader(proc: asyncio.subprocess.Process) -> None:
    """Kill and reap a test-spawned session leader, which spawns no children of its own."""
    with contextlib.suppress(ProcessLookupError):
        proc.kill()
    with contextlib.suppress(ProcessLookupError):
        await proc.wait()


class TestCommandSpawn:
    @pytest.mark.asyncio
    async def test_missing_executable_propagates_from_command_spawn(self, tmp_path: Path) -> None:
        """Shielding creation must not turn an ordinary spawn failure into cancellation."""
        missing = tmp_path / "missing-executable"

        with pytest.raises(FileNotFoundError):
            await asyncio.wait_for(run_command([str(missing)], label="process.spawn"), timeout=5)


class TestCommandCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_a_running_command_terminates_and_reaps_the_child(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        """Cancellation must not orphan docker buildx / buildah."""
        proc, started = running_proc
        with patch("containerspec._process.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(run_command(["buildah", "bud"], label="buildah.bud"))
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
        proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
        proc.pid = 12345
        proc.returncode = None
        proc.stdout = asyncio.StreamReader()
        proc.stderr = asyncio.StreamReader()

        run_started = asyncio.Event()
        reap_started = asyncio.Event()
        finish_wait = asyncio.Event()
        wait_finished = asyncio.Event()
        terminated = False

        def _terminate() -> None:
            nonlocal terminated
            terminated = True

        async def _wait() -> int:
            if not terminated:
                run_started.set()
                await asyncio.Event().wait()
            reap_started.set()
            await asyncio.wait_for(finish_wait.wait(), timeout=5)
            proc.returncode = -15
            wait_finished.set()
            return -15

        proc.terminate = MagicMock(side_effect=_terminate)
        proc.kill = MagicMock()
        proc.wait = AsyncMock(side_effect=_wait)

        with patch("containerspec._process.asyncio.create_subprocess_exec", return_value=proc):
            task = asyncio.create_task(run_command(["buildah", "bud"], label="buildah.bud"))
            await asyncio.wait_for(run_started.wait(), timeout=5)
            task.cancel()
            await asyncio.wait_for(reap_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            finish_wait.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        proc.terminate.assert_called_once_with()
        assert wait_finished.is_set()

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_cancelling_a_running_command_terminates_grandchild_in_process_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancellation must signal the process group so wrapped grandchildren cannot survive."""
        monkeypatch.setattr("containerspec._process.TERMINATE_GRACE_SECONDS", 0.5)
        pidfile = tmp_path / "grandchild.pid"
        grandchild_script = "import time; time.sleep(60)"
        child_script = (
            "import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', {grandchild_script!r}])\n"
            f"tmp = {str(pidfile)!r} + '.tmp'\n"
            "with open(tmp, 'w', encoding='utf-8') as fh:\n"
            "    fh.write(str(p.pid))\n"
            f"os.replace(tmp, {str(pidfile)!r})\n"
            "p.wait()\n"
        )

        task = asyncio.create_task(
            run_command([sys.executable, "-c", child_script], label="process.group")
        )
        grandchild_pid: int | None = None
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            while not pidfile.exists():
                if asyncio.get_running_loop().time() >= deadline:
                    pytest.fail("grandchild pidfile did not appear within 5s")
                await asyncio.sleep(0.02)
            grandchild_pid = int(pidfile.read_text(encoding="utf-8").strip())

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=10)

            await _assert_process_gone(grandchild_pid)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(task, timeout=5)
            if grandchild_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(grandchild_pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_cancelling_while_the_child_is_being_created_reaps_its_process_group(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancellation during creation must not abandon the tree the child already spawned."""
        monkeypatch.setattr("containerspec._process.TERMINATE_GRACE_SECONDS", 0.5)
        pidfile = tmp_path / "spawn-grandchild.pid"
        grandchild_script = "import time; time.sleep(60)"
        child_script = (
            "import os, subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', {grandchild_script!r}])\n"
            f"tmp = {str(pidfile)!r} + '.tmp'\n"
            "with open(tmp, 'w', encoding='utf-8') as fh:\n"
            "    fh.write(str(p.pid))\n"
            f"os.replace(tmp, {str(pidfile)!r})\n"
            "p.wait()\n"
        )
        real_exec = asyncio.create_subprocess_exec
        spawn_started = asyncio.Event()
        finish_spawn = asyncio.Event()

        async def held_exec(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
            proc = await real_exec(*args, **kwargs)
            spawn_started.set()
            await finish_spawn.wait()
            return proc

        grandchild_pid: int | None = None
        with patch("containerspec._process.asyncio.create_subprocess_exec", held_exec):
            task = asyncio.create_task(
                run_command([sys.executable, "-c", child_script], label="process.group.spawn")
            )
            try:
                await asyncio.wait_for(spawn_started.wait(), timeout=5)
                deadline = asyncio.get_running_loop().time() + 5.0
                while not pidfile.exists():
                    if asyncio.get_running_loop().time() >= deadline:
                        pytest.fail("grandchild pidfile did not appear within 5s")
                    await asyncio.sleep(0.02)
                grandchild_pid = int(pidfile.read_text(encoding="utf-8").strip())

                task.cancel()
                finish_spawn.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=10)

                await _assert_process_gone(grandchild_pid)
            finally:
                finish_spawn.set()
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(BaseException):
                        await asyncio.wait_for(task, timeout=5)
                if grandchild_pid is not None:
                    with contextlib.suppress(ProcessLookupError):
                        os.kill(grandchild_pid, signal.SIGKILL)

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_cancelling_a_running_command_escalates_sigkill_to_sigterm_trapping_grandchild(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the session leader exits on SIGTERM, a SIGTERM-ignoring grandchild is SIGKILLed."""
        monkeypatch.setattr("containerspec._process.TERMINATE_GRACE_SECONDS", 0.2)
        pidfile = tmp_path / "trapping-grandchild.pid"
        grandchild_script = (
            "import os, signal, time\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            f"tmp = {str(pidfile)!r} + '.tmp'\n"
            "with open(tmp, 'w', encoding='utf-8') as fh:\n"
            "    fh.write(str(os.getpid()))\n"
            f"os.replace(tmp, {str(pidfile)!r})\n"
            "time.sleep(60)\n"
        )
        child_script = (
            "import subprocess, sys, time\n"
            f"subprocess.Popen([sys.executable, '-c', {grandchild_script!r}])\n"
            "time.sleep(60)\n"
        )

        task = asyncio.create_task(
            run_command([sys.executable, "-c", child_script], label="process.group.escalate")
        )
        grandchild_pid: int | None = None
        try:
            deadline = asyncio.get_running_loop().time() + 5.0
            while not pidfile.exists():
                if asyncio.get_running_loop().time() >= deadline:
                    pytest.fail("SIGTERM-trapping grandchild pidfile did not appear within 5s")
                await asyncio.sleep(0.02)
            grandchild_pid = int(pidfile.read_text(encoding="utf-8").strip())

            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

            await _assert_process_gone(grandchild_pid)
        finally:
            if not task.done():
                task.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(task, timeout=5)
            if grandchild_pid is not None:
                with contextlib.suppress(ProcessLookupError):
                    os.kill(grandchild_pid, signal.SIGKILL)


class TestTerminateProcess:
    @pytest.mark.asyncio
    async def test_escalates_to_kill_when_sigterm_is_ignored(
        self, fake_clock: FakeClock, caplog: pytest.LogCaptureFixture
    ) -> None:
        wait_entered = asyncio.Event()
        kill_called = asyncio.Event()
        wait_cancelled = asyncio.Event()

        async def never_exits() -> int:
            wait_entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                wait_cancelled.set()
            return 0

        proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
        proc.pid = 4242
        proc.wait = AsyncMock(side_effect=never_exits)
        proc.terminate = MagicMock()
        proc.kill = MagicMock(side_effect=kill_called.set)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            task = asyncio.create_task(terminate_process(proc, label="buildah.bud"))
            await asyncio.wait_for(wait_entered.wait(), timeout=5)
            fake_clock.advance(TERMINATE_GRACE_SECONDS)
            await asyncio.wait_for(kill_called.wait(), timeout=5)
            fake_clock.advance(TERMINATE_GRACE_SECONDS)
            await asyncio.wait_for(task, timeout=5)

        await asyncio.wait_for(wait_cancelled.wait(), timeout=1)
        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        (unreaped,) = log_records(caplog, "containerspec.process.reap_failed")
        assert getattr(unreaped, "pid", None) == 4242
        assert getattr(unreaped, "grace_seconds", None) == TERMINATE_GRACE_SECONDS
        assert getattr(unreaped, "label", None) == "buildah.bud"
        assert getattr(unreaped, "reason", None) == "leader_stuck"

    @pytest.mark.asyncio
    async def test_kill_fallback_returns_after_the_child_is_reaped(
        self, fake_clock: FakeClock, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
        wait_entered = asyncio.Event()
        kill_called = asyncio.Event()
        reaped = asyncio.Event()

        async def wait() -> int:
            wait_entered.set()
            await asyncio.wait_for(kill_called.wait(), timeout=5)
            reaped.set()
            return -9

        proc.wait = AsyncMock(side_effect=wait)
        proc.terminate = MagicMock()
        proc.kill = MagicMock(side_effect=kill_called.set)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            task = asyncio.create_task(terminate_process(proc, label="mke2fs"))
            await asyncio.wait_for(wait_entered.wait(), timeout=5)
            fake_clock.advance(TERMINATE_GRACE_SECONDS)
            await asyncio.wait_for(task, timeout=5)

        proc.terminate.assert_called_once_with()
        proc.kill.assert_called_once_with()
        assert reaped.is_set()
        assert not log_records(caplog, "containerspec.process.reap_failed")

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_falls_back_to_the_direct_child_when_the_group_is_not_ours_to_signal(
        self,
        fake_clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A group we may not signal still gets its leader terminated and then killed."""
        proc = await _spawn_session_leader(ignore_sigterm=True)
        signalled: list[int] = []
        signalled_now = asyncio.Event()

        def refusing_killpg(pgid: int, sig: int) -> None:
            signalled.append(sig)
            signalled_now.set()
            raise PermissionError(1, "not permitted")

        monkeypatch.setattr(os, "killpg", refusing_killpg)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(
                    terminate_process(proc, label="buildah.copy", process_group=True)
                )
                await asyncio.wait_for(signalled_now.wait(), timeout=5)
                fake_clock.advance(TERMINATE_GRACE_SECONDS)
                await asyncio.wait_for(task, timeout=5)
        finally:
            await _stop_session_leader(proc)

        assert signalled == [signal.SIGTERM]
        assert proc.returncode == -signal.SIGKILL
        assert not log_records(caplog, "containerspec.process.reap_failed")

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_stops_waiting_when_the_group_probe_is_not_permitted(
        self,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An unreadable group is not a reason to escalate or to warn about survivors."""
        proc = await _spawn_session_leader()
        signalled: list[int] = []
        real_killpg = os.killpg

        def probing_killpg(pgid: int, sig: int) -> None:
            signalled.append(sig)
            if sig == 0:
                raise PermissionError(1, "not permitted")
            real_killpg(pgid, sig)

        monkeypatch.setattr(os, "killpg", probing_killpg)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                await asyncio.wait_for(
                    terminate_process(proc, label="buildah.copy", process_group=True), timeout=5
                )
        finally:
            await _stop_session_leader(proc)

        assert signal.SIGKILL not in signalled
        assert proc.returncode == -signal.SIGTERM
        assert not log_records(caplog, "containerspec.process.reap_failed")

    @pytest.mark.skipif(os.name != "posix", reason="POSIX process groups required")
    @pytest.mark.asyncio
    async def test_reports_a_process_group_that_outlives_sigkill(
        self,
        fake_clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A descendant surviving SIGKILL is reported within the two grace windows."""
        proc = await _spawn_session_leader()
        signalled: list[int] = []
        real_killpg = os.killpg
        sigterm_probe = asyncio.Event()
        sigkill_probe = asyncio.Event()

        def persisting_killpg(pgid: int, sig: int) -> None:
            signalled.append(sig)
            if sig == 0:
                # Every probe finds a live member, so the group never empties.
                (sigkill_probe if signal.SIGKILL in signalled else sigterm_probe).set()
                return
            real_killpg(pgid, sig)

        monkeypatch.setattr(os, "killpg", persisting_killpg)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(
                    terminate_process(proc, label="buildah.copy", process_group=True)
                )
                # The leader dies on SIGTERM, so its survivor window starts polling here.
                await asyncio.wait_for(sigterm_probe.wait(), timeout=5)
                fake_clock.advance(TERMINATE_GRACE_SECONDS)
                await asyncio.wait_for(sigkill_probe.wait(), timeout=5)
                # Never a third window: this one ends escalation.
                fake_clock.advance(TERMINATE_GRACE_SECONDS)
                await asyncio.wait_for(task, timeout=5)
        finally:
            await _stop_session_leader(proc)

        (unreaped,) = log_records(caplog, "containerspec.process.reap_failed")
        assert getattr(unreaped, "reason", None) == "group_survived"
        assert getattr(unreaped, "pid", None) == proc.pid
        assert getattr(unreaped, "grace_seconds", None) == TERMINATE_GRACE_SECONDS
        assert getattr(unreaped, "label", None) == "buildah.copy"

    @pytest.mark.asyncio
    async def test_tolerates_a_process_that_already_exited(self) -> None:
        proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
        proc.terminate = MagicMock(side_effect=ProcessLookupError)
        proc.kill = MagicMock()
        proc.wait = AsyncMock(return_value=0)

        await terminate_process(proc)

        proc.kill.assert_not_called()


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

    def test_redacts_message_and_stderr_when_redaction_context_active(self) -> None:
        with bind_output_redaction({"secret-token-123": "<redacted>"}):
            err = BuildError(
                "command failed with secret-token-123",
                stderr="echoed secret-token-123 on stderr",
            )
        assert err.reason == "command failed with <redacted>"
        assert err.stderr == "echoed <redacted> on stderr"
        assert "secret-token-123" not in str(err)

    def test_redacts_command_arguments_when_redaction_context_active(self) -> None:
        secret = "command-secret-123"
        with bind_output_redaction({secret: "<redacted>"}):
            err = BuildError(
                "build failed",
                cmd=["docker", "build", f"--build-arg=TOKEN={secret}"],
            )

        assert err.cmd == ["docker", "build", "--build-arg=TOKEN=<redacted>"]
        assert secret not in str(err)


class TestOutputRedaction:
    def test_redact_cmd_handles_separate_and_equals_label_forms(self) -> None:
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

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            pytest.param(
                ["docker", "buildx", "build", "--label", "PASSWORD=hunter2"],
                ["docker", "buildx", "build", "--label", "PASSWORD=<redacted>"],
                id="separate-sensitive",
            ),
            pytest.param(
                ["docker", "buildx", "build", "--label=PASSWORD=hunter2"],
                ["docker", "buildx", "build", "--label=PASSWORD=<redacted>"],
                id="joined-sensitive",
            ),
            pytest.param(
                ["docker", "buildx", "build", "--label=com.example.env=prod"],
                ["docker", "buildx", "build", "--label=com.example.env=prod"],
                id="joined-benign",
            ),
            pytest.param(
                ["docker", "buildx", "build", "--label=org.opencontainers.image.authors=Ada"],
                ["docker", "buildx", "build", "--label=org.opencontainers.image.authors=Ada"],
                id="joined-non-sensitive-oci-authors",
            ),
            pytest.param(
                ["docker", "buildx", "build", "--label=PASSWORD="],
                ["docker", "buildx", "build", "--label=PASSWORD="],
                id="joined-empty-sensitive",
            ),
        ],
    )
    def test_redact_cmd_handles_sensitive_and_benign_labels_in_separate_and_joined_forms(
        self, argv: list[str], expected: list[str]
    ) -> None:
        with bind_output_redaction({"redacted": "<redacted>"}):
            once = redact_cmd(argv)
            twice = redact_cmd(once)

        assert once == expected
        assert twice == once
        assert "hunter2" not in " ".join(once)

    def test_redact_cmd_is_idempotent(self) -> None:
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

    @pytest.mark.parametrize(
        ("argv", "expected"),
        [
            pytest.param(
                ["docker", "buildx", "build", "--build-arg", "NPM_TOKEN=s3cr3t"],
                ["docker", "buildx", "build", "--build-arg", "NPM_TOKEN=<redacted>"],
                id="separate",
            ),
            pytest.param(
                ["docker", "buildx", "build", "--build-arg=NPM_TOKEN=s3cr3t"],
                ["docker", "buildx", "build", "--build-arg=NPM_TOKEN=<redacted>"],
                id="joined",
            ),
        ],
    )
    def test_redact_cmd_masks_build_arg_values(self, argv: list[str], expected: list[str]) -> None:
        redacted = redact_cmd(argv)

        assert redacted == expected
        assert "s3cr3t" not in " ".join(redacted)

    def test_redact_cmd_masks_the_whole_build_arg_value_after_the_first_equals(self) -> None:
        redacted = redact_cmd(["--build-arg", "URL=https://user:pass@example.test/x?y=z"])

        assert redacted == ["--build-arg", "URL=<redacted>"]

    @pytest.mark.parametrize(
        "cmd",
        [
            pytest.param(["--build-arg", "KEY="], id="separate-empty"),
            pytest.param(["--build-arg=KEY="], id="joined-empty"),
            pytest.param(["--build-arg", "KEY"], id="separate-no-value"),
            pytest.param(["--build-arg=KEY"], id="joined-no-value"),
        ],
    )
    def test_redact_cmd_preserves_build_args_without_a_value(self, cmd: list[str]) -> None:
        assert redact_cmd(cmd) == cmd

    def test_redact_cmd_masks_sensitive_cache_options_and_keeps_context(self) -> None:
        cmd = [
            "docker",
            "buildx",
            "build",
            "--cache-from",
            "type=registry,ref=ghcr.io/acme/app:cache",
            "--cache-to=type=gha,scope=build,token=s3cr3t,mode=max",
        ]

        assert redact_cmd(cmd) == [
            "docker",
            "buildx",
            "build",
            "--cache-from",
            "type=registry,ref=ghcr.io/acme/app:cache",
            "--cache-to=type=gha,scope=build,token=<redacted>,mode=max",
        ]

    def test_redact_cmd_masks_sensitive_cache_options_in_separate_form(self) -> None:
        redacted = redact_cmd(["--cache-from", "type=s3,bucket=acme,secret_access_key=s3cr3t"])

        assert redacted == ["--cache-from", "type=s3,bucket=acme,secret_access_key=<redacted>"]

    def test_redact_cmd_masks_sensitive_cache_options_inside_quoted_csv_fields(self) -> None:
        cmd = [
            "--cache-from",
            'type=s3,"bucket=acme,private","secret_access_key=s3cr3t,with,commas"',
        ]

        once = redact_cmd(cmd)

        assert once == [
            "--cache-from",
            'type=s3,"bucket=acme,private",secret_access_key=<redacted>',
        ]
        assert "s3cr3t" not in once[1]
        assert redact_cmd(once) == once

    @pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
    def test_redact_cmd_applies_active_output_redaction_to_cache_context(
        self, joined: bool
    ) -> None:
        url_secret = "cache-url-secret-123"
        cache_value = f'type=gha,"url=https://{url_secret}.example",token=s3cr3t'
        cmd = [f"--cache-from={cache_value}"] if joined else ["--cache-from", cache_value]
        expected_value = "type=gha,url=https://<redacted>.example,token=<redacted>"
        expected = (
            [f"--cache-from={expected_value}"] if joined else ["--cache-from", expected_value]
        )

        with bind_output_redaction({url_secret: "<redacted>", "token": "<redacted>"}):
            once = redact_cmd(cmd)
            twice = redact_cmd(once)

        assert once == expected
        assert twice == once
        assert url_secret not in " ".join(once)

    @pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
    def test_late_error_redacts_cache_context_without_double_redacting_credentials(
        self, joined: bool
    ) -> None:
        url_secret = "cache-url-secret-123"
        cache_value = f'type=gha,"url=https://{url_secret}.example",token=s3cr3t'
        cmd = [f"--cache-from={cache_value}"] if joined else ["--cache-from", cache_value]
        failure = BuildError("build failed", cmd=cmd)

        with bind_output_redaction({url_secret: "<redacted>", "redacted": "<redacted>"}):
            rendered = redact_error(failure)

        assert url_secret not in rendered
        assert "url=https://<redacted>.example" in rendered
        assert "token=<redacted>" in rendered
        assert "<<redacted>>" not in rendered

    def test_redact_cmd_masks_a_whole_unparseable_cache_value(self) -> None:
        redacted = redact_cmd(["--cache-from", 'type=local,"dest=/tmp/s3cr3t'])

        assert redacted == ["--cache-from", "<redacted>"]
        assert "s3cr3t" not in redacted[1]

    def test_redact_cmd_masks_a_cache_field_without_an_equals_sign(self) -> None:
        redacted = redact_cmd(["--cache-to", "type=local,s3cr3t"])

        assert redacted == ["--cache-to", "<redacted>"]

    def test_redact_cmd_preserves_empty_sensitive_cache_option(self) -> None:
        cmd = ["--cache-from", "type=gha,token="]

        assert redact_cmd(cmd) == cmd

    @pytest.mark.parametrize(
        ("cache_value", "expected_value", "forbidden"),
        [
            pytest.param(
                "type=azblob,mode=max,account_url=https://acct.blob.core.windows.net/?sig=SASSECRET123",
                "type=azblob,mode=max,account_url=https://acct.blob.core.windows.net/?<redacted>",
                ("SASSECRET123",),
                id="azblob-sas-query",
            ),
            pytest.param(
                "type=s3,endpoint_url=https://user:pass@s3.example.com:9000/bucket",
                "type=s3,endpoint_url=https://<redacted>@s3.example.com:9000/bucket",
                ("user:pass", "pass"),
                id="url-userinfo",
            ),
            pytest.param(
                "type=azblob,account_url=https://acct.blob.core.windows.net/cache#frag-token-99",
                "type=azblob,account_url=https://acct.blob.core.windows.net/cache#<redacted>",
                ("frag-token-99",),
                id="url-fragment",
            ),
            pytest.param(
                "type=azblob,account_url=https://user:pass@acct.blob.core.windows.net/cache?sig=SAS%2BSECRET#frag99",
                "type=azblob,account_url=https://<redacted>@acct.blob.core.windows.net/cache?<redacted>#<redacted>",
                ("user:pass", "SAS%2BSECRET", "frag99"),
                id="url-userinfo-query-fragment",
            ),
            pytest.param(
                "type=azblob,account_url=https://[::1/bad?sig=SASSECRET123",
                "type=azblob,account_url=<redacted>",
                ("SASSECRET123", "[::1/bad"),
                id="malformed-url-fails-closed",
            ),
            pytest.param(
                "type=azblob,account_url=https://acct.blob.core.windows.net/cache",
                "type=azblob,account_url=https://acct.blob.core.windows.net/cache",
                (),
                id="benign-url-preserved",
            ),
        ],
    )
    @pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
    def test_redact_cmd_masks_url_credentials_in_cache_options_idempotently(
        self,
        cache_value: str,
        expected_value: str,
        forbidden: tuple[str, ...],
        joined: bool,
    ) -> None:
        cmd = [f"--cache-from={cache_value}"] if joined else ["--cache-from", cache_value]
        expected = (
            [f"--cache-from={expected_value}"] if joined else ["--cache-from", expected_value]
        )

        once = redact_cmd(cmd)
        twice = redact_cmd(once)

        assert once == expected
        assert twice == once
        for secret in forbidden:
            assert secret not in " ".join(once)

        # Active rules that match the placeholder word must not double-redact URLs or fail-closed fields.
        with bind_output_redaction({"redacted": "<redacted>"}):
            active_once = redact_cmd(cmd)
            active_twice = redact_cmd(active_once)
            late_repass = redact_cmd(once)

        assert active_once == expected
        assert active_twice == expected
        assert late_repass == expected
        assert "<<redacted>>" not in " ".join(active_once)

    @pytest.mark.parametrize(
        ("flag", "value", "expected_value", "forbidden"),
        [
            pytest.param(
                "--output",
                "type=image,name=ghcr.io/acme/app:v1,push=true",
                "type=image,name=ghcr.io/acme/app:v1,push=true",
                (),
                id="output-image",
            ),
            pytest.param(
                "--output",
                "type=s3,bucket=acme,secret_access_key=output-secret",
                "type=s3,bucket=acme,secret_access_key=<redacted>",
                ("output-secret",),
                id="output-sensitive-attribute",
            ),
            pytest.param(
                "--provenance",
                "mode=max,builder-id=https://builder.example",
                "mode=max,builder-id=https://builder.example",
                (),
                id="provenance-context",
            ),
            pytest.param(
                "--sbom",
                "mode=max,token=sbom-secret",
                "mode=max,token=<redacted>",
                ("sbom-secret",),
                id="sbom-token",
            ),
            pytest.param(
                "--provenance",
                "mode=max,builder-id=https://user:pass@builder.example",
                "mode=max,builder-id=https://<redacted>@builder.example",
                ("user:pass",),
                id="provenance-userinfo",
            ),
            pytest.param(
                "--output",
                'type=image,"name=ghcr.io/acme/app:v1,ghcr.io/acme/app:latest",push=true',
                'type=image,"name=ghcr.io/acme/app:v1,ghcr.io/acme/app:latest",push=true',
                (),
                id="output-multi-name",
            ),
            pytest.param(
                "--output",
                'type=local,"dest=/tmp/with,comma"',
                'type=local,"dest=/tmp/with,comma"',
                (),
                id="output-quoted",
            ),
        ],
    )
    @pytest.mark.parametrize("joined", [False, True], ids=["separate", "joined"])
    def test_redact_cmd_applies_buildx_csv_redaction_to_output_and_attestations(
        self,
        flag: str,
        value: str,
        expected_value: str,
        forbidden: tuple[str, ...],
        joined: bool,
    ) -> None:
        cmd = [f"{flag}={value}"] if joined else [flag, value]
        expected = [f"{flag}={expected_value}"] if joined else [flag, expected_value]

        once = redact_cmd(cmd)
        twice = redact_cmd(once)

        assert once == expected
        assert twice == once
        for secret in forbidden:
            assert secret not in " ".join(once)

    def test_redact_cmd_masks_secrets_inside_a_multi_name_image_output_field(self) -> None:
        secret = "registry-secret"
        value = f'type=image,"name=ghcr.io/acme/app:v1,{secret}.example/app:v1",push=true'
        expected = 'type=image,"name=ghcr.io/acme/app:v1,<redacted>.example/app:v1",push=true'

        with bind_output_redaction({secret: "<redacted>"}):
            once = redact_cmd(["--output", value])
            twice = redact_cmd(once)

        assert once == ["--output", expected]
        assert twice == once

    def test_redact_buildx_csv_value_keeps_a_multi_name_field_intact(self) -> None:
        from containerspec.validation import parse_buildx_csv_fields

        secret = "registry-secret"
        value = f'type=image,"name=ghcr.io/acme/app:v1,{secret}.example/app:v1",push=true'

        with bind_output_redaction({secret: "<redacted>"}):
            redacted = redact_buildx_csv_value(value, apply_active=True)
            reapplied = redact_buildx_csv_value(redacted, apply_active=True)

        assert parse_buildx_csv_fields(redacted) == (
            ("type", "image"),
            ("name", "ghcr.io/acme/app:v1,<redacted>.example/app:v1"),
            ("push", "true"),
        )
        assert secret not in redacted
        assert reapplied == redacted

    @pytest.mark.parametrize("flag", ["--output", "--provenance", "--sbom"])
    def test_redact_cmd_masks_a_whole_unparseable_buildx_csv_value(self, flag: str) -> None:
        redacted = redact_cmd([flag, 'type=local,"dest=/tmp/s3cr3t'])

        assert redacted == [flag, "<redacted>"]

    @pytest.mark.parametrize("flag", ["--output", "--provenance", "--sbom"])
    def test_redact_cmd_applies_active_redaction_to_retained_buildx_csv_fields(
        self, flag: str
    ) -> None:
        secret = "attestation-url-secret-123"
        value = f"mode=max,builder-id=https://{secret}.example"
        expected = "mode=max,builder-id=https://<redacted>.example"

        with bind_output_redaction({secret: "<redacted>"}):
            once = redact_cmd([f"{flag}={value}"])
            twice = redact_cmd(once)

        assert once == [f"{flag}={expected}"]
        assert twice == once

    def test_redact_cmd_is_idempotent_for_build_args_and_cache_values(self) -> None:
        cmd = [
            "docker",
            "buildx",
            "build",
            "--build-arg",
            "NPM_TOKEN=s3cr3t",
            "--build-arg=EMPTY=",
            "--cache-from=type=gha,scope=build,token=s3cr3t",
            "--cache-to",
            "type=local,dest=/tmp/cache",
        ]

        once = redact_cmd(cmd)

        assert redact_cmd(once) == once
        assert "s3cr3t" not in " ".join(once)

    def test_redact_cmd_placeholders_stay_stable_under_active_output_redaction(self) -> None:
        cmd = [
            "--build-arg",
            "NPM_TOKEN=s3cr3t",
            "--cache-from=type=gha,token=s3cr3t",
        ]
        expected = [
            "--build-arg",
            "NPM_TOKEN=<redacted>",
            "--cache-from=type=gha,token=<redacted>",
        ]

        with bind_output_redaction({"redacted": "<redacted>", "s3cr3t": "<redacted>"}):
            once = redact_cmd(cmd)
            twice = redact_cmd(once)

        assert once == expected
        assert twice == expected

    def test_redact_text_is_noop_without_active_context(self) -> None:
        assert redact_text("secret-value-123") == "secret-value-123"
        assert redact_text("") == ""

    def test_bind_output_redaction_prefers_the_longest_match_once_and_restores_context(
        self,
    ) -> None:
        rules = {
            "tok": "<redacted>",
            "ENV API=tok": "ENV API=<redacted>",
            "secret-value": "<redacted>",
        }
        with bind_output_redaction(rules):
            assert (
                redact_text("ENV API=tok and secret-value") == "ENV API=<redacted> and <redacted>"
            )
            with bind_output_redaction({}):
                assert redact_text("secret-value") == "secret-value"
            assert redact_text("secret-value") == "<redacted>"
        assert redact_text("secret-value") == "secret-value"

    def test_bind_output_redaction_resets_on_exception(self) -> None:
        with (
            pytest.raises(RuntimeError, match="boom"),
            bind_output_redaction({"secret-abc": "<redacted>"}),
        ):
            assert redact_text("secret-abc") == "<redacted>"
            raise RuntimeError("boom")
        assert redact_text("secret-abc") == "secret-abc"

    def test_leftmost_match_wins_over_a_longer_overlapping_rule(self) -> None:
        rules = {"AB": "<ab>", "BCD": "<bcd>"}
        with bind_output_redaction(rules):
            assert redact_text("ABCD") == "<ab>CD"
            assert redact_text("xBCD") == "x<bcd>"

    def test_redact_text_neutralizes_lone_surrogates_while_redacting(self) -> None:
        with bind_output_redaction({"secret-value": "<redacted>"}):
            redacted = redact_text("bad \ud800 secret-value \udfff")
        assert redacted == "bad \ufffd <redacted> \ufffd"

    def test_bare_value_redaction_length_boundaries(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).env(
            {
                "PASSWORD": "abc",
                "API_KEY": "abcd",
                "APP_ENV": "1" * 15,
                "WORKERS": "2" * 16,
            }
        )
        with bind_output_redaction(_build.collect_output_redactions(spec)):
            assert redact_text("abc") == "abc"
            assert redact_text("abcd") == "<redacted>"
            assert redact_text("1" * 15) == "1" * 15
            assert redact_text("2" * 16) == "<redacted>"

    def test_sensitive_expanded_label_value_redacts_against_its_rendered_directive(self) -> None:
        """Redaction parity: expanded label values must match the exact LABEL output."""
        spec = ImageSpec.from_registry("base", pin_digest=False).label(
            {"org.opencontainers.image.token": "tok$ecret-1234"}, expand=True
        )
        with bind_output_redaction(_build.collect_output_redactions(spec)):
            assert (
                redact_text('LABEL org.opencontainers.image.token="tok$ecret-1234"')
                == "LABEL org.opencontainers.image.token=<redacted>"
            )
            assert redact_text("tok$ecret-1234") == "<redacted>"

    def test_redaction_rules_accept_lone_surrogates_from_posix_env_values(self) -> None:
        """A surrogateescape-decoded ENV/ARG name or value must compile as a rule and redact.

        A value appears in both halves of its rule — the literal to find and the
        ``<name>=<redacted>`` replacement, which embeds the name — so both must be
        normalized before ``tors`` receives them, on the whole-text and streaming
        paths alike.
        """
        secret = "päss\udcff-token"
        with bind_output_redaction({secret: f"{secret}=<redacted>"}):
            assert redact_text(f"echo {secret} done") == "echo päss\ufffd-token=<redacted> done"
            tail = BoundedRedactingTail(max_size=200)
            tail.feed(f"echo {secret}")
            tail.feed(" done")
            captured = tail.finish()

        assert str(captured) == "echo päss\ufffd-token=<redacted> done"

    def test_oversized_output_above_the_replace_many_ceiling_is_fully_redacted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A redacted output above the single-call ceiling splices cleanly across windows."""
        monkeypatch.setattr("containerspec._process._REPLACE_MANY_OUTPUT_CEILING_BYTES", 256)
        monkeypatch.setattr("containerspec._process._REDACTION_WINDOW_CHARS", 32)
        rules = {"ENV A=1": "ENV A=<redacted>"}
        repeats = 20  # 140 chars in, 320 bytes out: above the 256-byte ceiling across 5 windows

        with bind_output_redaction(rules):
            redacted = redact_text("ENV A=1" * repeats)
            assert redact_text(redacted) is redacted

        assert "ENV A=1" not in redacted
        assert redacted.count("ENV A=<redacted>") == repeats
        assert len(redacted) == len("ENV A=<redacted>") * repeats

    def test_redaction_accepts_matching_text_exactly_at_the_fast_path_size_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The conservative fast-path bound must redact a matching text at its limit.

        ``redact_text`` sends at most ``ceiling // (4 + max_replacement_bytes)``
        characters through a single ``tors.replace_many`` call, so a text of
        exactly that length with a rule that rewrites it exercises the fast path
        with real materialised output rather than an unchanged pass-through.
        """
        ceiling = 256
        monkeypatch.setattr("containerspec._process._REPLACE_MANY_OUTPUT_CEILING_BYTES", ceiling)
        monkeypatch.setattr("containerspec._process._REDACTION_WINDOW_CHARS", 32)
        replacement = "<redacted>"
        limit = ceiling // (4 + len(replacement))
        text = ("secret" * (limit // len("secret") + 1))[:limit]

        with bind_output_redaction({"secret": replacement}):
            redacted = redact_text(text)

        assert len(text) == limit
        assert redacted == text.replace("secret", replacement)
        assert "secret" not in redacted

    def test_windowed_redaction_matches_replace_many_across_consecutive_windows(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A forced tiny window must splice to the same result as one ``replace_many`` pass.

        Patching both the window and the fast-path ceiling keeps this on the
        windowed path regardless of the shipped constants, and the keys exercise
        overlapping rules straddling a window edge plus a key longer than one
        window.
        """
        rules = {
            "AB": "<ab>",
            "BCD": "<bcd>",
            "WINDOW-SPANNING-SECRET": "<spanning>",
        }
        text = "AB" + "x" * 5 + "BCD" + "y" * 6 + "AB" * 3 + "WINDOW-SPANNING-SECRET" + "BCD"
        monkeypatch.setattr("containerspec._process._REDACTION_WINDOW_CHARS", 8)
        monkeypatch.setattr("containerspec._process._REPLACE_MANY_OUTPUT_CEILING_BYTES", 64)

        with bind_output_redaction(rules):
            redacted = redact_text(text)

        assert redacted == tors.CompiledPatterns(list(rules)).replace_many(text, rules)
        assert "WINDOW-SPANNING-SECRET" not in redacted
        assert "ABCD" not in redacted
        assert redacted.startswith("<ab>")

    def test_streaming_tail_neutralizes_lone_surrogates_across_feeds(self) -> None:
        with bind_output_redaction({"secret-value": "<redacted>"}):
            tail = BoundedRedactingTail(max_size=200)
            tail.feed("bad \ud800 sec")
            tail.feed("ret-value \udfff tail")
            captured = tail.finish()

        assert str(captured) == "bad \ufffd <redacted> \ufffd tail"

    def test_streaming_tail_redacts_non_ascii_secrets_at_every_character_split(self) -> None:
        secret = "päss🙂token-9"
        with bind_output_redaction({secret: "<redacted>"}):
            for split in range(1, len(secret)):
                tail = BoundedRedactingTail(max_size=200)
                tail.feed("lead " + secret[:split])
                tail.feed(secret[split:] + " trail")

                assert str(tail.finish()) == "lead <redacted> trail"

    @pytest.mark.parametrize("split", range(1, 14), ids=lambda split: f"split{split}")
    def test_streaming_tail_redacts_a_secret_split_at_every_offset(self, split: int) -> None:
        secret = "split-secret-9"
        with bind_output_redaction({secret: "<redacted>"}):
            tail = BoundedRedactingTail(max_size=500)
            tail.feed("lead " + secret[:split])
            tail.feed(secret[split:] + " trail")
            captured = tail.finish()

        assert str(captured) == "lead <redacted> trail"

    def test_streaming_tail_flushes_a_trailing_secret_on_finish(self) -> None:
        secret = "trailing-secret-9"
        with bind_output_redaction({secret: "<redacted>"}):
            tail = BoundedRedactingTail(max_size=500)
            tail.feed("lead " + secret)
            captured = tail.finish()

        assert str(captured) == "lead <redacted>"

    @pytest.mark.asyncio
    async def test_bind_output_redaction_propagates_to_asyncio_to_thread(self) -> None:
        with bind_output_redaction({"threaded-secret": "<redacted>"}):
            result = await asyncio.to_thread(redact_text, "saw threaded-secret in worker")
        assert result == "saw <redacted> in worker"

    @pytest.mark.asyncio
    async def test_captured_stderr_is_redacted_exactly_once(self) -> None:
        """A replacement containing another rule's key must not be rewritten twice.

        ``.env({"PASSWORD": "redacted"})`` produces both an
        ``ENV PASSWORD=redacted`` rule and a bare ``redacted`` rule, so a second
        substitution pass over already-redacted stderr would nest the placeholder.
        """
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"PASSWORD": "redacted"}
        )
        proc = make_proc(returncode=1, stderr=b"step failed with ENV PASSWORD=redacted")

        with (
            bind_output_redaction(_build.collect_output_redactions(spec)),
            pytest.raises(BuildError) as exc_info,
        ):
            await communicate_and_check(proc, cmd=["demo"], label="demo")

        assert exc_info.value.stderr == "step failed with ENV PASSWORD=<redacted>"

    def test_streaming_tail_without_redactor_remains_redactable_later(self) -> None:
        secret = "deferred-secret-4242"
        tail = BoundedRedactingTail(max_size=200)
        tail.feed(f"captured {secret}")
        unredacted = tail.finish()

        with bind_output_redaction({secret: "<redacted>"}):
            assert redact_text(unredacted) == "captured <redacted>"

    @pytest.mark.asyncio
    async def test_communicate_and_check_without_redactor_remains_redactable_later(self) -> None:
        secret = "deferred-proc-secret-4242"
        proc = make_proc(returncode=1, stderr=f"failed with {secret}".encode())

        with pytest.raises(BuildError) as exc_info:
            await communicate_and_check(proc, cmd=["demo"], label="demo")

        assert exc_info.value.stderr is not None
        with bind_output_redaction({secret: "<redacted>"}):
            assert redact_text(exc_info.value.stderr) == "failed with <redacted>"


class TestBoundedStreamingCapture:
    @pytest.mark.asyncio
    async def test_preserves_exact_boundary_output_without_truncation(self) -> None:
        payload = b"a" * 64
        proc = make_proc(returncode=0, stdout=payload, stderr=payload)
        rc, stdout, stderr = await communicate_and_check(
            proc, cmd=["demo"], label="demo", max_output_bytes=64
        )
        assert rc == 0
        assert stdout == payload
        assert stderr == payload

    @pytest.mark.asyncio
    async def test_truncates_oversized_streams_preserving_tail_and_prefix(self) -> None:
        head = b"FIRST_HEAD_MARKER\n" + (b"padding-" * 50)
        tail = b"TERMINAL_FAILURE_SENTINEL"
        proc = make_proc(returncode=1, stdout=head + tail, stderr=head + tail)

        with pytest.raises(BuildError) as exc_info:
            await communicate_and_check(proc, cmd=["demo"], label="demo", max_output_bytes=80)

        err = exc_info.value
        assert err.returncode == 1
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 80
        assert err.stderr.startswith("... (output truncated)\n")
        assert "TERMINAL_FAILURE_SENTINEL" in err.stderr
        assert "FIRST_HEAD_MARKER" not in err.stderr

    @pytest.mark.asyncio
    async def test_zero_max_output_bytes_drains_cleanly(self) -> None:
        proc = make_proc(returncode=0, stdout=b"ignored stdout", stderr=b"ignored stderr")
        rc, stdout, stderr = await communicate_and_check(
            proc, cmd=["demo"], label="demo", max_output_bytes=0
        )
        assert rc == 0
        assert stdout == b""
        assert stderr == b""

    @pytest.mark.asyncio
    async def test_missing_returncode_fails_closed_with_redacted_stderr(self) -> None:
        proc = make_proc(returncode=None, stderr=b"leaked secret-xyz-999")
        with (
            bind_output_redaction({"secret-xyz-999": "<redacted>"}),
            pytest.raises(BuildError, match="exited without a return code") as exc_info,
        ):
            await communicate_and_check(proc, cmd=["demo"], label="demo")

        err = exc_info.value
        assert err.returncode is None
        assert err.stderr == "leaked <redacted>"
        assert "secret-xyz-999" not in str(err)

    @pytest.mark.asyncio
    async def test_check_false_returns_nonzero_and_redacts_debug_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        proc = make_proc(returncode=7, stdout=b"ok", stderr=b"bad token-9988")
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({"token-9988": "<redacted>"}),
        ):
            rc, stdout, stderr = await communicate_and_check(
                proc, cmd=["demo"], label="demo", check=False
            )

        assert rc == 7
        assert stdout == b"ok"
        assert stderr == b"bad <redacted>"
        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.demo.failed"]
        assert getattr(failed_log, "rc", None) == 7
        assert getattr(failed_log, "stderr", None) == "bad <redacted>"

    @pytest.mark.asyncio
    async def test_oversized_stdout_is_bounded_truncated_and_left_unredacted(self) -> None:
        marker = "buildah-id-token-7788"
        payload = (
            b"FIRST_STDOUT_HEAD\n"
            + (b"padding-" * 50)
            + marker.encode("utf-8")
            + b":TERMINAL_STDOUT_SENTINEL"
        )
        proc = make_proc(returncode=0, stdout=payload, stderr=payload)

        with bind_output_redaction({marker: "<redacted>"}):
            rc, stdout, stderr = await communicate_and_check(
                proc, cmd=["demo"], label="demo", check=False, max_output_bytes=80
            )

        assert rc == 0
        assert len(stdout) <= 80
        assert stdout.startswith(b"... (output truncated)\n")
        assert b"TERMINAL_STDOUT_SENTINEL" in stdout
        assert b"FIRST_STDOUT_HEAD" not in stdout
        assert marker.encode("utf-8") in stdout
        assert b"<redacted>" not in stdout

        assert len(stderr) <= 80
        assert stderr.startswith(b"... (output truncated)\n")
        assert b"TERMINAL_STDOUT_SENTINEL" in stderr
        assert b"<redacted>" in stderr
        assert marker.encode("utf-8") not in stderr

    @pytest.mark.parametrize("tail_pad", [5, 25, 50, 74], ids=["pad5", "pad25", "pad50", "pad74"])
    @pytest.mark.asyncio
    async def test_secret_spanning_truncation_boundary_leaks_no_suffix(
        self, caplog: pytest.LogCaptureFixture, tail_pad: int
    ) -> None:
        secret = "".join(f"S{i:02d}K" for i in range(25))  # 100-char unique segments
        assert len(secret) == 100
        payload = (("HEAD_NOISE_" * 15) + secret + ("p" * tail_pad) + "TRAILING_DIAG").encode(
            "utf-8"
        )
        proc = make_proc(returncode=1, stderr=payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
            pytest.raises(BuildError) as exc_info,
        ):
            await communicate_and_check(proc, cmd=["demo"], label="demo", max_output_bytes=120)

        err = exc_info.value
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 120
        assert err.stderr.startswith("... (output truncated)\n")
        assert "TRAILING_DIAG" in err.stderr
        assert "<redacted>" in err.stderr

        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.demo.failed"]
        log_stderr = str(getattr(failed_log, "stderr", ""))
        for i in range(0, len(secret) - 9):
            fragment = secret[i : i + 10]
            assert fragment not in err.stderr
            assert fragment not in str(err)
            assert fragment not in log_stderr

    @pytest.mark.asyncio
    async def test_secret_longer_than_budget_leaks_no_suffix(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "".join(f"L{i:02d}X" for i in range(50))  # 200-char secret > 80-byte budget
        assert len(secret) == 200
        payload = (("HEAD_" * 20) + secret + " TRAILING_DIAG").encode("utf-8")
        proc = make_proc(returncode=1, stderr=payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
            pytest.raises(BuildError) as exc_info,
        ):
            await communicate_and_check(proc, cmd=["demo"], label="demo", max_output_bytes=80)

        err = exc_info.value
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 80
        assert err.stderr.startswith("... (output truncated)\n")
        assert "<redacted> TRAILING_DIAG" in err.stderr

        (failed_log,) = [r for r in caplog.records if r.message == "containerspec.demo.failed"]
        log_stderr = str(getattr(failed_log, "stderr", ""))
        for i in range(0, len(secret) - 9):
            fragment = secret[i : i + 10]
            assert fragment not in err.stderr
            assert fragment not in str(err)
            assert fragment not in log_stderr

    @pytest.mark.asyncio
    async def test_secret_split_across_stream_read_chunks_leaks_no_suffix(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "".join(f"Q{i:02d}Z" for i in range(25))  # 100-char secret
        short_prefix = secret[:12]
        full_payload = (("NOISE-" * 30) + secret + " AFTER_SECRET_DIAG\n").encode("utf-8")

        proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
        proc.pid = 54321
        proc.returncode = 1
        stdout_reader = asyncio.StreamReader()
        stdout_reader.feed_eof()
        stderr_reader = asyncio.StreamReader()
        proc.stdout = stdout_reader
        proc.stderr = stderr_reader
        proc.terminate = MagicMock()
        proc.kill = MagicMock()

        async def feed_chunks() -> None:
            for offset in range(0, len(full_payload), 13):
                stderr_reader.feed_data(full_payload[offset : offset + 13])
                await asyncio.sleep(0)
            stderr_reader.feed_eof()

        feeder = asyncio.create_task(feed_chunks())

        async def _wait() -> int:
            await feeder
            return 1

        proc.wait = AsyncMock(side_effect=_wait)

        rules = {short_prefix: "<short>", secret: "<redacted>"}
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction(rules),
            pytest.raises(BuildError) as exc_info,
        ):
            await communicate_and_check(proc, cmd=["demo"], label="demo", max_output_bytes=120)

        err = exc_info.value
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 120
        assert err.stderr.startswith("... (output truncated)\n")
        assert "<redacted> AFTER_SECRET_DIAG\n" in err.stderr
        assert "<short>" not in err.stderr
        for i in range(0, len(secret) - 9):
            assert secret[i : i + 10] not in err.stderr

    @pytest.mark.asyncio
    async def test_multibyte_utf8_truncation_stays_valid_within_byte_budget(self) -> None:
        payload = ("é" * 80 + "TAIL_OK").encode("utf-8")
        proc = make_proc(returncode=1, stderr=payload)

        with pytest.raises(BuildError) as exc_info:
            await communicate_and_check(proc, cmd=["demo"], label="demo", max_output_bytes=60)

        err = exc_info.value
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 60
        assert "\ufffd" not in err.stderr
        assert err.stderr.startswith("... (output truncated)\n")
        assert err.stderr.endswith("TAIL_OK")

    @pytest.mark.asyncio
    async def test_real_subprocess_large_output_is_bounded_and_preserves_failing_tail(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        import os

        secret = "subprocess-secret-sentinel-4455"
        script = (
            "import os, sys\n"
            "chunk = ('noise-line-' + 'x' * 90 + '\\n')\n"
            "for _ in range(6000):\n"
            "    sys.stdout.write(chunk)\n"
            "    sys.stderr.write(chunk)\n"
            "sys.stderr.write(f\"FINAL_ERROR_LINE secret={os.environ['TEST_SECRET']}\\n\")\n"
            "sys.exit(17)\n"
        )
        cmd = [sys.executable, "-c", script]
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "TEST_SECRET": secret},
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
            pytest.raises(BuildError) as exc_info,
        ):
            await communicate_and_check(proc, cmd=cmd, label="python.script", max_output_bytes=4096)

        err = exc_info.value
        assert err.returncode == 17
        assert err.stderr is not None
        assert len(err.stderr.encode("utf-8")) <= 4096
        assert err.stderr.startswith("... (output truncated)\n")
        assert "FINAL_ERROR_LINE secret=<redacted>" in err.stderr
        assert secret not in err.stderr
        assert secret not in str(err)
        (failed_log,) = log_records(caplog, "containerspec.python.script.failed")
        assert secret not in str(getattr(failed_log, "stderr", ""))


class TestShieldedWaitPrimitives:
    @pytest.mark.asyncio
    async def test_track_abandoned_task_retains_until_done_and_logs_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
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
    async def test_observe_abandoned_task_tracks_an_unsettled_worker(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A worker still running is handed off and logs its later failure."""
        release = asyncio.Event()

        async def failing_work() -> None:
            await release.wait()
            raise RuntimeError("late boom")

        before = set(abandoned_tasks)
        task = asyncio.create_task(failing_work())
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            handed_off = observe_abandoned_task(
                task,
                asyncio.CancelledError(),
                event="containerspec.test.abandoned",
                extra={"operation": "stage_build_context"},
            )
            assert handed_off is True
            assert task in abandoned_tasks - before
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            await asyncio.sleep(0)

        assert task not in abandoned_tasks
        (warning,) = log_records(caplog, "containerspec.test.abandoned")
        assert getattr(warning, "operation", None) == "stage_build_context"
        assert "late boom" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_observe_abandoned_task_logs_a_worker_that_settled_this_turn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A worker that failed in the cancellation turn keeps its diagnostic."""

        async def failing_work() -> None:
            raise RuntimeError("settled boom")

        task = asyncio.create_task(failing_work())
        await asyncio.sleep(0)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            handed_off = observe_abandoned_task(
                task,
                asyncio.CancelledError(),
                event="containerspec.test.abandoned",
                extra={},
            )

        assert handed_off is False
        assert task not in abandoned_tasks
        (warning,) = log_records(caplog, "containerspec.test.abandoned")
        assert "settled boom" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_observe_abandoned_task_does_not_log_the_propagated_exception_twice(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An exception the caller already sees propagating is not logged again."""
        failure = RuntimeError("propagated boom")

        async def failing_work() -> None:
            raise failure

        task = asyncio.create_task(failing_work())
        await asyncio.sleep(0)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            handed_off = observe_abandoned_task(
                task, failure, event="containerspec.test.abandoned", extra={}
            )

        assert handed_off is False
        assert not log_records(caplog, "containerspec.test.abandoned")

    @pytest.mark.asyncio
    async def test_observe_abandoned_task_ignores_cancelled_and_successful_workers(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        succeeded = asyncio.create_task(asyncio.sleep(0))
        cancelled = asyncio.create_task(asyncio.sleep(60))
        cancelled.cancel()
        await asyncio.gather(succeeded, cancelled, return_exceptions=True)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            for task in (succeeded, cancelled):
                assert (
                    observe_abandoned_task(
                        task,
                        asyncio.CancelledError(),
                        event="containerspec.test.abandoned",
                        extra={},
                    )
                    is False
                )

        assert not log_records(caplog, "containerspec.test.abandoned")

    @pytest.mark.asyncio
    async def test_abandoned_task_failure_log_redacts_external_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "late-worker-secret-7788"
        release = asyncio.Event()

        async def fail_after_caller_leaves() -> None:
            await release.wait()
            raise RuntimeError(f"daemon echoed {secret}")

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
        ):
            task = asyncio.create_task(fail_after_caller_leaves())
            track_abandoned_task(
                task,
                event="containerspec.build.abandoned_worker_failed",
                extra={"context_path": "/tmp/context"},
            )

        # The failure surfaces after the with-block exits; the done-callback keeps
        # the redaction rules captured when the task was registered.
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

        (warning,) = [
            rec
            for rec in caplog.records
            if rec.message == "containerspec.build.abandoned_worker_failed"
        ]
        assert getattr(warning, "error", None) == "daemon echoed <redacted>"

    @pytest.mark.asyncio
    async def test_abandoned_build_error_log_retains_redacted_stderr_and_command(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An abandoned task's BuildError log keeps the diagnostics that explain it."""
        secret = "late-build-secret-7788"
        release = asyncio.Event()
        # Built before any redaction binding exists, so its parts stay raw: only
        # the abandoned-task log composition can redact them. A secret that leaks
        # here proves that composition stopped redacting.
        failure = BuildError(
            f"docker build failed: {secret}",
            cmd=["docker", "buildx", "build", f"--build-arg=TOKEN={secret}"],
            stderr=f"compiler detail: {secret}\n",
            returncode=1,
        )

        async def fail_after_caller_leaves() -> None:
            await release.wait()
            raise failure

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
        ):
            task = asyncio.create_task(fail_after_caller_leaves())
            track_abandoned_task(
                task,
                event="containerspec.build.abandoned_worker_failed",
                extra={"context_path": "/tmp/context"},
            )

        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

        (warning,) = [
            rec
            for rec in caplog.records
            if rec.message == "containerspec.build.abandoned_worker_failed"
        ]
        error = getattr(warning, "error", "")
        assert secret not in error
        assert error == (
            "docker build failed: <redacted>\n"
            "Command: docker buildx build --build-arg=TOKEN=<redacted>\n"
            "stderr:\ncompiler detail: <redacted>\n"
        )

    @pytest.mark.asyncio
    async def test_abandoned_build_error_log_marker_survives_a_second_pass(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Redacting a BuildError twice must not nest an existing ``<redacted>`` marker."""
        release = asyncio.Event()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            bind_output_redaction({"redacted": "<redacted>"}),
        ):
            # Constructed inside the binding, so its parts are already redacted.
            raw_cmd = [
                "docker",
                "buildx",
                "build",
                "--label",
                'containerspec.image_spec={"layers":[]}',
                ".",
            ]
            expected_cmd = " ".join(redact_cmd(raw_cmd))
            failure = BuildError("build failed", cmd=raw_cmd, stderr="echo redacted\n")

            async def fail_after_caller_leaves() -> None:
                await release.wait()
                raise failure

            task = asyncio.create_task(fail_after_caller_leaves())
            track_abandoned_task(
                task,
                event="containerspec.build.abandoned_worker_failed",
                extra={},
            )

        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await asyncio.sleep(0)

        (warning,) = [
            rec
            for rec in caplog.records
            if rec.message == "containerspec.build.abandoned_worker_failed"
        ]
        error = getattr(warning, "error", "")
        assert error == f"build failed\nCommand: {expected_cmd}\nstderr:\necho <redacted>\n"
        assert "<<redacted>" not in error
        with bind_output_redaction({"redacted": "<redacted>"}):
            assert redact_text(error) == error

    @pytest.mark.asyncio
    async def test_run_bounded_cleanup_cancels_and_reaps_on_timeout_across_caller_cancel(
        self, fake_clock: FakeClock
    ) -> None:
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

        outer = asyncio.create_task(run_bounded_cleanup(slow_teardown(), timeout=30.0))
        await asyncio.wait_for(started.wait(), timeout=5)
        outer.cancel()
        await asyncio.sleep(0)
        assert not outer.done()

        fake_clock.advance(30.0)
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
        self, fake_clock: FakeClock, caplog: pytest.LogCaptureFixture
    ) -> None:
        started = asyncio.Event()
        reap_entered = asyncio.Event()
        release_reap = asyncio.Event()
        reap_finished = asyncio.Event()

        async def stuck_teardown() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                reap_entered.set()
                await asyncio.wait_for(release_reap.wait(), timeout=5)
                reap_finished.set()
                raise

        expected_reap_timeout = 2 * TERMINATE_GRACE_SECONDS + 1.0
        before = set(abandoned_tasks)
        tracked: set[asyncio.Task[object]] = set()
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                outer = asyncio.create_task(
                    run_bounded_cleanup(
                        stuck_teardown(),
                        timeout=30.0,
                        label="buildah.umount",
                    )
                )
                await asyncio.wait_for(started.wait(), timeout=5)
                fake_clock.advance(30.0)
                await asyncio.wait_for(reap_entered.wait(), timeout=5)
                assert not outer.done()
                fake_clock.advance(expected_reap_timeout)
                timed_out, was_cancelled, err = await asyncio.wait_for(outer, timeout=5)

            assert timed_out is True
            assert was_cancelled is False
            assert err is None
            assert reap_entered.is_set()
            assert not reap_finished.is_set()

            (slow_log,) = log_records(caplog, "containerspec.cleanup.reap_slow")
            assert getattr(slow_log, "label", None) == "buildah.umount"
            assert getattr(slow_log, "reap_timeout_seconds", None) == expected_reap_timeout

            tracked = abandoned_tasks - before
            assert len(tracked) == 1
        finally:
            release_reap.set()

        await asyncio.wait_for(reap_finished.wait(), timeout=5)
        await asyncio.gather(*tracked, return_exceptions=True)
        await asyncio.sleep(0)
        assert not (tracked & abandoned_tasks)
