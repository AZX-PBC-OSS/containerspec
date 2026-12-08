"""Shared test fixtures and pytest hooks for containerspec."""

from __future__ import annotations

import asyncio
import logging
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest

from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import write_sidecar

if TYPE_CHECKING:
    from containerspec import ImageSpec

EXT4_IMAGE_BYTES = b"ext4-image-bytes"
OCI_ARCHIVE_BYTES = b"oci-tar-bytes"


class _TerminalReporter(Protocol):
    def write_line(self, line: str | bytes, **markup: bool) -> None: ...


class _FailOnSkipPlugin:
    """Fail the pytest session if any test is skipped."""

    def __init__(self) -> None:
        self.skipped = 0

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped and not hasattr(report, "wasxfail"):
            self.skipped += 1

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if self.skipped > 0 and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(
        self,
        terminalreporter: _TerminalReporter,
        exitstatus: int,
        config: pytest.Config,
    ) -> None:
        del exitstatus, config
        if self.skipped > 0:
            terminalreporter.write_line(
                f"FAIL (--fail-on-skip): {self.skipped} test(s) were skipped.",
                red=True,
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fail-on-skip",
        action="store_true",
        default=False,
        help="Exit non-zero if any test is skipped during the session.",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--fail-on-skip"):
        config.pluginmanager.register(_FailOnSkipPlugin(), name="containerspec_fail_on_skip")


def make_proc(
    *,
    returncode: int | None = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> MagicMock:
    """Create an autospecced ``asyncio.subprocess.Process`` double with real streams."""
    proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
    proc.pid = 12345
    proc.returncode = returncode

    stdout_reader = asyncio.StreamReader()
    if stdout:
        stdout_reader.feed_data(stdout)
    stdout_reader.feed_eof()
    proc.stdout = stdout_reader

    stderr_reader = asyncio.StreamReader()
    if stderr:
        stderr_reader.feed_data(stderr)
    stderr_reader.feed_eof()
    proc.stderr = stderr_reader

    proc.wait = AsyncMock(return_value=returncode)
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    return proc


@pytest.fixture
async def running_proc() -> tuple[MagicMock, asyncio.Event]:
    """A subprocess double whose streams and ``wait()`` block until terminated.

    ``terminate``/``kill`` stay synchronous, as they are on a real
    ``asyncio.subprocess.Process``. ``wait()`` sets the returned event and blocks
    until ``terminate()`` or ``kill()`` transitions the child to exited.
    """
    proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
    proc.pid = 12345
    proc.returncode = None
    proc.stdout = asyncio.StreamReader()
    proc.stderr = asyncio.StreamReader()

    started = asyncio.Event()
    exited = asyncio.Event()

    def _terminate() -> None:
        proc.returncode = -15
        exited.set()

    def _kill() -> None:
        proc.returncode = -9
        exited.set()

    async def _wait() -> int:
        started.set()
        await exited.wait()
        assert proc.returncode is not None
        return proc.returncode

    proc.terminate = MagicMock(side_effect=_terminate)
    proc.kill = MagicMock(side_effect=_kill)
    proc.wait = AsyncMock(side_effect=_wait)
    return proc, started


async def write_ext4_image(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
    """Write a stub ext4 image to a fresh staging destination."""
    assert not Path(dest).exists()
    Path(dest).write_bytes(EXT4_IMAGE_BYTES)


async def write_oci_archive(**kwargs: object) -> None:
    """Write a stub OCI archive to a fresh staging destination."""
    output_path = kwargs["output_path"]
    assert isinstance(output_path, str)
    assert not Path(output_path).exists()
    Path(output_path).write_bytes(OCI_ARCHIVE_BYTES)


def write_artifact_sidecar(
    sidecar_path: Path,
    *,
    artifact_path: Path,
    hash_16: str,
    spec_json: str = "{}",
    target_params: dict[str, Any] | None = None,
) -> None:
    """Hash ``artifact_path`` and write a matching integrity sidecar at ``sidecar_path``."""
    artifact_size, artifact_sha256 = validate_and_hash_artifact(artifact_path)
    write_sidecar(
        str(sidecar_path),
        hash_16=hash_16,
        spec_json=spec_json,
        artifact_size=artifact_size,
        artifact_sha256=artifact_sha256,
        target_params=target_params,
    )


def log_records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    """Return all captured log records matching ``event``."""
    return [rec for rec in caplog.records if rec.message == event]


def staged_relative_files(spec: ImageSpec) -> set[str]:
    """Files staged under the build context's ``ctx_*`` tree, relative to it."""
    context_dir, _ = spec._prepare_build_context(spec.to_dockerfile())
    try:
        ctx_root = next(Path(context_dir).glob("ctx_*"))
        return {p.relative_to(ctx_root).as_posix() for p in ctx_root.rglob("*") if p.is_file()}
    finally:
        shutil.rmtree(context_dir, ignore_errors=True)


def integrity_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return ``reason`` fields from captured ``containerspec.cache.integrity_failed`` records."""
    return [
        getattr(rec, "reason", "")
        for rec in log_records(caplog, "containerspec.cache.integrity_failed")
    ]
