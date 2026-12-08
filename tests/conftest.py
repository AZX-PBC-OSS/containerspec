"""Shared test fixtures and pytest hooks for containerspec."""

from __future__ import annotations

import asyncio
from typing import Protocol
from unittest.mock import AsyncMock, MagicMock

import pytest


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


@pytest.fixture
def running_proc() -> tuple[MagicMock, asyncio.Event]:
    """A subprocess double whose ``communicate()`` blocks until the gate releases.

    ``terminate``/``kill`` stay synchronous, as they are on a real
    ``asyncio.subprocess.Process``. ``communicate()`` blocks until cancelled
    (its gate is never set), while ``wait()`` resolves immediately with ``-15``
    (SIGKILL escalation has its own test). The returned event is set once
    ``communicate()`` has started.
    """
    proc = MagicMock()
    proc.returncode = None
    started = asyncio.Event()

    async def communicate() -> tuple[bytes, bytes]:
        started.set()
        await asyncio.Event().wait()

    proc.communicate = AsyncMock(side_effect=communicate)
    proc.wait = AsyncMock(return_value=-15)
    return proc, started
