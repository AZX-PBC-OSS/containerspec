"""Shared test fixtures for containerspec."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest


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
