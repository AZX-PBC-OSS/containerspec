"""Shared test fixtures for containerspec."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture
def running_proc() -> tuple[MagicMock, asyncio.Event]:
    """A subprocess double that keeps running until the awaiting task is cancelled.

    ``terminate``/``kill`` stay synchronous, as they are on a real
    ``asyncio.subprocess.Process``, and ``wait()`` resolves once the caller tears
    the child down. The event is set once the child is being waited on.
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
