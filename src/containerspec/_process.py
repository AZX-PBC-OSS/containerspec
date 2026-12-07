"""Shared subprocess lifecycle, bounded shielded waits, and argv redaction."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
from collections.abc import Coroutine, Sequence
from typing import Any

logger = logging.getLogger("containerspec")

# How long a child gets to honour SIGTERM before teardown escalates to SIGKILL.
TERMINATE_GRACE_SECONDS: float = 5.0

_SPEC_LABEL_PREFIX = "containerspec.image_spec="
_SPEC_LABEL_FLAG_PREFIX = "--label=containerspec.image_spec="


def _redact_spec_label_value(raw_value: str) -> str:
    raw_bytes = raw_value.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return f"<redacted sha256:{digest} len={len(raw_bytes)}>"


def redact_cmd(cmd: Sequence[str]) -> list[str]:
    """Return a copy of ``cmd`` with ``containerspec.image_spec`` label payloads redacted.

    The canonical spec JSON includes ``ENV`` values and ``ARG`` defaults, so
    emitting it verbatim in INFO logs or exception messages risks leaking
    credentials and producing oversized log records.
    """
    redacted: list[str] = []
    redact_next_label = False
    for arg in cmd:
        if redact_next_label:
            redact_next_label = False
            if arg.startswith(_SPEC_LABEL_PREFIX):
                payload = arg[len(_SPEC_LABEL_PREFIX) :]
                redacted.append(f"{_SPEC_LABEL_PREFIX}{_redact_spec_label_value(payload)}")
            else:
                redacted.append(arg)
            continue

        if arg == "--label":
            redact_next_label = True
            redacted.append(arg)
        elif arg.startswith(_SPEC_LABEL_FLAG_PREFIX):
            payload = arg[len(_SPEC_LABEL_FLAG_PREFIX) :]
            redacted.append(f"{_SPEC_LABEL_FLAG_PREFIX}{_redact_spec_label_value(payload)}")
        else:
            redacted.append(arg)
    return redacted


async def wait_absorbing_cancel(
    task: asyncio.Task[Any],
    *,
    deadline: float | None = None,
) -> tuple[bool, bool]:
    """Wait for ``task`` without letting caller cancellation interrupt it.

    Returns ``(completed, was_cancelled)``. When ``deadline`` (an event-loop
    monotonic timestamp) is given and reached before ``task`` completes, returns
    ``(False, was_cancelled)`` without cancelling ``task`` — callers choose
    whether to cancel, escalate, or hand ``task`` off to background tracking.
    """
    loop = asyncio.get_running_loop()
    was_cancelled = False
    while not task.done():
        remaining: float | None = None
        if deadline is not None:
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False, was_cancelled
        try:
            done, _ = await asyncio.wait({task}, timeout=remaining)
            if not done:
                return False, was_cancelled
        except asyncio.CancelledError:
            was_cancelled = True
    return True, was_cancelled


async def await_uninterruptible[T](task: asyncio.Task[T]) -> T:
    """Await ``task`` to completion across repeated caller cancellations.

    If ``task`` fails with an exception, that exception takes precedence; if it
    succeeds after cancellation arrived while waiting, ``CancelledError`` is
    re-raised so cancellation is never lost.
    """
    _, was_cancelled = await wait_absorbing_cancel(task)
    result = task.result()
    if was_cancelled:
        raise asyncio.CancelledError
    return result


async def run_bounded_cleanup(
    coro: Coroutine[Any, Any, Any],
    *,
    timeout: float,
) -> tuple[bool, bool, Exception | None]:
    """Run a teardown coroutine within ``timeout``, absorbing caller cancellation.

    If ``timeout`` expires before completion, cancels the teardown task and
    waits uninterruptibly for it to finish reaping its subprocess.

    Returns ``(timed_out, was_cancelled, error)``. Non-``Exception``
    ``BaseException`` failures (e.g. ``KeyboardInterrupt``) are re-raised.
    """
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(coro)
    completed, was_cancelled = await wait_absorbing_cancel(task, deadline=loop.time() + timeout)
    timed_out = not completed

    if timed_out and not task.done():
        task.cancel()
        _, cancelled_during_reap = await wait_absorbing_cancel(task)
        was_cancelled = was_cancelled or cancelled_during_reap

    err: Exception | None = None
    if task.cancelled():
        if not timed_out:
            was_cancelled = True
    else:
        exc = task.exception()
        if exc is not None:
            if not isinstance(exc, Exception):
                raise exc
            err = exc

    return timed_out, was_cancelled, err


async def terminate_process(
    proc: asyncio.subprocess.Process,
    *,
    label: str = "process",
    grace_seconds: float | None = None,
) -> None:
    """Stop a child process and reap it, escalating to ``kill`` after a grace period.

    Cancellation and failure paths own a child the event loop will never wait on
    again; without this a cancelled build leaves ``buildx``/``buildah``/``mke2fs``/
    ``tar``/``docker run`` running after the caller has gone.
    """
    grace = TERMINATE_GRACE_SECONDS if grace_seconds is None else grace_seconds
    waiter = asyncio.create_task(proc.wait())
    loop = asyncio.get_running_loop()
    was_cancelled = False

    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    exited, cancelled = await wait_absorbing_cancel(waiter, deadline=loop.time() + grace)
    was_cancelled = was_cancelled or cancelled
    if not exited:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        exited, cancelled = await wait_absorbing_cancel(waiter, deadline=loop.time() + grace)
        was_cancelled = was_cancelled or cancelled
        if not exited:
            # The child may be stuck in the kernel; do not also leak our waiter.
            waiter.cancel()
            _, cancelled = await wait_absorbing_cancel(waiter)
            was_cancelled = was_cancelled or cancelled
            logger.warning(
                "containerspec.process.reap_failed",
                extra={"pid": proc.pid, "grace_seconds": grace, "label": label},
            )
    if exited:
        waiter.result()
    if was_cancelled:
        raise asyncio.CancelledError
