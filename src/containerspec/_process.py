"""Shared subprocess lifecycle, bounded shielded waits, and output redaction."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
from collections import deque
from collections.abc import Coroutine, Generator, Mapping, Sequence
from contextvars import ContextVar
from typing import Any, Final

logger = logging.getLogger("containerspec")

# How long a child gets to honour SIGTERM before teardown escalates to SIGKILL.
TERMINATE_GRACE_SECONDS: float = 5.0
MAX_CAPTURED_OUTPUT_BYTES: Final[int] = 1_048_576
_STREAM_READ_CHUNK_BYTES: Final[int] = 65536
_OUTPUT_TRUNCATED_PREFIX: Final[bytes] = b"... (output truncated)\n"

_SPEC_LABEL_PREFIX = "containerspec.image_spec="
_SPEC_LABEL_FLAG_PREFIX = "--label=containerspec.image_spec="
_REDACTED_PLACEHOLDER_RE = re.compile(r"^<redacted sha256:[0-9a-f]{12} len=\d+>$")

_output_redactor: ContextVar[tuple[re.Pattern[str], dict[str, str]] | None] = ContextVar(
    "containerspec_output_redactor", default=None
)

abandoned_tasks: set[asyncio.Task[Any]] = set()


@contextlib.contextmanager
def bind_output_redaction(replacements: Mapping[str, str]) -> Generator[None]:
    """Bind build-scoped literal replacement rules to the active async context."""
    filtered = {k: v for k, v in replacements.items() if k}
    state: tuple[re.Pattern[str], dict[str, str]] | None = None
    if filtered:
        ordered = sorted(filtered, key=len, reverse=True)
        pattern = re.compile("|".join(re.escape(key) for key in ordered))
        state = (pattern, filtered)
    token = _output_redactor.set(state)
    try:
        yield
    finally:
        _output_redactor.reset(token)


def redact_text(text: str) -> str:
    """Apply active build-scoped output redaction rules in a single pass."""
    state = _output_redactor.get()
    if state is None or not text:
        return text
    pattern, mapping = state
    return pattern.sub(lambda match: mapping[match.group(0)], text)


def track_abandoned_task(
    task: asyncio.Task[Any],
    *,
    event: str,
    extra: dict[str, Any],
) -> None:
    """Keep a strong reference to an abandoned task and log any non-cancel failure."""

    def _on_done(done_task: asyncio.Task[Any]) -> None:
        abandoned_tasks.discard(done_task)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            logger.warning(event, extra={**extra, "error": str(exc)})

    abandoned_tasks.add(task)
    task.add_done_callback(_on_done)


def _redact_spec_label_value(raw_value: str) -> str:
    if _REDACTED_PLACEHOLDER_RE.fullmatch(raw_value):
        return raw_value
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


class BuildError(RuntimeError):
    """Raised when a build subprocess or backend fails. Includes stderr, command, and return code."""

    def __init__(
        self,
        message: str,
        *,
        cmd: list[str] | None = None,
        stderr: str | None = None,
        returncode: int | None = None,
        dockerfile_path: str | None = None,
    ) -> None:
        safe_message = redact_text(message)
        safe_cmd = redact_cmd(cmd) if cmd is not None else None
        safe_stderr = redact_text(stderr) if stderr is not None else None
        self.reason: str = safe_message
        self.cmd: list[str] | None = safe_cmd
        self.stderr: str | None = safe_stderr
        self.returncode: int | None = returncode
        self.dockerfile_path: str | None = dockerfile_path
        parts = [safe_message]
        if safe_cmd:
            parts.append(f"Command: {' '.join(safe_cmd)}")
        if safe_stderr:
            parts.append(f"stderr:\n{safe_stderr}")
        super().__init__("\n".join(parts))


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


async def run_bounded_cleanup(
    coro: Coroutine[Any, Any, Any],
    *,
    timeout: float,
    reap_timeout: float | None = None,
    label: str = "cleanup",
) -> tuple[bool, bool, Exception | None]:
    """Run a teardown coroutine within ``timeout``, absorbing caller cancellation.

    If ``timeout`` expires before completion, cancels the teardown task and
    waits up to ``reap_timeout`` for it to finish reaping its subprocess. If it
    still has not settled, logs ``containerspec.cleanup.reap_slow``, tracks the
    abandoned task, and returns so the caller is never hung indefinitely.

    Returns ``(timed_out, was_cancelled, error)``. Non-``Exception``
    ``BaseException`` failures (e.g. ``KeyboardInterrupt``) are re-raised.
    """
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(coro)
    completed, was_cancelled = await wait_absorbing_cancel(task, deadline=loop.time() + timeout)
    timed_out = not completed

    if timed_out and not task.done():
        effective_reap_timeout = (
            2 * TERMINATE_GRACE_SECONDS + 1.0 if reap_timeout is None else reap_timeout
        )
        task.cancel()
        reaped, cancelled_during_reap = await wait_absorbing_cancel(
            task, deadline=loop.time() + effective_reap_timeout
        )
        was_cancelled = was_cancelled or cancelled_during_reap
        if not reaped:
            logger.warning(
                "containerspec.cleanup.reap_slow",
                extra={"label": label, "reap_timeout_seconds": effective_reap_timeout},
            )
            track_abandoned_task(
                task,
                event="containerspec.cleanup.abandoned_failed",
                extra={"label": label},
            )
            return True, was_cancelled, None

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


async def _read_stream_tail(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int,
) -> bytes:
    """Drain ``stream`` to EOF, keeping at most the trailing ``max_bytes`` bytes."""
    if stream is None:
        return b""
    limit = max(0, max_bytes)
    chunks: deque[bytes] = deque()
    buffered = 0
    truncated = False

    while True:
        chunk = await stream.read(_STREAM_READ_CHUNK_BYTES)
        if not chunk:
            break
        if limit == 0:
            truncated = True
            continue
        if len(chunk) > limit:
            chunks.clear()
            chunks.append(chunk[-limit:])
            buffered = limit
            truncated = True
            continue
        chunks.append(chunk)
        buffered += len(chunk)
        if buffered > limit:
            truncated = True
            overflow = buffered - limit
            while overflow > 0 and chunks:
                head = chunks[0]
                if len(head) <= overflow:
                    chunks.popleft()
                    overflow -= len(head)
                    buffered -= len(head)
                else:
                    chunks[0] = head[overflow:]
                    buffered -= overflow
                    overflow = 0

    if limit == 0:
        return b""
    data = b"".join(chunks)
    if not truncated:
        return data
    prefix = _OUTPUT_TRUNCATED_PREFIX
    if len(prefix) >= limit:
        return prefix[:limit]
    tail_budget = limit - len(prefix)
    return prefix + data[-tail_budget:]


async def communicate_and_check(
    proc: asyncio.subprocess.Process,
    *,
    cmd: Sequence[str],
    label: str,
    check: bool = True,
    max_output_bytes: int = MAX_CAPTURED_OUTPUT_BYTES,
) -> tuple[int, bytes, bytes]:
    """Wait for ``proc`` to finish, capturing bounded trailing output and checking exit status.

    Drains stdout and stderr concurrently with ``proc.wait()`` while bounding
    buffered output to ``max_output_bytes``. Reaps the child on cancellation or
    interruption, applies active output redaction to decoded stderr, logs
    ``containerspec.{label}.failed`` at ``DEBUG`` on non-zero exit, and raises
    ``BuildError`` when ``check`` is True.
    """
    stdout_task = asyncio.create_task(_read_stream_tail(proc.stdout, max_bytes=max_output_bytes))
    stderr_task = asyncio.create_task(_read_stream_tail(proc.stderr, max_bytes=max_output_bytes))
    wait_task = asyncio.create_task(proc.wait())
    tasks: tuple[asyncio.Task[Any], ...] = (stdout_task, stderr_task, wait_task)
    try:
        stdout, stderr, _ = await asyncio.gather(stdout_task, stderr_task, wait_task)
    except BaseException:
        for task in tasks:
            if not task.done():
                task.cancel()
        for task in tasks:
            if not task.done():
                await wait_absorbing_cancel(task)
            with contextlib.suppress(BaseException):
                task.result()
        # A cancelled or failed wait leaves the child running; reap it before
        # the caller sees the failure, then let the original exception propagate.
        await terminate_process(proc, label=label)
        raise
    rc = proc.returncode
    if rc is None:
        err = redact_text(stderr.decode(errors="replace")) if stderr else "(no stderr)"
        raise BuildError(
            f"{label} exited without a return code",
            cmd=list(cmd),
            stderr=err,
        )
    if rc != 0:
        err = redact_text(stderr.decode(errors="replace")) if stderr else "(no stderr)"
        logger.debug(
            f"containerspec.{label}.failed",
            extra={"rc": rc, "stderr": err},
        )
        if check:
            raise BuildError(
                f"{label} failed with exit code {rc}",
                cmd=list(cmd),
                stderr=err,
                returncode=rc,
            )
    return rc, stdout, stderr


async def run_command(
    cmd: Sequence[str],
    *,
    label: str,
) -> tuple[int, bytes, bytes]:
    """Run a subprocess, log start/completion, and raise ``BuildError`` on failure."""
    safe_cmd = redact_cmd(cmd)
    logger.info(f"containerspec.{label}.run", extra={"cmd": safe_cmd})
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    rc, stdout, stderr = await communicate_and_check(proc, cmd=cmd, label=label, check=True)
    logger.info(f"containerspec.{label}.complete")
    return rc, stdout, stderr
