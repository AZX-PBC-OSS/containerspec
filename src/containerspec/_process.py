"""Shared subprocess lifecycle, bounded shielded waits, and output redaction."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, overload

import tors

from containerspec.validation import neutralize_lone_surrogates

logger = logging.getLogger("containerspec")

# How long a child gets to honour SIGTERM before teardown escalates to SIGKILL.
TERMINATE_GRACE_SECONDS: float = 5.0
MAX_CAPTURED_OUTPUT_BYTES: Final[int] = 1_048_576
_STREAM_READ_CHUNK_BYTES: Final[int] = 65536
_OUTPUT_TRUNCATED_PREFIX_STR: Final[str] = "... (output truncated)\n"
_OUTPUT_TRUNCATED_PREFIX: Final[bytes] = _OUTPUT_TRUNCATED_PREFIX_STR.encode("utf-8")

_SPEC_LABEL_PREFIX = "containerspec.image_spec="
_SPEC_LABEL_FLAG_PREFIX = "--label=containerspec.image_spec="
_REDACTED_PLACEHOLDER_RE = re.compile(r"^<redacted sha256:[0-9a-f]{12} len=\d+>$")

# ``tors`` refuses to materialize an expanded ``replace_many`` output above
# 32 MiB, so the whole-text fast path is capped by a worst-case expansion bound.
_REPLACE_MANY_OUTPUT_CEILING_BYTES: Final[int] = 32 * 1024 * 1024
# Splice-based redaction window: bounds the match buffer of one ``find_iter`` pass.
_REDACTION_WINDOW_CHARS: Final[int] = 1 << 20


class TimerHandle(Protocol):
    """Cancellable handle returned by :meth:`Clock.call_at`."""

    def cancel(self) -> object: ...


class Clock(Protocol):
    """Monotonic clock and timer seam for bounded waits and elapsed-time measurement."""

    def now(self) -> float: ...
    def call_at(self, when: float, callback: Callable[[], object]) -> TimerHandle: ...


class _SystemClock:
    """Default clock backed by the running event loop (or ``time.monotonic`` in sync code)."""

    def now(self) -> float:
        try:
            return asyncio.get_running_loop().time()
        except RuntimeError:
            return time.monotonic()

    def call_at(self, when: float, callback: Callable[[], object]) -> TimerHandle:
        return asyncio.get_running_loop().call_at(when, callback)


_SYSTEM_CLOCK: Final[_SystemClock] = _SystemClock()
_clock: ContextVar[Clock | None] = ContextVar("containerspec_clock", default=None)


def current_clock() -> Clock:
    """Return the active clock for deadlines, timers, and elapsed-time measurement."""
    return _clock.get() or _SYSTEM_CLOCK


@contextlib.contextmanager
def bind_clock(clock: Clock) -> Generator[None]:
    """Bind a clock to the active execution context."""
    token = _clock.set(clock)
    try:
        yield
    finally:
        _clock.reset(token)


@dataclass(frozen=True, slots=True, kw_only=True)
class _OutputRedactor:
    """Build-scoped literal replacement rules, compiled once per binding.

    ``tors.CompiledPatterns`` builds its automaton once here, and
    ``whole_text_limit`` is the largest input whose worst-case output stays under
    the library's 32 MiB ``replace_many`` ceiling.
    """

    patterns: tors.CompiledPatterns
    pattern_names: tuple[str, ...]
    replacements: dict[str, str]
    max_key_len: int
    whole_text_limit: int


_output_redactor: ContextVar[_OutputRedactor | None] = ContextVar(
    "containerspec_output_redactor", default=None
)

abandoned_tasks: set[asyncio.Task[Any]] = set()


@contextlib.contextmanager
def bind_output_redaction(replacements: Mapping[str, str]) -> Generator[None]:
    """Bind build-scoped literal replacement rules to the active async context."""
    filtered: dict[str, str] = {}
    for key, value in replacements.items():
        if not key:
            continue
        # ``tors.CompiledPatterns`` requires strict UTF-8, while POSIX
        # ``surrogateescape`` decoding can leave lone surrogates in ENV/ARG names
        # and values. Normalize rules exactly as buffered text is normalized so
        # such a value still matches instead of raising. Two raw keys that differ
        # only in their surrogates collapse to one rule; the later one wins.
        filtered[neutralize_lone_surrogates(key)] = neutralize_lone_surrogates(value)
    state: _OutputRedactor | None = None
    if filtered:
        pattern_names = tuple(filtered)
        # A match consumes at least one character and emits at most
        # ``max_replacement_bytes``, and untouched text costs at most four UTF-8
        # bytes per code point, so this input length bounds the output size.
        max_replacement_bytes = max(len(value.encode("utf-8")) for value in filtered.values())
        state = _OutputRedactor(
            patterns=tors.CompiledPatterns(list(pattern_names)),
            pattern_names=pattern_names,
            replacements=filtered,
            max_key_len=max(len(key) for key in pattern_names),
            whole_text_limit=_REPLACE_MANY_OUTPUT_CEILING_BYTES // (4 + max_replacement_bytes),
        )
    token = _output_redactor.set(state)
    try:
        yield
    finally:
        _output_redactor.reset(token)


class RedactedText(str):
    """Text that has already passed through :func:`redact_text`.

    Redaction is a single-pass literal substitution, so a second pass can rewrite
    text the first pass produced when one rule's replacement contains another
    rule's key (``ENV PASSWORD=redacted`` also redacts the bare value
    ``redacted``). Marking redacted output lets consumers avoid a second pass,
    while raw text handed to :class:`BuildError` is still redacted exactly once.
    """


def _commit_redactions(buf: str, redactor: _OutputRedactor, *, holdback: int) -> tuple[str, str]:
    """Redact the prefix of ``buf`` that later input can no longer extend.

    ``holdback`` trailing characters stay uncommitted because a key starting
    inside the prefix can extend at most ``max_key_len - 1`` characters past its
    start. Returns the redacted prefix and the uncommitted remainder.
    """
    if not buf.isascii():
        buf = neutralize_lone_surrogates(buf)
    safe_end = len(buf) - holdback
    if safe_end <= 0:
        return "", buf
    out: list[str] = []
    pos = 0
    for start, end, pattern_index in redactor.patterns.find_iter(buf):
        if start >= safe_end:
            break
        if start > pos:
            out.append(buf[pos:start])
        out.append(redactor.replacements[redactor.pattern_names[pattern_index]])
        pos = end
    if pos < safe_end:
        out.append(buf[pos:safe_end])
        pos = safe_end
    return "".join(out), buf[pos:]


def _redact_in_windows(text: str, redactor: _OutputRedactor) -> Generator[str]:
    """Redact ``text`` window by window while bounding each match-search buffer.

    Each window is spliced from its own matches, holding back the streaming
    overlap so a key split by a window edge still matches whole.
    """
    pending = ""
    for offset in range(0, len(text), _REDACTION_WINDOW_CHARS):
        pending += text[offset : offset + _REDACTION_WINDOW_CHARS]
        committed, pending = _commit_redactions(
            pending, redactor, holdback=redactor.max_key_len - 1
        )
        if committed:
            yield committed
    committed, _ = _commit_redactions(pending, redactor, holdback=0)
    if committed:
        yield committed


def redact_text(text: str) -> str:
    """Apply active build-scoped output redaction rules in a single pass.

    Text marked :class:`RedactedText` is returned unchanged so callers can pass
    already-redacted output through without transforming it a second time. Inputs
    too large for one redaction are spliced window by window, avoiding
    ``tors.replace_many``'s single-call ceiling with the same leftmost-longest
    semantics.
    """
    if isinstance(text, RedactedText):
        return text
    state = _output_redactor.get()
    if state is None or not text:
        return text
    if len(text) <= state.whole_text_limit:
        return RedactedText(state.patterns.replace_many(text, state.replacements))
    return RedactedText("".join(_redact_in_windows(text, state)))


class BoundedRedactingTail:
    """Incrementally redact text and retain at most a bounded trailing character window.

    Applies active build-scoped output redaction before any eviction or final
    truncation, holding back at most ``max_key_len - 1`` trailing characters
    until subsequent input (or ``finish()``) rules out a split match. Because
    raw unredacted characters never enter the bounded tail buffer, a secret
    spanning a read chunk boundary or an eviction/truncation cut cannot leak a
    surviving suffix.
    """

    def __init__(
        self,
        *,
        max_size: int,
        truncated_prefix: str = _OUTPUT_TRUNCATED_PREFIX_STR,
    ) -> None:
        self._limit = max(0, max_size)
        self._truncated_prefix = truncated_prefix
        self._redactor = _output_redactor.get()
        self._pending: str = ""
        self._chunks: deque[str] = deque()
        self._buffered = 0
        self._truncated = False
        self._has_input = False

    @property
    def has_input(self) -> bool:
        return self._has_input

    def _ends_with_newline(self) -> bool:
        if self._pending:
            return self._pending.endswith("\n")
        if self._chunks:
            return self._chunks[-1].endswith("\n")
        return False

    def _append_redacted(self, chunk: str) -> None:
        if not chunk:
            return
        if self._limit == 0:
            self._truncated = True
            return
        chunk_len = len(chunk)
        if chunk_len > self._limit:
            self._chunks.clear()
            self._truncated = True
            trimmed = chunk[-self._limit :]
            self._chunks.append(trimmed)
            self._buffered = len(trimmed)
            return
        self._chunks.append(chunk)
        self._buffered += chunk_len
        if self._buffered > self._limit:
            self._truncated = True
            overflow = self._buffered - self._limit
            while overflow > 0 and self._chunks:
                head = self._chunks[0]
                if len(head) <= overflow:
                    self._chunks.popleft()
                    overflow -= len(head)
                    self._buffered -= len(head)
                else:
                    self._chunks[0] = head[overflow:]
                    self._buffered -= overflow
                    overflow = 0

    def feed(self, text: str, *, ensure_newline: bool = False) -> None:
        """Ingest a text chunk, redacting safe prefixes before buffering."""
        if not text:
            return
        if ensure_newline and self._has_input and not self._ends_with_newline():
            text = "\n" + text
        self._has_input = True
        if self._limit == 0:
            self._truncated = True
            return
        redactor = self._redactor
        if redactor is None:
            self._append_redacted(text)
            return
        committed, self._pending = _commit_redactions(
            self._pending + text, redactor, holdback=redactor.max_key_len - 1
        )
        self._append_redacted(committed)

    def finish(self) -> str:
        """Flush any pending overlap through redaction and return the bounded tail.

        The result is marked :class:`RedactedText` only when an output redactor
        was active at construction; otherwise a plain ``str`` is returned so
        unredacted text is never marked as redacted.
        """
        if self._pending:
            pending = self._pending
            self._pending = ""
            if self._redactor is not None:
                pending, _ = _commit_redactions(pending, self._redactor, holdback=0)
            self._append_redacted(pending)
        if self._limit == 0:
            return ""
        data = "".join(self._chunks)
        if not self._truncated:
            result = data
        else:
            prefix = self._truncated_prefix
            if len(prefix) >= self._limit:
                result = prefix[: self._limit]
            else:
                tail_budget = self._limit - len(prefix)
                result = prefix + data[-tail_budget:]
        return RedactedText(result) if self._redactor is not None else result


def redact_error(exc: BaseException) -> str:
    """Format ``exc`` for logging with active output redaction applied at most once.

    ``BuildError`` redacts its reason, command, and stderr at construction when
    a redactor is active, so rebuilding part by part preserves ``RedactedText``
    markers without double-redacting while still redacting a ``BuildError``
    created before a redaction context was entered.
    """
    if not isinstance(exc, BuildError):
        return redact_text(str(exc))
    parts = [redact_text(exc.reason)]
    if exc.cmd:
        parts.append(f"Command: {' '.join(redact_text(arg) for arg in exc.cmd)}")
    if exc.stderr:
        parts.append(f"stderr:\n{redact_text(exc.stderr)}")
    composed = "\n".join(parts)
    return RedactedText(composed) if _output_redactor.get() is not None else composed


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
            logger.warning(event, extra={**extra, "error": redact_error(exc)})

    abandoned_tasks.add(task)
    task.add_done_callback(_on_done)


def _redact_spec_label_value(raw_value: str) -> str:
    if _REDACTED_PLACEHOLDER_RE.fullmatch(raw_value):
        return raw_value
    raw_bytes = raw_value.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return f"<redacted sha256:{digest} len={len(raw_bytes)}>"


def redact_cmd(cmd: Sequence[str]) -> list[str]:
    """Return a copy of ``cmd`` with label payloads and active output rules redacted.

    The canonical spec JSON includes ``ENV`` values and ``ARG`` defaults, so
    emitting it verbatim in INFO logs or exception messages risks leaking
    credentials and producing oversized log records. Other arguments pass
    through the active output redactor as well, so credentials in command flags
    cannot bypass the build's redaction boundary.
    """
    redacted: list[str] = []
    # Substituted label arguments are already safe; preserve that marker so a
    # later output-redaction pass cannot rewrite ``<redacted sha256:...>``.
    redact_next_label = False
    for arg in cmd:
        if redact_next_label:
            redact_next_label = False
            if arg.startswith(_SPEC_LABEL_PREFIX):
                payload = arg[len(_SPEC_LABEL_PREFIX) :]
                redacted.append(
                    RedactedText(f"{_SPEC_LABEL_PREFIX}{_redact_spec_label_value(payload)}")
                )
            else:
                redacted.append(arg)
            continue

        if arg == "--label":
            redact_next_label = True
            redacted.append(arg)
        elif arg.startswith(_SPEC_LABEL_FLAG_PREFIX):
            payload = arg[len(_SPEC_LABEL_FLAG_PREFIX) :]
            redacted.append(
                RedactedText(f"{_SPEC_LABEL_FLAG_PREFIX}{_redact_spec_label_value(payload)}")
            )
        else:
            redacted.append(arg)
    return [redact_text(arg) for arg in redacted]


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
    timeout: float | None = None,  # noqa: ASYNC109 -- Clock-backed bounded wait primitive; asyncio.timeout cannot absorb caller cancellation
) -> tuple[bool, bool]:
    """Wait for ``task`` without letting caller cancellation interrupt it.

    Returns ``(completed, was_cancelled)``. When ``timeout`` is given and
    elapses on the active :class:`Clock` before ``task`` completes, returns
    ``(False, was_cancelled)`` without cancelling ``task`` — callers choose
    whether to cancel, escalate, or hand ``task`` off to background tracking.
    """
    if timeout is not None and timeout <= 0:
        return task.done(), False
    if task.done():
        return True, False

    was_cancelled = False
    if timeout is None:
        while not task.done():
            try:
                await asyncio.wait({task}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                was_cancelled = True
        return True, was_cancelled

    clock = current_clock()
    timed_out_fut: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    def _on_timeout() -> None:
        if not timed_out_fut.done():
            timed_out_fut.set_result(None)

    timer = clock.call_at(clock.now() + timeout, _on_timeout)
    try:
        while not task.done():
            if timed_out_fut.done():
                return False, was_cancelled
            try:
                await asyncio.wait(
                    {task, timed_out_fut},
                    return_when=asyncio.FIRST_COMPLETED,
                )
            except asyncio.CancelledError:
                was_cancelled = True
        return True, was_cancelled
    finally:
        timer.cancel()


async def run_bounded_cleanup(
    coro: Coroutine[Any, Any, Any],
    *,
    timeout: float,  # noqa: ASYNC109 -- Clock-backed bounded teardown primitive; asyncio.timeout cannot absorb caller cancellation
    label: str = "cleanup",
) -> tuple[bool, bool, Exception | None]:
    """Run a teardown coroutine within ``timeout``, absorbing caller cancellation.

    If ``timeout`` expires before completion, cancels the teardown task and
    waits up to ``2 * TERMINATE_GRACE_SECONDS + 1.0`` for it to finish reaping
    its subprocess. If it still has not settled, logs
    ``containerspec.cleanup.reap_slow``, tracks the abandoned task, and returns
    so the caller is never hung indefinitely.

    Returns ``(timed_out, was_cancelled, error)``. Non-``Exception``
    ``BaseException`` failures (e.g. ``KeyboardInterrupt``) are re-raised.
    """
    task = asyncio.create_task(coro)
    completed, was_cancelled = await wait_absorbing_cancel(task, timeout=timeout)
    timed_out = not completed

    if timed_out and not task.done():
        reap_timeout = 2 * TERMINATE_GRACE_SECONDS + 1.0
        task.cancel()
        reaped, cancelled_during_reap = await wait_absorbing_cancel(task, timeout=reap_timeout)
        was_cancelled = was_cancelled or cancelled_during_reap
        if not reaped:
            logger.warning(
                "containerspec.cleanup.reap_slow",
                extra={"label": label, "reap_timeout_seconds": reap_timeout},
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


async def run_cleanup_command(
    cmd: list[str],
    *,
    label: str,
    timeout: float,  # noqa: ASYNC109 -- delegates to Clock-backed run_bounded_cleanup
    ignore_stderr_markers: tuple[str, ...] = (),
    log_extra: Mapping[str, Any] | None = None,
) -> tuple[bool, bool, Exception | None]:
    """Run a teardown subprocess within ``timeout``, absorbing caller cancellation.

    Errors whose ``BuildError.stderr`` matches any entry in
    ``ignore_stderr_markers`` (case-insensitively) are treated as benign and
    suppressed. Unexpected errors and timeouts are logged once at ``WARNING``
    with redacted command and error details. Returns ``(timed_out,
    was_cancelled, error)``.
    """
    timed_out, was_cancelled, raw_err = await run_bounded_cleanup(
        run_command(cmd, label=label),
        timeout=timeout,
        label=label,
    )
    err: Exception | None = (
        BuildError(f"{label} timed out after {timeout:g}s", cmd=cmd) if timed_out else raw_err
    )
    if (
        not timed_out
        and ignore_stderr_markers
        and isinstance(err, BuildError)
        and err.stderr is not None
        and any(marker in err.stderr.lower() for marker in ignore_stderr_markers)
    ):
        return False, was_cancelled, None
    if err is not None:
        event = (
            f"containerspec.{label.split('.', 1)[0]}.cleanup_failed"
            if "." in label
            else "containerspec.cleanup.failed"
        )
        extra: dict[str, Any] = {
            "label": label,
            "cmd": redact_cmd(cmd),
            "error": redact_error(err),
        }
        if log_extra:
            extra.update(log_extra)
        logger.warning(event, extra=extra)
    return timed_out, was_cancelled, err


async def terminate_process(
    proc: asyncio.subprocess.Process,
    *,
    label: str = "process",
) -> None:
    """Stop a child process and reap it, escalating to ``kill`` after a grace period.

    Cancellation and failure paths own a child the event loop will never wait on
    again; without this a cancelled build leaves ``buildx``/``buildah``/``mke2fs``/
    ``tar``/``docker run`` running after the caller has gone.
    """
    waiter = asyncio.create_task(proc.wait())
    was_cancelled = False

    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    exited, cancelled = await wait_absorbing_cancel(waiter, timeout=TERMINATE_GRACE_SECONDS)
    was_cancelled = was_cancelled or cancelled
    if not exited:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        exited, cancelled = await wait_absorbing_cancel(waiter, timeout=TERMINATE_GRACE_SECONDS)
        was_cancelled = was_cancelled or cancelled
        if not exited:
            # The child may be stuck in the kernel; do not also leak our waiter.
            waiter.cancel()
            _, cancelled = await wait_absorbing_cancel(waiter)
            was_cancelled = was_cancelled or cancelled
            logger.warning(
                "containerspec.process.reap_failed",
                extra={
                    "pid": proc.pid,
                    "grace_seconds": TERMINATE_GRACE_SECONDS,
                    "label": label,
                },
            )
    if exited:
        waiter.result()
    if was_cancelled:
        raise asyncio.CancelledError


@overload
async def _read_stream_tail(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int,
    redact: Literal[True] = ...,
) -> str: ...


@overload
async def _read_stream_tail(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int,
    redact: Literal[False],
) -> bytes: ...


async def _read_stream_tail(
    stream: asyncio.StreamReader | None,
    *,
    max_bytes: int,
    redact: bool = True,
) -> str | bytes:
    """Drain ``stream`` to EOF, keeping at most the trailing ``max_bytes`` bytes.

    When ``redact`` is True (stderr), decodes incrementally, applies active
    output redaction before bounding so secrets spanning chunk or truncation
    boundaries cannot leak suffixes, and returns ``str`` (marked
    :class:`RedactedText` only when a redactor was active). When False
    (stdout), preserves raw ``bytes`` so machine-parsed subprocess output is
    never altered by redaction rules.
    """
    if stream is None:
        return "" if redact else b""
    limit = max(0, max_bytes)
    if redact:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        tail = BoundedRedactingTail(
            max_size=limit,
            truncated_prefix=_OUTPUT_TRUNCATED_PREFIX_STR,
        )
        while chunk := await stream.read(_STREAM_READ_CHUNK_BYTES):
            decoded = decoder.decode(chunk, final=False)
            if decoded:
                tail.feed(decoded)
        final_text = decoder.decode(b"", final=True)
        if final_text:
            tail.feed(final_text)
        text = tail.finish()
        if limit > 0 and not text.isascii() and len(text.encode("utf-8")) > limit:
            body = text.removeprefix(_OUTPUT_TRUNCATED_PREFIX_STR)
            if len(_OUTPUT_TRUNCATED_PREFIX) >= limit:
                trimmed = _OUTPUT_TRUNCATED_PREFIX[:limit].decode("utf-8", errors="ignore")
            else:
                budget = limit - len(_OUTPUT_TRUNCATED_PREFIX)
                used = 0
                cut = len(body)
                while cut > 0:
                    ch_bytes = len(body[cut - 1].encode("utf-8"))
                    if used + ch_bytes > budget:
                        break
                    used += ch_bytes
                    cut -= 1
                trimmed = _OUTPUT_TRUNCATED_PREFIX_STR + body[cut:]
            return RedactedText(trimmed) if isinstance(text, RedactedText) else trimmed
        return text

    buf = bytearray()
    truncated = False
    while chunk := await stream.read(_STREAM_READ_CHUNK_BYTES):
        if limit == 0:
            truncated = True
            continue
        if len(chunk) >= limit:
            if buf or len(chunk) > limit:
                truncated = True
            buf = bytearray(chunk[-limit:])
            continue
        buf.extend(chunk)
        if len(buf) > limit:
            truncated = True
            del buf[: len(buf) - limit]

    if limit == 0:
        return b""
    if not truncated:
        return bytes(buf)
    prefix = _OUTPUT_TRUNCATED_PREFIX
    if len(prefix) >= limit:
        return prefix[:limit]
    tail_budget = limit - len(prefix)
    return prefix + bytes(buf[-tail_budget:])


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
    interruption, applies active output redaction while draining stderr before
    bounding, logs ``containerspec.{label}.failed`` at ``DEBUG`` on non-zero
    exit, and raises ``BuildError`` when ``check`` is True.
    """
    stdout_task = asyncio.create_task(
        _read_stream_tail(proc.stdout, max_bytes=max_output_bytes, redact=False)
    )
    stderr_task = asyncio.create_task(
        _read_stream_tail(proc.stderr, max_bytes=max_output_bytes, redact=True)
    )
    wait_task = asyncio.create_task(proc.wait())
    tasks: tuple[asyncio.Task[Any], ...] = (stdout_task, stderr_task, wait_task)
    try:
        stdout, stderr_text, _ = await asyncio.gather(stdout_task, stderr_task, wait_task)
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
    if rc == 0:
        return rc, stdout, stderr_text.encode("utf-8")
    err: str = stderr_text if stderr_text else "(no stderr)"
    if rc is None:
        raise BuildError(
            f"{label} exited without a return code",
            cmd=list(cmd),
            stderr=err,
        )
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
    return rc, stdout, stderr_text.encode("utf-8")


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
