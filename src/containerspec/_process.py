"""Shared subprocess lifecycle, bounded shielded waits, and output redaction."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import logging
import re
from collections import deque
from collections.abc import Coroutine, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal

import tors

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

# ``tors`` refuses to materialize a ``replace_many`` output above 32 MiB, so the
# whole-text fast path is capped by a worst-case expansion bound instead.
_REPLACE_MANY_OUTPUT_CEILING_BYTES: Final[int] = 32 * 1024 * 1024
# Splice-based redaction window: bounds the match buffer of one ``find_iter`` pass.
_REDACTION_WINDOW_CHARS: Final[int] = 1 << 20
_LONE_SURROGATE_TRANSLATION: Final[dict[int, str]] = dict.fromkeys(range(0xD800, 0xE000), "\ufffd")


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
        filtered[_neutralize_lone_surrogates(key)] = _neutralize_lone_surrogates(value)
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


def _neutralize_lone_surrogates(text: str) -> str:
    """Replace each lone surrogate with ``U+FFFD``, as ``tors.replace_many`` does.

    ``tors.find``/``find_iter`` require strict UTF-8 text while
    ``replace_many`` neutralizes lone surrogates one-for-one, so the splice paths
    normalize the buffer up front to keep both application paths consistent.
    """
    return text.translate(_LONE_SURROGATE_TRANSLATION)


def _commit_redactions(buf: str, redactor: _OutputRedactor, *, holdback: int) -> tuple[str, str]:
    """Redact the prefix of ``buf`` that later input can no longer extend.

    ``holdback`` trailing characters stay uncommitted because a key starting
    inside the prefix can extend at most ``max_key_len - 1`` characters past its
    start. Returns the redacted prefix and the uncommitted remainder.
    """
    if not buf.isascii():
        buf = _neutralize_lone_surrogates(buf)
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


def _trim_utf8_tail(data: bytes, max_bytes: int) -> bytes:
    """Keep at most the trailing ``max_bytes`` of valid UTF-8 without splitting a codepoint."""
    if max_bytes <= 0:
        return b""
    if len(data) <= max_bytes:
        return data
    start = len(data) - max_bytes
    while start < len(data) and (data[start] & 0xC0) == 0x80:
        start += 1
    return data[start:]


def _trim_utf8_prefix(data: bytes, max_bytes: int) -> bytes:
    """Keep at most the leading ``max_bytes`` of valid UTF-8 without splitting a codepoint."""
    if max_bytes <= 0:
        return b""
    if len(data) <= max_bytes:
        return data
    end = max_bytes
    while end > 0 and (data[end] & 0xC0) == 0x80:
        end -= 1
    return data[:end]


class BoundedRedactingTail:
    """Incrementally redact text and retain at most a bounded trailing window.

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
        unit: Literal["chars", "utf8_bytes"] = "chars",
        truncated_prefix: str = _OUTPUT_TRUNCATED_PREFIX_STR,
    ) -> None:
        self._limit = max(0, max_size)
        self._unit: Literal["chars", "utf8_bytes"] = unit
        self._truncated_prefix = truncated_prefix
        self._redactor = _output_redactor.get()
        self._pending: str = ""
        self._chunks: deque[str] = deque()
        self._chunk_sizes: deque[int] = deque()
        self._buffered = 0
        self._truncated = False
        self._has_input = False

    @property
    def has_input(self) -> bool:
        return self._has_input

    def _measure(self, text: str) -> int:
        if self._unit == "chars":
            return len(text)
        return len(text.encode("utf-8"))

    def _trim_tail(self, text: str, max_units: int) -> tuple[str, int]:
        if max_units <= 0 or not text:
            return "", 0
        if self._unit == "chars":
            trimmed = text[-max_units:]
            return trimmed, len(trimmed)
        trimmed_bytes = _trim_utf8_tail(text.encode("utf-8"), max_units)
        return trimmed_bytes.decode("utf-8"), len(trimmed_bytes)

    def _trim_prefix(self, text: str, max_units: int) -> str:
        if max_units <= 0 or not text:
            return ""
        if self._unit == "chars":
            return text[:max_units]
        return _trim_utf8_prefix(text.encode("utf-8"), max_units).decode("utf-8")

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
        chunk_size = self._measure(chunk)
        if chunk_size > self._limit:
            self._chunks.clear()
            self._chunk_sizes.clear()
            self._truncated = True
            trimmed, trimmed_size = self._trim_tail(chunk, self._limit)
            if trimmed:
                self._chunks.append(trimmed)
                self._chunk_sizes.append(trimmed_size)
            self._buffered = trimmed_size
            return
        self._chunks.append(chunk)
        self._chunk_sizes.append(chunk_size)
        self._buffered += chunk_size
        if self._buffered > self._limit:
            self._truncated = True
            overflow = self._buffered - self._limit
            while overflow > 0 and self._chunks:
                head = self._chunks[0]
                head_size = self._chunk_sizes[0]
                if head_size <= overflow:
                    self._chunks.popleft()
                    self._chunk_sizes.popleft()
                    overflow -= head_size
                    self._buffered -= head_size
                else:
                    keep = head_size - overflow
                    trimmed, new_size = self._trim_tail(head, keep)
                    if trimmed:
                        self._chunks[0] = trimmed
                        self._chunk_sizes[0] = new_size
                    else:
                        self._chunks.popleft()
                        self._chunk_sizes.popleft()
                    self._buffered -= head_size - new_size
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

        The result is marked :class:`RedactedText`: redaction already ran while the
        text was captured, before any truncation cut.
        """
        if self._pending:
            pending = self._pending
            self._pending = ""
            redactor = self._redactor
            if redactor is not None:
                pending, _ = _commit_redactions(pending, redactor, holdback=0)
            self._append_redacted(pending)
        if self._limit == 0:
            return ""
        data = "".join(self._chunks)
        if not self._truncated:
            return RedactedText(data)
        prefix = self._truncated_prefix
        prefix_size = self._measure(prefix)
        if prefix_size >= self._limit:
            return RedactedText(self._trim_prefix(prefix, self._limit))
        tail_budget = self._limit - prefix_size
        tail, _ = self._trim_tail(data, tail_budget)
        return RedactedText(prefix + tail)


def _abandoned_error_text(exc: BaseException) -> str:
    """Compose the ``error`` written when an abandoned task fails.

    ``BuildError`` redacts its message, command, and stderr at construction, so
    those details are rebuilt here part by part rather than taken from ``str(exc)``:
    a ``BuildError`` built outside an active redaction context is then redacted
    exactly once, and marking the composition ``RedactedText`` keeps a consumer's
    later pass from rewriting an existing ``<redacted>`` marker.
    """
    if not isinstance(exc, BuildError):
        return redact_text(str(exc))
    parts = [redact_text(exc.reason)]
    if exc.cmd:
        parts.append(f"Command: {' '.join(redact_text(arg) for arg in exc.cmd)}")
    if exc.stderr:
        parts.append(f"stderr:\n{redact_text(exc.stderr)}")
    return RedactedText("\n".join(parts))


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
            logger.warning(event, extra={**extra, "error": _abandoned_error_text(exc)})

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
    redact: bool = True,
) -> bytes:
    """Drain ``stream`` to EOF, keeping at most the trailing ``max_bytes`` bytes.

    When ``redact`` is True (stderr), decodes incrementally and applies active
    output redaction before bounding so secrets spanning chunk or truncation
    boundaries cannot leak suffixes. When False (stdout), preserves raw bytes
    so machine-parsed subprocess output (such as Buildah container IDs and
    mountpoints) is never altered by redaction rules.
    """
    if stream is None:
        return b""
    limit = max(0, max_bytes)
    if redact:
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        tail = BoundedRedactingTail(
            max_size=limit,
            unit="utf8_bytes",
            truncated_prefix=_OUTPUT_TRUNCATED_PREFIX_STR,
        )
        while True:
            chunk = await stream.read(_STREAM_READ_CHUNK_BYTES)
            if not chunk:
                break
            decoded = decoder.decode(chunk, final=False)
            if decoded:
                tail.feed(decoded)
        final_text = decoder.decode(b"", final=True)
        if final_text:
            tail.feed(final_text)
        return tail.finish().encode("utf-8")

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
    if rc == 0:
        return rc, stdout, stderr
    # stderr was redacted while ``_read_stream_tail`` drained it; mark the decoded
    # text so ``BuildError`` does not run a second substitution pass over it.
    err: str = RedactedText(stderr.decode(errors="replace")) if stderr else "(no stderr)"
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
