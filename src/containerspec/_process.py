"""Shared subprocess lifecycle, bounded shielded waits, and output redaction."""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import csv
import hashlib
import io
import logging
import os
import re
import signal
import time
from collections import deque
from collections.abc import Callable, Coroutine, Generator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Final, Literal, Protocol, overload
from urllib.parse import parse_qsl, unquote, urlsplit, urlunsplit

import tors

from containerspec.validation import (
    SPEC_LABEL,
    neutralize_lone_surrogates,
    parse_buildx_csv_fields,
)

logger = logging.getLogger("containerspec")

# How long a child gets to honour SIGTERM before teardown escalates to SIGKILL.
TERMINATE_GRACE_SECONDS: float = 5.0
# How often teardown re-probes a process group for surviving descendants.
_GROUP_POLL_SECONDS: Final[float] = 0.05
MAX_CAPTURED_OUTPUT_BYTES: Final[int] = 1_048_576
_STREAM_READ_CHUNK_BYTES: Final[int] = 65536
_OUTPUT_TRUNCATED_PREFIX_STR: Final[str] = "... (output truncated)\n"
_OUTPUT_TRUNCATED_PREFIX: Final[bytes] = _OUTPUT_TRUNCATED_PREFIX_STR.encode("utf-8")

_SPEC_LABEL_PREFIX = f"{SPEC_LABEL}="
_REDACTED_PLACEHOLDER_RE = re.compile(r"^<redacted sha256:[0-9a-f]{12} len=\d+>$")

# Credential markers matched as ASCII case-insensitive substrings of an ENV, ARG,
# LABEL, build-arg, or cache-option name, so compound spellings such as
# ``PGPASSWORD``, ``SSL_CERTIFICATE``, and ``CREDS`` keep their short values
# redacted. Shared with ``_build`` so output redaction and argv redaction agree
# on what counts as sensitive.
SENSITIVE_KEY_MATCHER: Final[tors.CompiledKeyMatcher] = tors.CompiledKeyMatcher(
    [
        "secret",
        "token",
        "key",
        "pass",
        "pwd",
        "cred",
        "auth",
        "private",
        "cert",
        "dsn",
        "cookie",
    ],
    match_mode="substring",
    case_insensitive=True,
)
# A bare value this long is redacted even under an innocent-looking key name.
BARE_REDACTION_MIN_LENGTH: Final[int] = 16
# Standard OCI metadata keys whose names happen to contain a credential marker
# (``org.opencontainers.image.authors`` contains ``auth``) and must never be
# scrubbed from build diagnostics.
NON_SENSITIVE_LABEL_KEYS: Final[frozenset[str]] = frozenset({"org.opencontainers.image.authors"})
# Buildx flags whose value is one CSV option record. All of them can carry
# credential-shaped attributes or credential-bearing URLs, so argv redaction
# treats them identically.
_BUILDX_CSV_FLAGS: Final[tuple[str, ...]] = (
    "--cache-from",
    "--cache-to",
    "--output",
    "--provenance",
    "--sbom",
)
_BUILDX_CSV_FLAG_PREFIXES: Final[tuple[str, ...]] = tuple(f"{flag}=" for flag in _BUILDX_CSV_FLAGS)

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
        parts.append(f"Command: {' '.join(redact_cmd(exc.cmd))}")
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


def observe_abandoned_task(
    task: asyncio.Task[Any],
    exc: BaseException,
    *,
    event: str,
    extra: Mapping[str, Any],
) -> bool:
    """Observe a shielded worker whose result ``exc`` interrupted delivery of.

    Returns whether ``task`` is now handed off to background tracking, i.e.
    whether it is still running and its own cleanup owns whatever resource it
    holds. A worker that settled in the same turn as ``exc`` leaves cleanup with
    the caller, but a failure different from ``exc`` is still logged: retrieving
    its exception here is the only chance to surface it, and skipping the log
    would drop the diagnostic entirely.
    """
    if task.cancelled():
        return False
    if not task.done():
        track_abandoned_task(task, event=event, extra=dict(extra))
        return True
    task_exc = task.exception()
    if task_exc is not None and task_exc is not exc:
        logger.warning(event, extra={**extra, "error": redact_error(task_exc)})
    return False


def _redact_spec_label_value(raw_value: str) -> str:
    if _REDACTED_PLACEHOLDER_RE.fullmatch(raw_value):
        return raw_value
    raw_bytes = raw_value.encode("utf-8")
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    return f"<redacted sha256:{digest} len={len(raw_bytes)}>"


def _redact_build_arg_value(value: str) -> str:
    """Mask the value half of a ``KEY=VALUE`` build-arg token.

    An empty value stays verbatim: ``--build-arg KEY=`` carries no secret and
    keeps its diagnostic meaning (it overrides an ``ARG`` default with nothing).
    A token without ``=`` is left alone because ``--build-arg KEY`` reads the
    value from the child environment and carries none in argv.
    """
    key, separator, raw = value.partition("=")
    if not separator or not raw:
        return value
    return f"{key}=<redacted>"


def _redact_label_arg(value: str) -> tuple[str, bool]:
    """Redact one ``--label`` payload, returning ``(redacted_value, was_redacted)``.

    Handles both the canonical ``SPEC_LABEL`` JSON payload and sensitive
    ``KEY=VALUE`` runtime labels (excluding ``NON_SENSITIVE_LABEL_KEYS``).
    Empty values stay verbatim because they carry no secret.
    """
    if value.startswith(_SPEC_LABEL_PREFIX):
        payload = value[len(_SPEC_LABEL_PREFIX) :]
        return f"{_SPEC_LABEL_PREFIX}{_redact_spec_label_value(payload)}", True
    key, separator, raw = value.partition("=")
    if (
        separator
        and raw
        and key.lower() not in NON_SENSITIVE_LABEL_KEYS
        and SENSITIVE_KEY_MATCHER.is_sensitive(key)
    ):
        return f"{key}=<redacted>", True
    return value, False


def _redact_url_value(value: str, *, apply_active: bool) -> str:
    """Mask userinfo, query, and fragment on a URL while preserving host/path context.

    Fails closed to ``<redacted>`` when ``value`` cannot be parsed as a URL with
    a scheme. Active output redaction runs only on ``hostport`` and ``path`` so
    it can never rewrite generated ``<redacted>`` placeholders.
    """
    try:
        parsed = urlsplit(value)
    except ValueError:
        return "<redacted>"
    if not parsed.scheme:
        return "<redacted>"
    has_userinfo = "@" in parsed.netloc
    has_query = bool(parsed.query)
    has_fragment = bool(parsed.fragment)
    if not (has_userinfo or has_query or has_fragment):
        return redact_text(value) if apply_active else value
    _, _, hostport = parsed.netloc.rpartition("@")
    safe_hostport = redact_text(hostport) if apply_active else hostport
    safe_path = redact_text(parsed.path) if apply_active else parsed.path
    masked_netloc = f"<redacted>@{safe_hostport}" if has_userinfo else safe_hostport
    masked_query = "<redacted>" if has_query else ""
    masked_fragment = "<redacted>" if has_fragment else ""
    return urlunsplit((parsed.scheme, masked_netloc, safe_path, masked_query, masked_fragment))


def extract_url_redactions(value: str) -> tuple[str, tuple[str, ...]] | None:
    """Return ``(masked_url, secret_substrings)`` for a credential-bearing URL, else ``None``.

    Inspects structural credential carriers (userinfo, query, fragment) via
    ``urllib.parse.urlsplit`` rather than a query-parameter denylist. Malformed
    ``://`` values fail closed to ``("<redacted>", (value,))`` so output
    redaction scrubs the raw value everywhere.
    """
    if "://" not in value:
        return None
    try:
        parsed = urlsplit(value)
    except ValueError:
        return "<redacted>", (value,)
    if not parsed.scheme:
        return "<redacted>", (value,)
    has_userinfo = "@" in parsed.netloc
    has_query = bool(parsed.query)
    has_fragment = bool(parsed.fragment)
    if not (has_userinfo or has_query or has_fragment):
        return None

    _, _, hostport = parsed.netloc.rpartition("@")
    masked_netloc = f"<redacted>@{hostport}" if has_userinfo else hostport
    masked_query = "<redacted>" if has_query else ""
    masked_fragment = "<redacted>" if has_fragment else ""
    masked_url = urlunsplit(
        (parsed.scheme, masked_netloc, parsed.path, masked_query, masked_fragment)
    )

    secrets: list[str] = []

    def _collect(candidate: str) -> None:
        for variant in (candidate, unquote(candidate)):
            if len(variant) >= 4:
                secrets.append(variant)

    if has_userinfo:
        userinfo, _, _ = parsed.netloc.rpartition("@")
        _collect(userinfo)
        username, has_colon, password = userinfo.partition(":")
        if has_colon:
            _collect(username)
            _collect(password)

    if has_query:
        _collect(parsed.query)
        for part in parsed.query.split("&"):
            _, sep, raw_val = part.partition("=")
            if sep and raw_val:
                _collect(raw_val)
        for _, decoded_val in parse_qsl(parsed.query, keep_blank_values=False):
            if len(decoded_val) >= 4:
                secrets.append(decoded_val)

    if has_fragment:
        _collect(parsed.fragment)

    return masked_url, tuple(dict.fromkeys(secrets))


def redact_buildx_csv_value(value: str, *, apply_active: bool) -> str:
    """Mask sensitive option values in one Buildx CSV flag value.

    Applies to ``--cache-from``, ``--cache-to``, ``--output``, ``--provenance``,
    and ``--sbom``, which Buildx parses the same way. Non-sensitive context such
    as ``type``, ``ref``, ``src``, ``dest``, ``scope``, and ``mode`` is preserved
    so operators can debug the build, while non-empty values under
    credential-shaped keys (``token``, ``secret_access_key``, ``password``) and
    credential-bearing URLs (userinfo, query, or fragment) are masked. Retained
    values also pass through active output redaction on the first pass, without
    letting those rules rewrite keys, field structure, or generated placeholders.
    A value that is not one parseable CSV record of ``key=value`` fields is
    masked whole: leaking a credential is worse than losing debug context.
    """
    if value == "<redacted>":
        return value
    if not value or "=" not in value:
        return redact_text(value) if apply_active else value
    parsed_fields = parse_buildx_csv_fields(value)
    if parsed_fields is None:
        return "<redacted>"
    fields: list[str] = []
    for key, option_value in parsed_fields:
        if (option_value and SENSITIVE_KEY_MATCHER.is_sensitive(key)) or (
            option_value == "<redacted>"
        ):
            fields.append(f"{key}=<redacted>")
        elif "://" in option_value:
            fields.append(f"{key}={_redact_url_value(option_value, apply_active=apply_active)}")
        else:
            retained_value = redact_text(option_value) if apply_active else option_value
            fields.append(f"{key}={retained_value}")
    out = io.StringIO()
    csv.writer(out, lineterminator="").writerow(fields)
    return out.getvalue()


def redact_cmd(cmd: Sequence[str]) -> list[str]:
    """Return a copy of ``cmd`` with label payloads and credentials redacted.

    The canonical spec JSON includes ``ENV`` values and ``ARG`` defaults, build
    arguments commonly carry credentials, and Buildx CSV flags (external caches,
    output, and attestations) accept provider tokens, so emitting argv verbatim
    in INFO logs or exception messages risks leaking secrets and producing
    oversized log records. Substitution is stateless and idempotent, and remaining
    arguments pass through the active output redactor so credentials in other
    flags cannot bypass the build's boundary.
    """
    redacted: list[str] = []
    pending: str | None = None
    for arg in cmd:
        if pending == "label":
            pending = None
            masked, was_redacted = _redact_label_arg(arg)
            redacted.append(RedactedText(masked) if was_redacted else arg)
            continue
        if pending == "build-arg":
            pending = None
            masked = _redact_build_arg_value(arg)
            redacted.append(RedactedText(masked) if masked != arg else arg)
            continue
        if pending == "buildx-csv":
            pending = None
            masked = redact_buildx_csv_value(arg, apply_active=not isinstance(arg, RedactedText))
            redacted.append(
                RedactedText(masked)
                if isinstance(arg, RedactedText) or _output_redactor.get() is not None
                else masked
            )
            continue

        if arg == "--label":
            pending = "label"
            redacted.append(arg)
        elif arg.startswith("--label="):
            payload = arg[len("--label=") :]
            masked, was_redacted = _redact_label_arg(payload)
            redacted.append(RedactedText(f"--label={masked}") if was_redacted else arg)
        elif arg == "--build-arg":
            pending = "build-arg"
            redacted.append(arg)
        elif arg.startswith("--build-arg="):
            payload = arg[len("--build-arg=") :]
            masked = _redact_build_arg_value(payload)
            redacted.append(RedactedText(f"--build-arg={masked}") if masked != payload else arg)
        elif arg in _BUILDX_CSV_FLAGS:
            pending = "buildx-csv"
            redacted.append(arg)
        elif arg.startswith(_BUILDX_CSV_FLAG_PREFIXES):
            flag, _, payload = arg.partition("=")
            masked = redact_buildx_csv_value(
                payload, apply_active=not isinstance(arg, RedactedText)
            )
            redacted.append(
                RedactedText(f"{flag}={masked}")
                if isinstance(arg, RedactedText) or _output_redactor.get() is not None
                else f"{flag}={masked}"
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


def _owned_process_group(proc: asyncio.subprocess.Process, *, process_group: bool) -> int | None:
    """Return the POSIX process group to signal, or ``None`` to signal only the child.

    Requires the child to have been started with ``start_new_session=True``, which
    makes it a group leader whose PID is also the PGID; ``os.getpgid`` would race
    with the leader exiting. Exact ``type`` rather than ``isinstance`` because
    autospec ``Process`` doubles claim to be instances while carrying synthetic
    PIDs that are not ours to signal.
    """
    if (
        process_group
        and type(proc) is asyncio.subprocess.Process
        and os.name == "posix"
        and hasattr(os, "killpg")
        and proc.pid > 0
    ):
        return proc.pid
    return None


def _signal_process_group(pgid: int, sig: int) -> bool:
    """Send ``sig`` to every member of ``pgid``; return whether the group was ours to signal.

    ``ProcessLookupError`` means the group is already empty and needs no fallback.
    ``PermissionError`` means the group is not ours to signal, so the caller must
    fall back to the direct child instead.
    """
    try:
        os.killpg(pgid, sig)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    return True


def _group_has_live_members(pgid: int) -> bool:
    """Whether any process remains in ``pgid``.

    A ``PermissionError`` probe reports no members: the group is then not ours to
    inspect or signal either, so waiting on it would only burn the grace window.
    An unreaped zombie descendant also counts, and only init can reap it, so the
    survivor warning this drives is advisory rather than proof of a live process.
    """
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


async def _poll_process_group_exit(pgid: int) -> None:
    """Return once ``pgid`` has no live members."""
    # Process-group liveness is a synchronous kernel probe with no awaitable event
    # source, so polling is the only way to observe it.
    while _group_has_live_members(pgid):  # noqa: ASYNC110
        await asyncio.sleep(_GROUP_POLL_SECONDS)


async def _wait_for_process_group_exit(
    pgid: int,
    *,
    timeout: float,  # noqa: ASYNC109 -- Clock-backed bounded wait primitive; asyncio.timeout cannot absorb caller cancellation
) -> tuple[bool, bool]:
    """Wait up to ``timeout`` on the active clock for ``pgid`` to lose every member.

    Returns ``(emptied, was_cancelled)``. Caller cancellation is absorbed so an
    aborted build still tears its process group down; the caller re-raises it.
    """
    probe = asyncio.create_task(_poll_process_group_exit(pgid))
    emptied, cancelled = await wait_absorbing_cancel(probe, timeout=timeout)
    if not emptied:
        probe.cancel()
        _, cancelled_during_cancel = await wait_absorbing_cancel(probe)
        cancelled = cancelled or cancelled_during_cancel
    return emptied, cancelled


def _log_reap_failed(pid: int, label: str, *, reason: str) -> None:
    """Report a child or descendant teardown that ran out of grace, naming which one."""
    logger.warning(
        "containerspec.process.reap_failed",
        extra={
            "pid": pid,
            "grace_seconds": TERMINATE_GRACE_SECONDS,
            "label": label,
            "reason": reason,
        },
    )


async def terminate_process(
    proc: asyncio.subprocess.Process,
    *,
    label: str = "process",
    process_group: bool = False,
) -> None:
    """Stop a child process and reap it, escalating to ``kill`` after a grace period.

    Cancellation and failure paths own a child the event loop will never wait on
    again; without this a cancelled build leaves ``buildx``/``buildah``/``mke2fs``/
    ``tar``/``docker run`` running after the caller has gone.

    ``process_group`` signals the child's whole POSIX process group rather than
    the child alone, so a wrapper that re-execs a helper spawning its own children
    (rootless ``buildah unshare``) cannot leave those descendants running next to
    teardown. It requires ``start_new_session=True`` at spawn time so that group
    is the child's own and never the caller's. Both phases stay inside one
    ``TERMINATE_GRACE_SECONDS`` window each, so the worst case remains
    ``2 * TERMINATE_GRACE_SECONDS``.
    """
    pgid = _owned_process_group(proc, process_group=process_group)
    waiter = asyncio.create_task(proc.wait())
    was_cancelled = False
    clock = current_clock()

    term_deadline = clock.now() + TERMINATE_GRACE_SECONDS
    if pgid is not None and not _signal_process_group(pgid, signal.SIGTERM):
        pgid = None
    if pgid is None:
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()

    exited, cancelled = await wait_absorbing_cancel(waiter, timeout=TERMINATE_GRACE_SECONDS)
    was_cancelled = was_cancelled or cancelled

    # A leader that honours SIGTERM can still leave descendants behind; they get
    # the rest of this window, never a fresh one.
    group_emptied = True
    if exited and pgid is not None:
        group_emptied, cancelled = await _wait_for_process_group_exit(
            pgid, timeout=term_deadline - clock.now()
        )
        was_cancelled = was_cancelled or cancelled

    if not exited or not group_emptied:
        kill_deadline = clock.now() + TERMINATE_GRACE_SECONDS
        if pgid is not None and not _signal_process_group(pgid, signal.SIGKILL):
            pgid = None
        if not exited:
            if pgid is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
            exited, cancelled = await wait_absorbing_cancel(waiter, timeout=TERMINATE_GRACE_SECONDS)
            was_cancelled = was_cancelled or cancelled
            if not exited:
                # The child may be stuck in the kernel; do not also leak our waiter.
                waiter.cancel()
                _, cancelled = await wait_absorbing_cancel(waiter)
                was_cancelled = was_cancelled or cancelled
                _log_reap_failed(proc.pid, label, reason="leader_stuck")
        if exited and pgid is not None:
            group_emptied, cancelled = await _wait_for_process_group_exit(
                pgid, timeout=kill_deadline - clock.now()
            )
            was_cancelled = was_cancelled or cancelled
            if not group_emptied:
                _log_reap_failed(proc.pid, label, reason="group_survived")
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
    process_group: bool = False,
) -> tuple[int, bytes, bytes]:
    """Wait for ``proc`` to finish, capturing bounded trailing output and checking exit status.

    Drains stdout and stderr concurrently with ``proc.wait()`` while bounding
    buffered output to ``max_output_bytes``. Reaps the child on cancellation or
    interruption, applying active output redaction while draining stderr before
    bounding, logs ``containerspec.{label}.failed`` at ``DEBUG`` on non-zero
    exit, and raises ``BuildError`` when ``check`` is True. ``process_group``
    forwards to :func:`terminate_process` for children spawned in their own session.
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
        await terminate_process(proc, label=label, process_group=process_group)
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


async def _reap_cancelled_spawn(
    spawn: asyncio.Task[asyncio.subprocess.Process],
    *,
    label: str,
    process_group: bool,
) -> None:
    """Terminate the child a cancelled ``run_command`` was still creating.

    A child exists as soon as its transport starts, so cancellation can win while
    ``create_subprocess_exec`` is still awaiting pipe setup. The awaiting future
    then discards the ``Process`` and nothing owns the child — or any descendants
    it already spawned. Creation errors are moot here: the caller is already
    receiving ``CancelledError`` and there is no process to clean up.
    """
    completed, _ = await wait_absorbing_cancel(spawn)
    if not completed:
        return
    if spawn.exception() is not None:
        return
    await terminate_process(spawn.result(), label=label, process_group=process_group)


async def run_command(
    cmd: Sequence[str],
    *,
    label: str,
) -> tuple[int, bytes, bytes]:
    """Run a subprocess, log start/completion, and raise ``BuildError`` on failure.

    Every child gets its own POSIX session, so cancelling the build can signal the
    child's whole process group: ``buildah unshare`` and shell wrappers re-exec
    helpers that spawn their own ``cp``/``mke2fs`` children, which a signal aimed
    at the direct child alone would leave running beside teardown. Detached
    children no longer receive the foreground terminal's signals, so they rely on
    this cancellation path.
    """
    safe_cmd = redact_cmd(cmd)
    logger.info(f"containerspec.{label}.run", extra={"cmd": safe_cmd})
    use_process_group = os.name == "posix"
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=use_process_group,
        )
    )
    try:
        proc = await asyncio.shield(spawn)
    except BaseException:
        _, _, reap_err = await run_bounded_cleanup(
            _reap_cancelled_spawn(spawn, label=label, process_group=use_process_group),
            timeout=TERMINATE_GRACE_SECONDS,
            label=f"{label}.spawn_cleanup",
        )
        if reap_err is not None:
            logger.warning(
                "containerspec.cleanup.failed",
                extra={
                    "label": f"{label}.spawn_cleanup",
                    "cmd": safe_cmd,
                    "error": redact_error(reap_err),
                },
            )
        raise
    rc, stdout, stderr = await communicate_and_check(
        proc, cmd=cmd, label=label, check=True, process_group=use_process_group
    )
    logger.info(f"containerspec.{label}.complete")
    return rc, stdout, stderr
