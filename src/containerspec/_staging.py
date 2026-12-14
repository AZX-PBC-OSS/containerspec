"""Build-context hashing, ignore matching, ``.dockerignore`` loading, copy-source glob expansion, symlink validation, context layout planning, staging handoff, and cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import re
import shutil
import stat
import struct
import threading
from bisect import bisect_left
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, Literal, Protocol

from containerspec._process import (
    current_clock,
    observe_abandoned_task,
    redact_text,
    track_abandoned_task,
    wait_absorbing_cancel,
)
from containerspec.validation import SpecValidationError, validate_sequence, validate_str

logger = logging.getLogger("containerspec")

HASH_CHUNK_SIZE: Final[int] = 65536
TREE_CLEANUP_TIMEOUT_SECONDS: float = 30.0


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file."""
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def validate_and_hash_artifact(artifact_path: Path) -> tuple[int, str]:
    """Return ``(size, sha256)`` for a non-empty regular artifact file.

    Publishing must fail rather than record integrity metadata that cannot be
    verified, so a missing path raises ``FileNotFoundError`` and a non-regular or
    empty path raises ``ValueError``. Symlinks are rejected: the recorded digest
    describes the published artifact itself, never whatever a link resolves to.
    """
    st = os.lstat(artifact_path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"artifact is not a regular file: {artifact_path}")
    if st.st_size == 0:
        raise ValueError(f"artifact is empty: {artifact_path}")
    return st.st_size, file_sha256(artifact_path)


class Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...


class _Aborted:
    """Sentinel returned by a leased worker cancelled before starting."""


_ABORTED: Final[_Aborted] = _Aborted()


def frame(data: bytes) -> bytes:
    """Length-prefix a byte sequence with a big-endian uint64."""
    return struct.pack(">Q", len(data)) + data


def canonical_copy_src(
    src: str, *, is_dir: bool = False, is_glob: bool = True, parents: bool = False
) -> str:
    """Return a copy source's host-path-independent identity.

    Docker's ``COPY`` never carries a host parent into the image: a directory
    source copies its *contents* (never the directory's own name), and a file
    keeps its basename even into an existing directory destination without a
    trailing ``/``. Canonical identity keeps exactly that, so identical inputs
    staged from a fresh scratch directory per run share a cache key while
    distinct basenames still produce distinct keys.

    Glob sources are only possible with an explicit ``content_hash=``, where no
    path is statted or hashed, so they stay verbatim instead of being mistaken
    for a literal filename. Auto-hashed callers pass ``is_glob=False`` because
    their paths identify real files, even when a POSIX filename contains glob
    characters.

    ``parents=True`` copies each source under its own relative parent
    directories, so that relative path *is* the image identity: the same bytes at
    ``packages/a/pyproject.toml`` and ``packages/b/pyproject.toml`` reach
    different image paths, and a directory keeps its name instead of collapsing
    to ``.``. The spelling is normalized (leading ``./`` and repeated separators
    dropped) so one input has one identity; validation rejects a context-root
    source, which leaves no parents to carry.
    """
    if parents:
        relative = context_relative_path(src)
        # A leading sign would read as a COPY option; ``./`` keeps it a path.
        return f"./{relative}" if relative.startswith(("-", "+")) else relative
    if is_dir:
        return "."
    if is_glob and has_glob_meta(src):
        return src
    name = PurePosixPath(src.rstrip("/")).name
    if name in ("", ".", ".."):
        return "."
    # The discarded absolute parent made a leading sign valid. Restore a safe
    # relative spelling: ``./`` stops ``-`` becoming a COPY option and keeps
    # both sign-prefixed basenames inside the source allowlist.
    return f"./{name}" if name.startswith(("-", "+")) else name


def hash_entry(
    h: Hasher, *, rel_path: str, full_path: Path, st: os.stat_result, label: str = "copy()"
) -> None:
    """Hash a single filesystem entry with kind tag, mode, framed path, and content."""
    mode = struct.pack(">I", stat.S_IMODE(st.st_mode))
    rel_bytes = frame(os.fsencode(rel_path))

    if stat.S_ISLNK(st.st_mode):
        h.update(b"L")
        h.update(mode)
        h.update(rel_bytes)
        h.update(frame(os.fsencode(os.readlink(full_path))))
        return

    if stat.S_ISDIR(st.st_mode):
        h.update(b"D")
        h.update(mode)
        h.update(rel_bytes)
        return

    if stat.S_ISREG(st.st_mode):
        h.update(b"F")
        h.update(mode)
        h.update(rel_bytes)
        h.update(struct.pack(">Q", st.st_size))
        bytes_read = 0
        with full_path.open("rb") as f:
            while chunk := f.read(HASH_CHUNK_SIZE):
                h.update(chunk)
                bytes_read += len(chunk)
        if bytes_read != st.st_size:
            raise OSError(
                f"File size changed while hashing {full_path}: "
                f"expected {st.st_size} bytes, read {bytes_read}"
            )
        return

    raise ValueError(f"Unsupported file type for {label} hashing: {full_path}")


def normalize_glob_pattern(pattern: str) -> tuple[str, bool, bool, bool]:
    """Normalize an ignore pattern into ``(clean_pattern, dir_only, root_anchored, negated)``.

    A leading ``!`` negates the rule and is stripped exactly once, so ``"!!foo"``
    negates the literal path ``"!foo"``. A negation must still name a path:
    ``"!"``, ``"!   "``, and patterns that normalize to nothing (``"!/"``,
    ``"!./"``) are rejected, while ``"!."`` stays the same no-op as ``"."``.
    A leading ``/`` or ``./``, or an internal ``/``, anchors matching to the
    relative path from the copied root instead of matching basenames at any depth.
    """
    if not pattern or not pattern.strip():
        raise SpecValidationError("copy() ignore patterns cannot be empty or whitespace-only")
    negated = pattern.startswith("!")
    pat = pattern[1:] if negated else pattern
    if negated and not pat.strip():
        raise SpecValidationError(f"Invalid ignore pattern {pattern!r}: negation cannot be empty")
    had_anchor = False
    while pat.startswith(("./", "/")):
        had_anchor = True
        pat = pat[2:] if pat.startswith("./") else pat.lstrip("/")
    dir_only = pat.endswith("/")
    clean_pat = pat.rstrip("/")
    if not clean_pat:
        raise SpecValidationError(f"Invalid ignore pattern {pattern!r}: pattern cannot be empty")
    root_anchored = had_anchor or ("/" in clean_pat)
    return clean_pat, dir_only, root_anchored, negated


@dataclass(frozen=True, slots=True)
class _CompiledIgnoreRule:
    """One compiled ignore rule, evaluated in caller order so negation wins last."""

    regex: re.Pattern[str]
    dir_only: bool
    root_anchored: bool
    negated: bool
    # Root-anchored rules only: single-segment regexes for the fixed leading
    # segments, stopping with ``None`` at the first segment containing ``**``.
    # Proves a subtree cannot contain a re-included descendant, so it can be pruned.
    prefix_segments: tuple[re.Pattern[str] | None, ...] = ()

    def matches(self, rel_posix: str, name: str, *, is_dir: bool) -> bool:
        """Whether this rule matches an entry, honouring dir-only and anchoring."""
        if self.dir_only and not is_dir:
            return False
        return self.regex.match(rel_posix if self.root_anchored else name) is not None


def _escape_char_class_char(ch: str) -> str:
    """Escape a literal character for safe inclusion inside a Python ``[...]`` regex class."""
    if ch in r"\[]^-&~|":
        return "\\" + ch
    return ch


def _parse_char_class(pattern: str, start: int, *, strict_docker: bool) -> tuple[str, int]:
    """Parse a glob ``[...]`` character class into ``(regex_fragment, next_index)``."""
    n = len(pattern)
    j = start + 1
    negated = False
    if j < n and pattern[j] == "!":
        if strict_docker:
            raise SpecValidationError(
                "character class starts with '[!'; Docker negates character classes "
                "with '[^...]' and '[!...' is not supported"
            )
        negated = True
        j += 1
    elif j < n and pattern[j] == "^":
        negated = True
        j += 1

    # In copy() glob mode an unclosed '[' is a literal character (like fnmatch);
    # Docker's matcher rejects unclosed classes instead.
    if not strict_docker:
        probe = j + 1 if (j < n and pattern[j] == "]") else j
        if pattern.find("]", probe) == -1:
            return re.escape("["), start + 1

    regex_items: list[str] = []
    closed = False
    while j < n:
        ch = pattern[j]
        if ch == "]" and regex_items:
            closed = True
            j += 1
            break
        if ch == "]":
            if strict_docker:
                raise SpecValidationError("malformed character class")
            # POSIX glob allows a leading ']' as a literal member (e.g. `[]]`, `[^]]`).
        elif ch == "-":
            raise SpecValidationError("malformed character class")

        lo = ch
        j += 1
        if j < n and pattern[j] == "-":
            j += 1
            if j >= n or pattern[j] in "]-":
                raise SpecValidationError("malformed character class")
            hi = pattern[j]
            if ord(lo) > ord(hi):
                raise SpecValidationError(f"bad character range {lo}-{hi}")
            regex_items.append(f"{_escape_char_class_char(lo)}-{_escape_char_class_char(hi)}")
            j += 1
        else:
            regex_items.append(_escape_char_class_char(lo))

    if not closed:
        raise SpecValidationError("character class is never closed")

    inner = "".join(regex_items)
    if negated:
        return f"[^{inner}/]", j
    return f"(?!/)([{inner}])", j


def _glob_regex(pattern: str, *, strict_docker: bool = False) -> str:
    """Translate a normalized segment-aware glob into an anchored regular expression.

    A malformed character class raises :class:`SpecValidationError` naming the
    construct; each caller adds the pattern context its own surface reports.
    """
    i = 0
    n = len(pattern)
    parts: list[str] = ["^"]
    while i < n:
        ch = pattern[i]
        if ch == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                j = i + 2
                while j < n and pattern[j] == "*":
                    j += 1
                if j < n and pattern[j] == "/":
                    parts.append("(?:.*/)?")
                    i = j + 1
                else:
                    parts.append(".*")
                    i = j
            else:
                parts.append("[^/]*")
                i += 1
        elif ch == "?":
            parts.append("[^/]")
            i += 1
        elif ch == "[":
            fragment, i = _parse_char_class(pattern, i, strict_docker=strict_docker)
            parts.append(fragment)
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    return "".join(parts)


def _split_glob_segments(pattern: str, *, strict_docker: bool) -> list[str]:
    """Split a glob on ``/`` separators, skipping over ``[...]`` character classes.

    Reuses ``_parse_char_class`` so the split agrees with the compiler: a ``/``
    inside a class is a class member, and an unclosed class in direct ``copy()``
    mode is a literal ``[`` whose following slashes really are separators.
    """
    segments: list[str] = []
    start = 0
    index = 0
    while index < len(pattern):
        if pattern[index] == "[":
            _, index = _parse_char_class(pattern, index, strict_docker=strict_docker)
            continue
        if pattern[index] == "/":
            segments.append(pattern[start:index])
            start = index + 1
        index += 1
    segments.append(pattern[start:])
    return segments


def _prefix_segments(pattern: str, *, strict_docker: bool) -> tuple[re.Pattern[str] | None, ...]:
    """Compile the fixed leading segments of a root-anchored pattern for pruning.

    Compilation stops with ``None`` at the first segment containing ``**``: from
    there the rule can match an arbitrary number of directories, so no later
    segment can be assumed. An embedded ``**`` (possible only in direct ``copy()``
    patterns) stops immediately, which is conservative but still safe.
    """
    segments: list[re.Pattern[str] | None] = []
    for segment in _split_glob_segments(pattern, strict_docker=strict_docker):
        if "**" in segment:
            segments.append(None)
            break
        segments.append(re.compile(_glob_regex(segment, strict_docker=strict_docker)))
    return tuple(segments)


def _compile_ignore_rule(pattern: str, *, strict_docker: bool = False) -> _CompiledIgnoreRule:
    """Compile one ignore pattern into a reusable, order-preserving rule."""
    clean_pat, dir_only, root_anchored, negated = normalize_glob_pattern(pattern)
    try:
        regex = re.compile(_glob_regex(clean_pat, strict_docker=strict_docker))
        prefix_segments = (
            _prefix_segments(clean_pat, strict_docker=strict_docker) if root_anchored else ()
        )
    except (ValueError, re.error) as exc:
        raise SpecValidationError(f"Invalid ignore pattern {clean_pat!r}: {exc}") from exc
    return _CompiledIgnoreRule(
        regex=regex,
        dir_only=dir_only,
        root_anchored=root_anchored,
        negated=negated,
        prefix_segments=prefix_segments,
    )


def _compile_ignore_rules(patterns: tuple[str, ...]) -> tuple[_CompiledIgnoreRule, ...]:
    """Compile an ignore pattern tuple once, preserving order for last-match-wins."""
    return tuple(_compile_ignore_rule(raw) for raw in patterns)


def normalize_ignore_patterns(ignore: object | None, *, label: str, field: str) -> tuple[str, ...]:
    """Validate and canonicalize ignore patterns shared by ``copy()`` and bind mounts.

    A purely positive list is a commutative set, so it is sorted and deduplicated
    to keep content hashes and staged names stable. A list containing a ``!``
    negation is last-match-wins, so the caller's exact order and duplicates are
    preserved. ``label`` names the caller in the container-shape error and
    ``field`` prefixes the per-pattern validation error.

    A wrong container shape (text, binary, a set, a mapping, or a one-shot
    generator) raises :class:`TypeError`, matching every other list-shaped option.
    """
    if ignore is None:
        return ()
    cleaned: list[str] = []
    for pattern in validate_sequence(
        ignore, requirement=f"{label} ignore must be a sequence of patterns"
    ):
        validated = validate_str(pattern, field=f"{field} ignore pattern")
        compile_glob_pattern(validated)
        cleaned.append(validated)
    if any(pattern.startswith("!") for pattern in cleaned):
        return tuple(cleaned)
    return tuple(sorted(set(cleaned)))


def compile_glob_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a segment-aware glob pattern into an anchored regular expression."""
    return _compile_ignore_rule(pattern).regex


def _format_dockerignore_pattern(pattern: str, *, negated: bool) -> str:
    """Format one translated ``.dockerignore`` rule for ``copy(ignore=...)``.

    Slash-free rules are anchored to the copied root so ``copy()`` matches them
    there rather than at any depth, and the universal ``**`` stays universal. A
    pattern whose first segment starts with a literal ``!`` is anchored too:
    ``copy()`` reads a leading ``!`` as a negation, so an unanchored positive
    pattern such as ``!secrets/key.txt`` would silently re-include what the rule
    excludes. Polarity is applied last, after anchoring.
    """
    if pattern != "**" and ("/" not in pattern or pattern.startswith("!")):
        pattern = f"/{pattern}"
    return f"!{pattern}" if negated else pattern


def _translate_dockerignore_rule(rule: str, where: str) -> str:
    """Validate one ``.dockerignore`` rule and translate it to a pattern for ``ignore=``.

    ``where`` is the ``{path}:{lineno}`` prefix used for every diagnostic. A
    leading ``!`` is kept and re-prepended after translation, with whitespace
    after it stripped as Docker's ignore-file parser does (``! app/`` negates
    ``app``).
    """
    negated = rule.startswith("!")
    body = rule[1:].strip() if negated else rule
    if negated and not body:
        raise SpecValidationError(f"{where}: negation rule {rule!r} cannot be empty")
    if "\\" in body:
        raise SpecValidationError(f"{where}: backslash escapes are not supported: {rule!r}")

    segments = [segment for segment in body.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise SpecValidationError(f"{where}: '..' path segments are not supported: {rule!r}")
    for segment in segments:
        # Docker's ``**`` wildcard spans directories only as a whole segment
        # (``**/foo``, ``foo/**``, ``a/**/b``); embedded in a segment it would
        # compile to a cross-directory run that silently over-excludes.
        if "**" in segment and segment != "**":
            raise SpecValidationError(
                f"{where}: '**' must be a whole path segment, not part of {segment!r}: {rule!r}"
            )
    if not segments:
        raise SpecValidationError(
            f"{where}: rule {rule!r} does not name any path after normalization"
        )

    translated = _format_dockerignore_pattern("/".join(segments), negated=negated)

    try:
        _compile_ignore_rule(translated, strict_docker=True)
    except ValueError as exc:
        raise SpecValidationError(f"{where}: {exc}") from exc
    return translated


def load_dockerignore(
    path: str | os.PathLike[str], *, subdir: str | None = None
) -> tuple[str, ...]:
    """Read a ``.dockerignore`` file into patterns for ``copy(..., ignore=...)``.

    Example:

        spec.copy(".", "/app", ignore=load_dockerignore("./.dockerignore"))

    Supported Docker semantics:

    - Blank lines and column-1 ``#`` comments are skipped; an indented ``#`` is
      a literal rule, as in Docker.
    - Rules match relative to the copied directory's root. A rule without a
      slash (``*.md``, ``build``) matches the root only — Docker's behaviour,
      distinct from ``.gitignore`` — while rules containing ``/`` or ``**`` are
      root-relative, so ``**/*.md`` matches at any depth.
    - A leading ``!`` negates a rule. Rules apply in file order and the last
      matching rule wins, so a deny-by-default ``*`` followed by re-inclusions
      such as ``!app/`` and ``!web/public/brand/*.png`` ships exactly those
      paths. Whitespace after ``!`` is dropped (``! app/`` negates ``app``),
      ``!!foo`` negates the literal path ``!foo``, and a negated rule names a
      path like any other rule. A rule that does not itself start with ``!``
      keeps a literal ``!`` in its first path segment
      (``/!secrets/key.txt``, ``./!secrets/key.txt``) as part of the path, and
      is anchored so ``copy()`` never reads it as a negation. Re-excluding an
      ancestor after a deeper re-inclusion (for example ``a``, ``!a/b``, ``a``)
      strictly excludes ``a/b`` under last-match-wins semantics, intentionally
      stricter than Docker/Moby's daemon (which still includes ``a/b``).
    - A trailing ``/`` is dropped: Docker ignores it rather than restricting the
      rule to directories. ``./foo`` normalizes to ``foo`` and redundant
      slashes collapse.
    - ``*`` and ``?`` stay within one path segment, ``**`` matches across
      segments only when it is a whole path segment (``**/foo``, ``foo/**``,
      ``a/**/b``), and ``[^...]`` character classes are supported.

    In a monorepo the repository-root file can also be reused for a copy of one
    subdirectory. ``subdir`` rebases every rule to that directory exactly — the
    segment-level language derivative, never a string-prefix strip — so a ``web``
    copy honours ``web/dist``, ``**/web/dist``, ancestor rules, and ``!``
    re-inclusions with the same inclusion/exclusion outcome as copying the whole
    tree and selecting ``web`` from it:

        spec.copy(
            "web", "/app", ignore=load_dockerignore("./.dockerignore", subdir="web")
        )

    ``subdir`` names a directory relative to the copied root: ``None``, ``"."``,
    and ``"./"`` keep the root translation unchanged, repeated ``/`` and ``.``
    segments collapse, and glob metacharacters are ordinary directory-name
    characters. A rule that matched the subdirectory or one of its ancestors (or
    whose trailing ``**`` covers every descendant) rebases to the universal
    ``**`` with its original polarity, a rule that cannot match below it is
    dropped, and every remaining rule keeps only the suffixes that still match
    inside the subdirectory. Rule order and polarity are preserved, so
    last-match-wins ``!`` semantics survive the rebase.

    Args:
        path: Path to the ``.dockerignore`` file.
        subdir: Directory relative to the copied root to rebase every rule onto.

    Returns:
        Translated ignore patterns in file order, ready to pass to ``ImageSpec.copy()``.

    Raises:
        ValueError: Fail-closed on unsupported Docker syntax — empty negation
            (``!``, ``! ``), backslash escapes, ``..`` path segments, ``**``
            embedded in a path segment, degenerate rules (``.``, ``/``, ``!./``,
            or empty after normalization), ``[!...]`` character-class negation,
            and unclosed or malformed character classes. Diagnostics cite
            ``{path}:{lineno}``. Every rule is validated even when ``subdir``
            drops it, so a malformed file never loads partially. An invalid
            ``subdir`` (empty, whitespace-only, absolute, backslash-separated,
            containing a control character or a ``..`` segment) is rejected too.
        TypeError: If ``subdir`` is neither a string nor ``None``.

    File read and decode errors (``FileNotFoundError``, ``UnicodeDecodeError``)
    propagate unchanged.
    """
    file_path = os.fspath(path)
    subdir_segments = _parse_dockerignore_subdir(subdir)
    patterns: list[str] = []
    for lineno, raw in enumerate(Path(file_path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if raw.startswith("#"):
            continue
        rule = raw.strip()
        if not rule:
            continue
        translated = _translate_dockerignore_rule(rule, f"{file_path}:{lineno}")
        if subdir_segments:
            patterns.extend(_rebase_dockerignore_rule(translated, subdir_segments))
        else:
            patterns.append(translated)
    return tuple(patterns)


def _parse_dockerignore_subdir(subdir: object) -> tuple[str, ...]:
    """Validate a ``.dockerignore`` rebasing root and return its literal path segments.

    ``None``, ``"."``, and ``"./"`` name the copied root itself and therefore
    rebase to nothing. Glob metacharacters are ordinary directory-name characters
    here: the subdirectory is the path being matched, never a pattern.
    """
    if subdir is None:
        return ()
    if not isinstance(subdir, str):
        raise TypeError(
            f"load_dockerignore() subdir must be a str or None, got {type(subdir).__name__}"
        )
    if not subdir.strip():
        raise SpecValidationError("load_dockerignore() subdir cannot be empty or whitespace-only")
    if any(ord(char) < 0x20 or 0x7F <= ord(char) <= 0x9F for char in subdir):
        raise SpecValidationError(
            f"load_dockerignore() subdir cannot contain control characters: {subdir!r}"
        )
    if subdir.startswith("/"):
        raise SpecValidationError(f"load_dockerignore() subdir must be relative, got {subdir!r}")
    if "\\" in subdir:
        raise SpecValidationError(
            f"load_dockerignore() subdir must use '/' path separators, got {subdir!r}"
        )
    segments = tuple(segment for segment in subdir.split("/") if segment not in ("", "."))
    if ".." in segments:
        raise SpecValidationError(
            f"load_dockerignore() subdir cannot contain a '..' segment, got {subdir!r}"
        )
    return segments


def _epsilon_closure(states: set[int], segments: Sequence[str | re.Pattern[str]]) -> set[int]:
    """Add every state reachable from ``states`` by matching zero segments through ``**``.

    ``segments`` holds the recursive ``**`` marker or a per-segment matcher; only
    the marker consumes no path segment and is therefore walked here.
    """
    closure = set(states)
    pending = list(states)
    while pending:
        state = pending.pop()
        if state < len(segments) and segments[state] == "**" and state + 1 not in closure:
            closure.add(state + 1)
            pending.append(state + 1)
    return closure


def _rebase_dockerignore_rule(translated: str, subdir: Sequence[str]) -> tuple[str, ...]:
    """Left-quotient one translated strict-Docker rule by the copied ``subdir``.

    The rule is a segment-level NFA: state ``i`` means "segments ``i:`` are still
    unmatched", a literal segment advances by one, and ``**`` both self-loops and
    matches zero segments through its epsilon edge. Consuming the subdirectory's
    literal segments therefore leaves exactly the suffixes that can still match
    paths inside it.

    A rule that already matched the subdirectory or one of its ancestors (or whose
    trailing ``**`` covers every descendant) applies to the whole subtree, so it
    becomes the universal ``**`` with the same polarity. A rule with no surviving
    state is dropped. Residual suffixes are taken from the pre-closure frontier, so
    a rule that began with ``**`` keeps its compact spelling, and each keeps the
    caller's rule order for last-match-wins semantics.
    """
    negated = translated.startswith("!")
    body = translated[1:] if negated else translated
    segments = _split_glob_segments(body.lstrip("/"), strict_docker=True)
    segment_patterns: dict[str, re.Pattern[str]] = {}

    def _matches(rule_segment: str, part: str) -> bool:
        pattern = segment_patterns.get(rule_segment)
        if pattern is None:
            pattern = segment_patterns[rule_segment] = re.compile(
                _glob_regex(rule_segment, strict_docker=True)
            )
        return pattern.fullmatch(part) is not None

    def _polarized(pattern: str) -> str:
        return _format_dockerignore_pattern(pattern, negated=negated)

    states = _epsilon_closure({0}, segments)
    if len(segments) in states:
        return (_polarized("**"),)
    frontier: set[int] = set()
    for part in subdir:
        frontier = {
            state if segments[state] == "**" else state + 1
            for state in states
            if segments[state] == "**" or _matches(segments[state], part)
        }
        states = _epsilon_closure(frontier, segments)
        if len(segments) in states:
            return (_polarized("**"),)
        if not frontier:
            return ()
    residuals: list[str] = []
    for state in sorted(frontier):
        residuals.append(_polarized("/".join(segments[state:])))
    return tuple(dict.fromkeys(residuals))


def symlinked_source_error(path: str, *, label: str = "copy()") -> SpecValidationError:
    """Build the error for a source root that is itself a symlink."""
    return SpecValidationError(
        f"{label} source '{path}' is a symlink. A symlinked source root cannot be staged "
        "into the build context without pointing outside it; pass the resolved target "
        "path (or its parent directory) instead."
    )


def ignore_requires_directory_error(*, label: str = "copy()") -> SpecValidationError:
    """Build the error for ``ignore=`` given only non-directory sources."""
    return SpecValidationError(
        f"{label} ignore patterns apply only to directory sources, not regular files"
    )


def require_ignore_directory(stats: Sequence[os.stat_result], *, label: str = "copy()") -> None:
    """Reject ``ignore=`` unless at least one source is a directory.

    Shared by construction-time hashing and build-time staging so both entry
    points reject the same source set with the same error, whatever the file
    type (regular files, special files, or directories).
    """
    if not any(stat.S_ISDIR(st.st_mode) for st in stats):
        raise ignore_requires_directory_error(label=label)


def ensure_ignore_has_directory(
    paths: Sequence[str], *, context_dir: str | None = None, label: str = "copy()"
) -> None:
    """Reject ``ignore=`` at construction time when no source path is a directory.

    Missing and symlinked sources do not decide this check on the legacy path:
    the hashing that runs next reports their own, more specific error. With an
    explicit ``context_dir`` the shared resolver reports a symlinked source
    directly, and each source resolves against that root instead of the process
    working directory.
    """
    stats: list[os.stat_result] = []
    for path in paths:
        try:
            st = os.lstat(resolve_copy_host_path(path, context_dir, label=label))
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            return
        stats.append(st)
    require_ignore_directory(stats, label=label)


def resolve_copy_host_path(src: str, context_dir: str | None, *, label: str = "copy()") -> Path:
    """Resolve a source against an explicit context root, blocking symlink escapes.

    ``context_dir=None`` keeps the legacy behaviour: the source is used verbatim,
    relative to the process working directory. With an explicit root, ``.``
    segments (including a whole ``src="."``) are dropped, a symlinked source or a
    symlinked intermediate directory that resolves outside the root is rejected,
    and a lexical path can never climb out of the root. The root itself may be a
    symlink — a macOS ``/var`` -> ``/private/var`` temp directory or a symlinked
    checkout — because containment is checked against its real path.

    A missing source returns its intended path: the caller's own ``lstat`` reports
    it with the diagnostic that fits construction-time hashing or build-time
    staging.
    """
    if context_dir is None:
        return Path(src)
    ctx_real = _require_context_dir(context_dir, label=label)
    segments = [segment for segment in src.split("/") if segment not in ("", ".")]
    if not segments:
        return Path(ctx_real)
    candidate = os.path.join(ctx_real, *segments)
    try:
        st = os.lstat(candidate)
    except (FileNotFoundError, NotADirectoryError):
        st = None
    if st is not None and stat.S_ISLNK(st.st_mode):
        raise symlinked_source_error(src, label=label)
    # realpath also resolves existing intermediate symlinks when the leaf is
    # missing, so an escaping directory is rejected before the caller reports
    # the absent leaf.
    resolved = os.path.realpath(candidate)
    if not Path(resolved).is_relative_to(ctx_real):
        raise SpecValidationError(
            f"{label} source {src!r} resolves to {resolved!r}, outside {label} "
            f"context_dir {context_dir!r}: a symlinked directory cannot stage host "
            "files from outside the build context."
        )
    return Path(candidate)


def _require_context_dir(context_dir: str, *, label: str = "copy()") -> str:
    """Return ``context_dir``'s real path, requiring an existing directory."""
    try:
        st = os.stat(context_dir)
    except OSError as exc:
        raise SpecValidationError(
            f"{label} context_dir {context_dir!r} is not accessible: {exc.strerror or exc}"
        ) from exc
    if not stat.S_ISDIR(st.st_mode):
        raise SpecValidationError(f"{label} context_dir {context_dir!r} is not a directory")
    return os.path.realpath(context_dir)


def intra_tree_symlink_error(
    link_path: Path, target: str, reason: str, *, label: str = "copy()"
) -> SpecValidationError:
    """Build the error for a symlink that cannot be staged inside a copied tree."""
    return SpecValidationError(
        f"{label} symlink {str(link_path)!r} -> {target!r} cannot be staged inside the "
        f"copied tree: {reason}. Symlinks inside a copied directory must use a relative "
        "target that stays inside that directory tree."
    )


def validate_intra_tree_symlink(
    root_real: str, rel_posix: str, link_path: Path, target: str, *, label: str = "copy()"
) -> None:
    """Reject a symlink inside a copied directory that leaves that directory tree.

    Symlinks are staged verbatim and backends read the staged directory in place,
    so an escaping link would let the build read arbitrary host paths. Targets must
    therefore be relative, must never walk above the copied root lexically, must
    keep every intermediate directory inside it once symlinks are resolved, and must
    still resolve inside it as a whole. Intra-tree relative dangling links and
    cycles (``loop -> .``) stay valid.
    """
    if os.path.isabs(target):
        raise intra_tree_symlink_error(
            link_path, target, "its target is an absolute path", label=label
        )

    depth = len(PurePosixPath(rel_posix).parent.parts)
    for segment in PurePosixPath(target).parts:
        if segment == "..":
            depth -= 1
            if depth < 0:
                raise intra_tree_symlink_error(
                    link_path, target, "its target walks above the copied directory", label=label
                )
        elif segment != ".":
            depth += 1

    # Resolve each proper target prefix before the target as a whole: lexical depth
    # alone lets an intra-tree link such as ``a -> .`` cancel a later ``..``, so
    # ``link -> a/../<root_name>/file`` re-enters the tree by name and the whole
    # target below looks contained. ``os.path.realpath`` rather than
    # ``Path.resolve``, which raises ``RuntimeError`` on the valid intra-tree
    # cycle ``a -> b, b -> a``.
    prefix = link_path.parent
    for segment in PurePosixPath(target).parts[:-1]:
        prefix = Path(os.path.realpath(os.path.join(prefix, segment)))
        if not prefix.is_relative_to(root_real):
            raise intra_tree_symlink_error(
                link_path, target, "its target walks above the copied directory", label=label
            )

    resolved = os.path.realpath(os.path.join(link_path.parent, target))
    if not Path(resolved).is_relative_to(root_real):
        raise intra_tree_symlink_error(
            link_path,
            target,
            f"it resolves to {resolved!r}, outside the copied directory",
            label=label,
        )


_GLOB_META_CHARS: Final[frozenset[str]] = frozenset("*?[")


# One compiled copy() glob segment: the whole-segment ``**`` marker, a literal name,
# or a compiled matcher for a segment containing ``*``, ``?``, or a character class.
# A literal name can never equal ``**``, because any name containing ``*`` compiles.
type _GlobSegment = str | re.Pattern[str]


def has_glob_meta(path: str) -> bool:
    """Whether a path spelling contains a glob metacharacter."""
    return any(char in _GLOB_META_CHARS for char in path)


@dataclass(frozen=True, slots=True)
class CopySourceExpansion:
    """The literal sources of one ``copy()`` call and whether any glob expanded.

    ``paths`` is the caller's tuple untouched when nothing expanded, so an
    all-literal call keeps its exact spelling, order, and identity. ``expanded``
    says whether at least one glob produced matches, which is what decides whether
    the caller records the original spellings for later revalidation.
    """

    paths: tuple[str, ...]
    expanded: bool


class CopySourceExpansionError(FileNotFoundError):
    """A glob matched nothing, carrying the paths expanded from earlier sources."""

    def __init__(self, message: str, *, paths: tuple[str, ...]) -> None:
        super().__init__(message)
        self.paths = paths


def expand_copy_source_globs(
    paths: Sequence[str], *, context_dir: str | None, label: str = "copy()"
) -> CopySourceExpansion:
    """Expand the glob sources of an auto-hashed ``parents=True`` copy into literal paths.

    A spelling with no glob metacharacter is carried through unchanged, so an
    all-literal call returns the caller's tuple untouched and byte-identical to
    before globs were supported. A spelling that does contain one is resolved and
    statted under its literal spelling first, so a real file or directory whose
    name contains ``*``, ``?``, or ``[`` stays that literal source and keeps its
    identity; only a missing spelling expands.

    Matches keep the caller's source order and sort within each glob by their
    relative path bytes, so the same tree always expands the same way. A relative
    path matched twice is kept once, while nested matches from different sources
    stay separate. A glob that matches nothing raises ``FileNotFoundError`` naming
    the pattern instead of being masked by a sibling source. A source that resolves
    outside ``context_dir``, a literal-prefix symlink that leaves the copied tree,
    and a literal or matched source that is a symlink all fail closed with
    :class:`SpecValidationError`.

    Args:
        paths: The caller's sources, in caller order.
        context_dir: The host root every source resolves against, or ``None`` to
            resolve against the process working directory.
        label: The caller named in diagnostics.

    Returns:
        The literal paths to use, and whether any glob expanded.
    """
    expanded = False
    root_real: str | None = None
    results: list[str] = []
    seen: set[str] = set()

    def _keep(path: str) -> None:
        relative = context_relative_path(path)
        if relative not in seen:
            seen.add(relative)
            results.append(path)

    for source in paths:
        # A spelling with no glob metacharacter is always literal, so the common
        # all-literal call keeps its exact identity and costs no extra stat.
        if not has_glob_meta(source):
            _keep(source)
            continue
        literal_stat = _lstat_entry(str(resolve_copy_host_path(source, context_dir, label=label)))
        if literal_stat is not None:
            if stat.S_ISLNK(literal_stat.st_mode):
                raise symlinked_source_error(source, label=label)
            _keep(source)
            continue
        if root_real is None:
            root_real = (
                _require_context_dir(context_dir, label=label)
                if context_dir is not None
                else os.path.realpath(os.getcwd())
            )
        matches = _walk_copy_glob(root_real, source, label=label)
        if not matches:
            raise CopySourceExpansionError(
                f"{label} glob source {source!r} matched nothing under the copy context root "
                f"{root_real!r}. Check the pattern, or pass the literal paths it should "
                "expand to.",
                paths=tuple(results),
            )
        expanded = True
        for match in matches:
            # A leading sign would read as a COPY option; ``./`` keeps it a path,
            # exactly as literal parents=True sources are canonicalised.
            _keep(f"./{match}" if match.startswith(("-", "+")) else match)
    if not expanded:
        return CopySourceExpansion(paths=tuple(paths), expanded=False)
    return CopySourceExpansion(paths=tuple(results), expanded=True)


def _compile_copy_glob_segments(source: str, *, label: str) -> tuple[_GlobSegment, ...]:
    """Compile one ``copy()`` glob source into its per-segment match tokens.

    Empty and ``.`` segments normalize away, matching ``context_relative_path()``,
    and repeated ``**`` segments collapse into one. An embedded ``**`` is rejected
    because the traversal would otherwise silently match across directories, and a
    malformed character class is rejected with the caller's ``copy()`` source named
    rather than as an ignore pattern.
    """
    try:
        raw_segments = _split_glob_segments(source.rstrip("/"), strict_docker=True)
        segments: list[_GlobSegment] = []
        for raw in raw_segments:
            if raw in ("", "."):
                continue
            if raw == "**":
                if not segments or segments[-1] != "**":
                    segments.append(raw)
                continue
            if "**" in raw:
                raise SpecValidationError(f"'**' must be a whole path segment, not part of {raw!r}")
            if has_glob_meta(raw):
                segments.append(re.compile(_glob_regex(raw, strict_docker=True)))
            else:
                segments.append(raw)
    except SpecValidationError as exc:
        raise SpecValidationError(f"{label} glob source {source!r}: {exc}") from exc
    return tuple(segments)


def _walk_copy_glob(root_real: str, source: str, *, label: str) -> list[str]:
    """Every context-relative path matching one ``copy()`` glob source, sorted by bytes.

    Segments are matched left to right by a small NFA whose ``**`` state consumes a
    directory and stays available, so a recursive pattern needs no special case.
    While every active state names a literal segment, only those unique child names
    are probed, so unrelated sibling trees are never listed. A directory that
    matches is accepted without descending into it, because that source already
    brings its own subtree.
    """
    dir_only = source.endswith("/")
    segments = _compile_copy_glob_segments(source, label=label)
    total = len(segments)
    matches: list[str] = []
    # Depth-first work items: relative path, absolute path, active states, and
    # whether every segment consumed so far was literal (a symlinked directory is
    # followed only inside such a prefix).
    pending: list[tuple[str, str, set[int], bool]] = [
        ("", root_real, _epsilon_closure({0}, segments), True)
    ]
    while pending:
        rel_dir, dir_abs, states, literal_prefix = pending.pop()
        for name, next_states, wildcard in _matching_children(dir_abs, states, segments):
            rel = f"{rel_dir}/{name}" if rel_dir else name
            child = os.path.join(dir_abs, name)
            child_st = _lstat_entry(child)
            if child_st is None:
                continue
            is_link = stat.S_ISLNK(child_st.st_mode)
            is_dir = stat.S_ISDIR(child_st.st_mode)
            if total in next_states:
                if is_link:
                    # A matched source that is itself a symlink cannot be staged into
                    # the build context. A directory-only pattern first lets a link to
                    # a file or to nothing simply not match.
                    if not dir_only:
                        raise symlinked_source_error(rel, label=label)
                    target_st = _contained_symlink_target(root_real, rel, child, label=label)
                    if target_st is not None and stat.S_ISDIR(target_st.st_mode):
                        raise symlinked_source_error(rel, label=label)
                    continue
                if not dir_only or is_dir:
                    matches.append(rel)
                continue
            if is_dir:
                pending.append((rel, child, next_states, literal_prefix and not wildcard))
                continue
            if is_link and literal_prefix and not wildcard:
                # A symlinked directory is followed only when the pattern names it
                # literally and it stays inside the copied tree; crossing a wildcard
                # never follows one.
                target_st = _contained_symlink_target(root_real, rel, child, label=label)
                if target_st is not None and stat.S_ISDIR(target_st.st_mode):
                    pending.append((rel, child, next_states, True))
    matches.sort(key=os.fsencode)
    return matches


def _matching_children(
    dir_abs: str, states: set[int], segments: Sequence[_GlobSegment]
) -> Iterator[tuple[str, set[int], bool]]:
    """Yield ``(name, next_states, wildcard)`` for every child name that advances a match.

    While every active state names a literal segment, only those unique names are
    visited, so an unrelated sibling tree such as ``node_modules`` is never listed,
    entered, or failed on when it is unreadable. Otherwise the directory is listed
    once and a name no state consumes is dropped before any ``lstat``. ``wildcard``
    reports whether a wildcard state consumed the name, which decides whether a
    symlinked directory below it may be followed.
    """
    total = len(segments)
    literal_names: set[str] = set()
    has_wildcard_state = False
    for state in states:
        if state == total:
            continue
        segment = segments[state]
        if isinstance(segment, str) and segment != "**":
            literal_names.add(segment)
        else:
            has_wildcard_state = True
    if has_wildcard_state:
        with os.scandir(dir_abs) as scan:
            names = [entry.name for entry in scan]
    else:
        names = list(literal_names)
    for name in names:
        next_states, wildcard = _advance_glob_states(states, segments, name)
        if next_states:
            yield name, next_states, wildcard


def _advance_glob_states(
    states: set[int], segments: Sequence[_GlobSegment], name: str
) -> tuple[set[int], bool]:
    """Consume one path segment and close over the zero-width ``**`` transitions.

    ``**`` consumes the segment and stays available for deeper paths, so it never
    advances past itself. The returned flag says whether any state that consumed
    the name was a wildcard.
    """
    total = len(segments)
    advanced: set[int] = set()
    wildcard = False
    for state in states:
        if state == total:
            continue
        segment = segments[state]
        if segment == "**":
            advanced.add(state)
            wildcard = True
        elif isinstance(segment, str):
            if segment == name:
                advanced.add(state + 1)
        elif segment.fullmatch(name):
            advanced.add(state + 1)
            wildcard = True
    return _epsilon_closure(advanced, segments), wildcard


def _lstat_entry(path: str) -> os.stat_result | None:
    """``lstat`` a traversal candidate, treating a vanished entry as absent."""
    try:
        return os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _contained_symlink_target(
    root_real: str, rel_posix: str, link_path: str, *, label: str
) -> os.stat_result | None:
    """Validate a symlink on the traversal path and return the target's stat.

    Returns ``None`` when the target is missing, which is how a dangling link fails
    to advance a match. Containment is checked first, so a link that leaves the
    copied tree fails closed instead of being skipped.
    """
    path = Path(link_path)
    validate_intra_tree_symlink(root_real, rel_posix, path, os.readlink(path), label=label)
    try:
        return os.stat(path)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _directory_state(
    rules: tuple[_CompiledIgnoreRule, ...],
    rel_posix: str,
    name: str,
    parent_matched: tuple[bool, ...],
) -> tuple[tuple[bool, ...], bool, int]:
    """Return ``(matched, ignored, last_exclusion)`` for a directory.

    Every rule is evaluated, so ``matched`` records exactly which rules matched an
    ancestor: skipping a rule whose parent did not match mis-orders rules such as
    ``a``, ``!a/b``, ``a`` where the trailing exclusion must win again.
    """
    matched = list(parent_matched)
    ignored = False
    last_exclusion = -1
    for index, rule in enumerate(rules):
        if matched[index] or rule.matches(rel_posix, name, is_dir=True):
            matched[index] = True
            ignored = not rule.negated
            if not rule.negated:
                last_exclusion = index
    return tuple(matched), ignored, last_exclusion


def _file_is_ignored(
    rules: tuple[_CompiledIgnoreRule, ...],
    rel_posix: str,
    name: str,
    parent_matched: tuple[bool, ...],
) -> bool:
    """Return whether ordered last-match-wins rules exclude a non-directory entry."""
    ignored = False
    for index, rule in enumerate(rules):
        # A rule that matched an ancestor applies to this file; otherwise only a
        # rule that would actually flip the current state needs evaluating.
        applies = parent_matched[index] or (
            rule.negated == ignored and rule.matches(rel_posix, name, is_dir=False)
        )
        if applies:
            ignored = not rule.negated
    return ignored


def _prefix_reaches_below(
    prefix_segments: tuple[re.Pattern[str] | None, ...], dir_segments: tuple[str, ...]
) -> bool:
    """Whether a root-anchored rule's fixed prefix still admits a strict descendant."""
    for prefix, segment in zip(prefix_segments, dir_segments, strict=False):
        if prefix is None:
            return True
        if prefix.match(segment) is None:
            return False
    return len(prefix_segments) > len(dir_segments)


def _negation_may_match_descendant(
    rules: tuple[_CompiledIgnoreRule, ...], last_exclusion_index: int, dir_segments: tuple[str, ...]
) -> bool:
    """Whether a later ``!`` rule can still match strictly below this directory.

    Only negations after ``last_exclusion_index`` (the last exclusion that applied here) can
    re-include anything, and only if their fixed prefix agrees with this directory
    or reaches into it through ``**``. Otherwise the whole subtree is excluded and
    safe to prune without reading it.
    """
    for index in range(last_exclusion_index + 1, len(rules)):
        rule = rules[index]
        if not rule.negated:
            continue
        if not rule.root_anchored or _prefix_reaches_below(rule.prefix_segments, dir_segments):
            return True
    return False


def _scan_directory(
    directory: Path,
    rel_dir: str,
    parent_matched: tuple[bool, ...],
    rules: tuple[_CompiledIgnoreRule, ...],
    entries: list[tuple[str, Path, os.stat_result]],
) -> None:
    """Append selected entries below ``directory`` depth-first, echoing kept ancestors.

    An excluded directory is read only when a later negation can still match a
    descendant; a subtree with no possible re-inclusion is never entered. It is
    emitted, with its real ``lstat`` metadata, only when at least
    one descendant is selected — never as an empty excluded directory.
    """
    with os.scandir(directory) as scan:
        children = list(scan)
    for child in children:
        rel_posix = f"{rel_dir}/{child.name}" if rel_dir else child.name
        child_path = Path(child.path)
        child_st = child.stat(follow_symlinks=False)
        if not stat.S_ISDIR(child_st.st_mode):
            if not _file_is_ignored(rules, rel_posix, child.name, parent_matched):
                entries.append((rel_posix, child_path, child_st))
            continue
        matched, ignored, last_exclusion = _directory_state(
            rules, rel_posix, child.name, parent_matched
        )
        descend = not ignored or _negation_may_match_descendant(
            rules, last_exclusion, tuple(rel_posix.split("/"))
        )
        if not descend:
            continue
        entries_before = len(entries)
        _scan_directory(child_path, rel_posix, matched, rules, entries)
        if not ignored or len(entries) > entries_before:
            entries.append((rel_posix, child_path, child_st))


def iter_tree_entries(
    root: Path, ignore: tuple[str, ...]
) -> list[tuple[str, Path, os.stat_result]]:
    """List every selected entry under ``root``, sorted by relative POSIX path bytes.

    Ordered ignore rules decide inclusion (last match wins). Excluded directories
    are pruned unless a later negation can match below them; when they are read,
    they appear only if a descendant is selected. Each entry carries the real
    ``lstat`` result, so mode bits of synthesized ancestors survive staging, and
    unreadable directories that must be read propagate ``OSError`` rather than
    silently truncating the tree.
    """
    rules = _compile_ignore_rules(ignore)
    entries: list[tuple[str, Path, os.stat_result]] = []
    _scan_directory(Path(root), "", (False,) * len(rules), rules, entries)
    entries.sort(key=lambda entry: os.fsencode(entry[0]))
    return entries


def validate_tree_selection(
    src_root: Path,
    selection: Sequence[tuple[str, Path, os.stat_result]],
    *,
    label: str,
) -> set[str]:
    """Validate one tree's entries against its own root and return their relative paths."""
    selected: set[str] = set()
    root_real = os.path.realpath(src_root)
    for rel_posix, entry_path, entry_st in selection:
        if stat.S_ISLNK(entry_st.st_mode):
            validate_intra_tree_symlink(
                root_real, rel_posix, entry_path, os.readlink(entry_path), label=label
            )
        elif not (stat.S_ISDIR(entry_st.st_mode) or stat.S_ISREG(entry_st.st_mode)):
            raise ValueError(f"Unsupported file type for {label} staging: {entry_path}")
        selected.add(rel_posix)
    return selected


def stage_directory_tree(
    src_root: Path,
    dst_root: Path,
    ignore: tuple[str, ...],
    *,
    label: str = "copy()",
    entries: Sequence[tuple[str, Path, os.stat_result]] | None = None,
    dirs_exist_ok: bool = False,
) -> None:
    """Stage exactly the entries ``iter_tree_entries`` selects into ``dst_root``.

    The selection is computed once and then enforced by a pure membership
    callback, so staging and hashing agree by construction and the callback needs
    no ``lstat`` or regex work. ``entries`` lets a caller that already walked the
    tree (for collision analysis or hashing) reuse that selection instead of
    walking it again; omitted, the walk happens here. Every selected symlink is
    containment-validated and any selected special file is rejected before
    ``shutil.copytree`` runs, which also keeps native ``copystat`` ordering for
    read-only directories. ``dirs_exist_ok`` merges into an existing destination,
    which a context-root copy needs. Materialized symlinks inside ``dst_root`` are
    re-validated after copying so a selected path replaced by an escaping symlink
    mid-copy still fails closed.
    """
    selection = iter_tree_entries(src_root, ignore) if entries is None else entries
    selected = validate_tree_selection(src_root, selection, label=label)

    src = os.fspath(src_root)

    def _ignore_unselected(directory: str, names: list[str]) -> set[str]:
        rel_dir = os.path.relpath(directory, src)
        prefix = "" if rel_dir == "." else f"{Path(rel_dir).as_posix()}/"
        return {name for name in names if f"{prefix}{name}" not in selected}

    existing_mode: int | None = None
    if dirs_exist_ok:
        try:
            existing_mode = stat.S_IMODE(os.lstat(dst_root).st_mode)
        except FileNotFoundError:
            existing_mode = None

    try:
        shutil.copytree(
            src_root,
            dst_root,
            symlinks=True,
            ignore=_ignore_unselected,
            dirs_exist_ok=dirs_exist_ok,
        )
    finally:
        if existing_mode is not None:
            # shutil.copytree(dirs_exist_ok=True) copies stat bits onto dst_root,
            # which would widen a private 0700 temp context root to the host mode.
            os.chmod(dst_root, existing_mode)

    dst_real = os.path.realpath(dst_root)
    for rel_posix, staged_path, staged_st in iter_tree_entries(dst_root, ()):
        if stat.S_ISLNK(staged_st.st_mode):
            validate_intra_tree_symlink(
                dst_real, rel_posix, staged_path, os.readlink(staged_path), label=label
            )


type ContextFallbackReason = Literal[
    "missing_context_dir",
    "path_conflict",
    "ignore_conflict",
    "dockerfile_reserved",
    "root_exclusivity",
]

FALLBACK_MISSING_CONTEXT_DIR: Final[ContextFallbackReason] = "missing_context_dir"
FALLBACK_PATH_CONFLICT: Final[ContextFallbackReason] = "path_conflict"
FALLBACK_IGNORE_CONFLICT: Final[ContextFallbackReason] = "ignore_conflict"
FALLBACK_DOCKERFILE_RESERVED: Final[ContextFallbackReason] = "dockerfile_reserved"
FALLBACK_ROOT_EXCLUSIVITY: Final[ContextFallbackReason] = "root_exclusivity"


def context_relative_path(source: str) -> str:
    """Normalize an explicit-root source spelling into a repository-relative path.

    The caller's source is already validated as a relative path inside the
    context root, so only the spelling differs: ``"."``, ``"./"``, empty
    segments, and trailing separators all denote the root itself (``""``), and
    ``"./web/"`` or ``"web"`` both denote ``"web"``.
    """
    return "/".join(segment for segment in source.split("/") if segment not in ("", "."))


def context_paths_overlap(left: str, right: str) -> bool:
    """Whether two context-relative paths name the same entry or nest one inside the other.

    The context root (``""``) contains every path, so it overlaps all of them.
    """
    left_path, right_path = PurePosixPath(left), PurePosixPath(right)
    return left_path.is_relative_to(right_path) or right_path.is_relative_to(left_path)


@dataclass(frozen=True, slots=True)
class PreservedAncestor:
    """One directory ``COPY --parents`` carries above a source.

    ``relative_path`` is the ancestor's context-relative path and ``mode`` its
    permission bits on disk, which is what BuildKit copies into the image.
    """

    relative_path: str
    mode: int


def preserved_ancestors(path: Path, preserved: str) -> tuple[PreservedAncestor, ...]:
    """The strict directory ancestors a ``COPY --parents`` source carries, shallowest first.

    ``path`` is the source on disk and ``preserved`` its normalized
    context-relative path. BuildKit creates every directory between the context
    root and the source in the image with the mode that directory has in the
    build context, so identity and staging both need that chain. The source's own
    mode is hashed and staged with the source, so it is not repeated here. Modes
    are read through symlinked ancestors, matching the directory a context path
    resolves to.
    """
    segments = preserved.split("/")
    current = path.parent
    ancestors: list[PreservedAncestor] = []
    for depth in range(len(segments) - 1, 0, -1):
        st = os.stat(current)
        ancestors.append(PreservedAncestor("/".join(segments[:depth]), stat.S_IMODE(st.st_mode)))
        current = current.parent
    ancestors.reverse()
    return tuple(ancestors)


@dataclass(frozen=True, slots=True)
class ContextSource:
    """One local source offered for staging inside an isolated build context.

    ``context_root`` is the real path of the explicit host root the source was
    resolved against, or ``None`` when the caller gave no root and the source
    must keep a synthetic ``ctx_<sha256>`` path. ``relative_path`` is the
    source's normalized path inside that root (``""`` is the root itself) and
    ``entries`` is the selection ``iter_tree_entries`` made once for a directory
    source, reused for collision analysis and staging. ``ancestors`` is the
    directory chain a ``COPY --parents`` source carries, empty for a flat copy.
    """

    real_path: str
    context_root: str | None
    relative_path: str
    is_dir: bool
    entries: tuple[tuple[str, Path, os.stat_result], ...] = ()
    ancestors: tuple[PreservedAncestor, ...] = ()


@dataclass(frozen=True, slots=True)
class ContextPlacement:
    """Where one offered source lands inside the isolated build context.

    ``destination`` is the source's normalized repository-relative path, or
    ``None`` when the source falls back to a synthetic ``ctx_<sha256>`` path for
    ``fallback_reason``. ``writes_content`` is ``False`` for a placement whose
    destination already holds exactly this selection, so staging reuses those
    bytes instead of copying them a second time.
    """

    destination: str | None
    writes_content: bool
    fallback_reason: ContextFallbackReason | None = None


@dataclass(frozen=True, slots=True)
class ContextLayout:
    """The context-relative layout a build's local sources were assigned."""

    placements: tuple[ContextPlacement, ...]

    @property
    def relative_source_count(self) -> int:
        """How many sources keep their repository-relative path."""
        return sum(1 for placement in self.placements if placement.destination is not None)

    @property
    def fallback_source_count(self) -> int:
        """How many sources fall back to a synthetic ``ctx_<sha256>`` path."""
        return len(self.placements) - self.relative_source_count

    @property
    def fallback_reasons(self) -> tuple[ContextFallbackReason, ...]:
        """Sorted unique fallback reason codes, the bounded telemetry vocabulary."""
        reasons: set[ContextFallbackReason] = set()
        for placement in self.placements:
            if placement.fallback_reason is not None:
                reasons.add(placement.fallback_reason)
        return tuple(sorted(reasons))

    def staging_order(self) -> tuple[tuple[int, ContextPlacement], ...]:
        """Placements in the order they must be staged.

        Repository-relative destinations go shallowest first, so an ancestor's
        copy lands before the descendants it covers, and all of them land before
        a synthetic name is allocated, so no generated name can collide with a
        real repository path. The sort is stable, so placements at the same
        depth and path keep the caller's layer order.
        """
        relative: list[tuple[int, str, ContextPlacement]] = []
        fallback: list[tuple[int, ContextPlacement]] = []
        for index, placement in enumerate(self.placements):
            if placement.destination is None:
                fallback.append((index, placement))
            else:
                relative.append((index, placement.destination, placement))
        relative.sort(key=lambda entry: (_context_depth(entry[1]), entry[1]))
        return tuple((index, placement) for index, _destination, placement in relative) + tuple(
            fallback
        )


def strict_prefixes(path: str) -> tuple[str, ...]:
    """Every strict whole-segment prefix of a normalized relative path, shallowest first.

    The context root (``""``) precedes every non-empty path and a path is never
    its own prefix: ``"" -> ()``, ``"a" -> ("",)``,
    ``"a/b/c" -> ("", "a", "a/b")``.
    """
    if not path:
        return ()
    segments = path.split("/")
    return tuple("/".join(segments[:depth]) for depth in range(len(segments)))


class _SelectionIndex:
    """One source's selected tree entries, ordered only when a coverage check asks.

    Coverage checks compare an ancestor's subtree with a descendant's selection.
    Sorting on first use keeps builds whose sources never nest from paying for an
    order they never query, and turns each later directory check into a binary
    search plus a scan of just the subtree being compared.
    """

    __slots__ = ("_ordered", "entries")

    def __init__(self, entries: frozenset[str]) -> None:
        self.entries = entries
        self._ordered: tuple[str, ...] | None = None

    def subtree_equals(self, subpath: str, other: _SelectionIndex) -> bool:
        """Whether the entries below ``subpath`` are exactly ``other``'s, rebased onto it.

        Callers check that ``subpath`` is one of this source's own entries first.
        Entries below it are contiguous once sorted, so the comparison starts at
        the first entry at or after ``subpath/`` and stops at the first one that
        leaves that subtree.
        """
        if self._ordered is None:
            self._ordered = tuple(sorted(self.entries))
        prefix = f"{subpath}/"
        position = bisect_left(self._ordered, prefix)
        matched = 0
        while position < len(self._ordered):
            entry = self._ordered[position]
            if not entry.startswith(prefix):
                break
            if entry[len(prefix) :] not in other.entries:
                return False
            matched += 1
            position += 1
        return matched == len(other.entries)


def plan_context_layout(
    sources: Sequence[ContextSource], *, embed_dockerfile: bool
) -> ContextLayout:
    """Assign each local source a repository-relative path inside the build context.

    A source keeps the path it has in its ``context_dir`` only when every other
    source in the build agrees about what that path holds: the same real root,
    the same kind, exactly the same selected entries, or a strict subtree that
    the descendant's own selection reproduces, and the same mode on every
    preserved ancestor directory they share. Anything ambiguous falls back to a
    synthetic ``ctx_<sha256>`` path, because a wrong guess would ship the wrong
    bytes, modes, or ``COPY .`` visibility.

    ``embed_dockerfile`` reserves the context root and the root-level
    ``Dockerfile``, ``.dockerignore``, and ``.containerignore`` paths because
    an embedded-Dockerfile build writes its generated Dockerfile at the root
    and classic builders read root ignorefiles from the context directory. Names
    are compared case-folded, since the staged destination may sit on a
    case-insensitive filesystem. Nested paths such as ``any/Dockerfile`` or
    ``any/.dockerignore`` do not collide and keep their path.

    Args:
        sources: Every local source the build must place, in layer order.
        embed_dockerfile: Whether the rendered Dockerfile is written into the
            context root, which reserves that path and its own name.

    Returns:
        One placement per source, parallel to ``sources``.
    """
    selections = tuple(
        _SelectionIndex(frozenset(relative for relative, _path, _stat in source.entries))
        for source in sources
    )
    destinations: list[str | None] = []
    reasons: list[ContextFallbackReason | None] = []
    for source in sources:
        if source.context_root is None:
            destinations.append(None)
            reasons.append(FALLBACK_MISSING_CONTEXT_DIR)
        elif embed_dockerfile and _reserves_dockerfile_path(source.relative_path):
            destinations.append(None)
            reasons.append(FALLBACK_DOCKERFILE_RESERVED)
        else:
            destinations.append(source.relative_path)
            reasons.append(None)

    relative = [index for index, destination in enumerate(destinations) if destination is not None]
    for index, reason in _first_conflict_per_source(sources, selections, relative).items():
        # A conflict is symmetric: each side stages its own synthetic copy rather
        # than guessing what the other side meant.
        destinations[index] = None
        reasons[index] = reason

    if any(reason is not None for reason in reasons):
        # ``COPY .`` must never capture a synthetic sibling, so the context root
        # falls back as soon as anything else in the build does.
        for index, source in enumerate(sources):
            if reasons[index] is None and source.relative_path == "":
                destinations[index] = None
                reasons[index] = FALLBACK_ROOT_EXCLUSIVITY

    writes = _context_writers(sources, selections, destinations)
    return ContextLayout(
        placements=tuple(
            ContextPlacement(
                destination=destinations[index],
                writes_content=writes[index],
                fallback_reason=reasons[index],
            )
            for index in range(len(sources))
        ),
    )


type _DestinationKey = tuple[str, str | None, bool, frozenset[str]]
type _SourceSignature = tuple[str, str | None, bool, frozenset[str], tuple[PreservedAncestor, ...]]


@dataclass(slots=True)
class _AncestorModes:
    """The earliest mode one case-folded preserved-ancestor path carries, and its first rival.

    ``first_group`` is the earliest source at this path and ``second_group`` the
    earliest source carrying a different mode. A third distinct mode never offers
    an earlier disagreement than these two slots hold, so every later source can
    find its earliest mode-disagreeing partner from them alone.
    """

    first_mode: int
    first_group: int
    second_group: int | None = None


def _first_conflict_per_source(
    sources: Sequence[ContextSource],
    selections: Sequence[_SelectionIndex],
    relative: Sequence[int],
) -> dict[int, ContextFallbackReason]:
    """Name the first conflicting pair that makes each repository-relative source fall back.

    Only three relationships can conflict: two paths equal or nesting once
    case-folded, and two sources whose shared preserved ancestor carries a
    different mode. Indexing those relationships makes the work proportional to
    the conflicts present rather than to the square of the source count, and the
    earliest witnessing pair per source keeps the reason precedence the pair
    scan produced.

    Sources with the same signature are interchangeable for conflict analysis and
    are collapsed first, so repeated copies of one source never produce pairs of
    their own.
    """
    groups: dict[_SourceSignature, int] = {}
    members: list[list[int]] = []
    captains: list[int] = []
    destination_ids: dict[_DestinationKey, int] = {}
    # Groups that share a destination key differ only in preserved ancestors,
    # which the same-path branch of the conflict check never consults.
    groups_by_destination: list[list[int]] = []
    for index in relative:
        source = sources[index]
        destination_key: _DestinationKey = (
            source.relative_path,
            source.context_root,
            source.is_dir,
            selections[index].entries,
        )
        destination_id = destination_ids.get(destination_key)
        if destination_id is None:
            destination_id = len(groups_by_destination)
            destination_ids[destination_key] = destination_id
            groups_by_destination.append([])
        signature = (*destination_key, source.ancestors)
        group = groups.get(signature)
        if group is None:
            group = len(members)
            groups[signature] = group
            members.append([])
            # Sources arrive in layer order, so the first member is the group's
            # earliest index and the one pair ordering is measured from.
            captains.append(index)
            groups_by_destination[destination_id].append(group)
        members[group].append(index)

    by_folded_path: dict[str, list[int]] = {}
    for destination_id, group_ids in enumerate(groups_by_destination):
        folded = sources[captains[group_ids[0]]].relative_path.casefold()
        by_folded_path.setdefault(folded, []).append(destination_id)

    candidates: set[tuple[int, int]] = set()

    def add_candidate(left: int, right: int) -> None:
        if left != right:
            candidates.add((left, right) if left < right else (right, left))

    # Every group in one case-folded bucket conflicts with every group outside
    # its own destination key, so each group needs only its earliest such partner.
    for bucket in by_folded_path.values():
        if len(bucket) < 2:
            continue
        first = bucket[0]
        for destination_id in bucket:
            partner_id = bucket[1] if destination_id == first else first
            partner = groups_by_destination[partner_id][0]
            for group in groups_by_destination[destination_id]:
                add_candidate(group, partner)

    # A strict folded prefix covers both real nesting and case-folded spellings
    # such as ``"ß"`` and ``"SS/file"``.
    for group, captain in enumerate(captains):
        folded = sources[captain].relative_path.casefold()
        for prefix in strict_prefixes(folded):
            for destination_id in by_folded_path.get(prefix, ()):
                for ancestor in groups_by_destination[destination_id]:
                    add_candidate(ancestor, group)

    modes: dict[str, _AncestorModes] = {}
    for group, captain in enumerate(captains):
        for ancestor in sources[captain].ancestors:
            key = ancestor.relative_path.casefold()
            slot = modes.get(key)
            if slot is None:
                modes[key] = _AncestorModes(ancestor.mode, group)
            elif ancestor.mode == slot.first_mode:
                continue
            elif slot.second_group is None:
                slot.second_group = group

    for group, captain in enumerate(captains):
        for ancestor in sources[captain].ancestors:
            slot = modes[ancestor.relative_path.casefold()]
            partner = slot.second_group if ancestor.mode == slot.first_mode else slot.first_group
            if partner is not None:
                add_candidate(group, partner)

    best: dict[int, tuple[tuple[int, int], ContextFallbackReason]] = {}
    for left, right in candidates:
        left_captain, right_captain = captains[left], captains[right]
        reason = _context_conflict(
            sources[left_captain],
            selections[left_captain],
            sources[right_captain],
            selections[right_captain],
        )
        if reason is None:
            continue
        witness = (
            (left_captain, right_captain)
            if left_captain < right_captain
            else (right_captain, left_captain)
        )
        for group in (left, right):
            current = best.get(group)
            if current is None or witness < current[0]:
                best[group] = (witness, reason)

    fallbacks: dict[int, ContextFallbackReason] = {}
    for group, (_witness, reason) in best.items():
        for index in members[group]:
            fallbacks[index] = reason
    return fallbacks


def _context_conflict(
    left: ContextSource,
    left_selection: _SelectionIndex,
    right: ContextSource,
    right_selection: _SelectionIndex,
) -> ContextFallbackReason | None:
    """Return why two repository-relative sources cannot share a context, if they cannot."""
    if left.relative_path == right.relative_path:
        if left.context_root != right.context_root or left.is_dir != right.is_dir:
            return FALLBACK_PATH_CONFLICT
        return (
            None if left_selection.entries == right_selection.entries else FALLBACK_IGNORE_CONFLICT
        )

    if _strict_subpath(left.relative_path, right.relative_path) is not None:
        ancestor, ancestor_selection = left, left_selection
        descendant, descendant_selection = right, right_selection
    elif _strict_subpath(right.relative_path, left.relative_path) is not None:
        ancestor, ancestor_selection = right, right_selection
        descendant, descendant_selection = left, left_selection
    else:
        if _case_fold_collides(left.relative_path, right.relative_path) or (
            _ancestor_metadata_conflict(left, right)
        ):
            return FALLBACK_PATH_CONFLICT
        return None

    if ancestor.context_root != descendant.context_root or not ancestor.is_dir:
        return FALLBACK_PATH_CONFLICT
    if _covers(ancestor, ancestor_selection, descendant, descendant_selection):
        return None
    return FALLBACK_IGNORE_CONFLICT


def _ancestor_metadata_conflict(left: ContextSource, right: ContextSource) -> bool:
    """Whether two sources disagree about a shared preserved ancestor's mode.

    Two disjoint sources from different host roots can name one context-relative
    ancestor path with different directory modes, and staging can materialize
    only one of them. Falling back keeps the staged image honest instead of
    shipping whichever mode happened to stage first. Names are case-folded for
    the same case-insensitive-destination reason as ``_case_fold_collides``.
    """
    left_modes = {ancestor.relative_path.casefold(): ancestor.mode for ancestor in left.ancestors}
    for ancestor in right.ancestors:
        mode = left_modes.get(ancestor.relative_path.casefold())
        if mode is not None and mode != ancestor.mode:
            return True
    return False


def _covers(
    ancestor: ContextSource,
    ancestor_selection: _SelectionIndex,
    descendant: ContextSource,
    descendant_selection: _SelectionIndex,
) -> bool:
    """Whether ``ancestor``'s staged tree already holds exactly ``descendant``'s selection."""
    if not ancestor.is_dir:
        return False
    subpath = _strict_subpath(ancestor.relative_path, descendant.relative_path)
    if subpath is None or subpath not in ancestor_selection.entries:
        return False
    if not descendant.is_dir:
        return True
    return ancestor_selection.subtree_equals(subpath, descendant_selection)


def _context_writers(
    sources: Sequence[ContextSource],
    selections: Sequence[_SelectionIndex],
    destinations: Sequence[str | None],
) -> list[bool]:
    """Mark which placements must write, so identical and covered selections stage once."""
    writes = [True] * len(sources)
    staged: dict[str, int] = {}
    order = sorted(
        (
            (index, destination)
            for index, destination in enumerate(destinations)
            if destination is not None
        ),
        key=lambda entry: (_context_depth(entry[1]), entry[1]),
    )
    for index, destination in order:
        covered = destination in staged
        if not covered:
            # A covering source must itself sit at a strict ancestor path, so only
            # those destinations can already hold this selection.
            for prefix in strict_prefixes(destination):
                ancestor = staged.get(prefix)
                if ancestor is not None and _covers(
                    sources[ancestor], selections[ancestor], sources[index], selections[index]
                ):
                    covered = True
                    break
        writes[index] = not covered
        staged[destination] = index
    return writes


_EMBEDDED_RESERVED_TOP_LEVEL_NAMES: Final[frozenset[str]] = frozenset(
    {"dockerfile", ".dockerignore", ".containerignore"}
)


def _reserves_dockerfile_path(relative_path: str) -> bool:
    """Whether this path collides with an embedded Dockerfile or root ignorefile."""
    return (
        relative_path == ""
        or relative_path.split("/", 1)[0].casefold() in _EMBEDDED_RESERVED_TOP_LEVEL_NAMES
    )


def _context_depth(relative_path: str) -> int:
    """Directory depth of a normalized relative path, with ``""`` at the root."""
    return 0 if not relative_path else relative_path.count("/") + 1


def _strict_subpath(ancestor: str, descendant: str) -> str | None:
    """Return ``descendant`` relative to a strict segment-wise ``ancestor``, if nested."""
    if not ancestor:
        return descendant or None
    if descendant.startswith(f"{ancestor}/"):
        return descendant[len(ancestor) + 1 :]
    return None


def _case_fold_collides(left: str, right: str) -> bool:
    """Whether two distinct relative paths could land on one destination when case-folded."""
    return left != right and context_paths_overlap(left.casefold(), right.casefold())


def hash_source_into(
    path: str,
    h: Hasher,
    *,
    ignore: tuple[str, ...] = (),
    label: str = "copy()",
    include_root_mode: bool = False,
) -> bool:
    """Hash a regular file or a directory tree into ``h``; return whether it is a directory.

    Symlinks inside a copied directory are hashed as links after containment is
    validated; a symlinked source root is rejected because staging would reproduce
    a link pointing outside the build context. The kind is reported from the same
    ``lstat`` that hashes the source, so canonical identity costs no extra syscall
    and opens no stat race window.
    """
    p = Path(path)
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"{label} source '{path}' does not exist. "
            f"The file must exist at spec construction time for content hashing."
        ) from None

    if stat.S_ISLNK(st.st_mode):
        raise symlinked_source_error(path, label=label)

    is_dir = stat.S_ISDIR(st.st_mode)
    if not is_dir and not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Unsupported file type for {label} hashing: {path}")

    if is_dir:
        if include_root_mode:
            # ``COPY --parents dir /dest/`` places ``dir`` itself in the image,
            # including its mode. A flat copy places only its contents, so the
            # default remains independent of the host root's mode and umask.
            hash_entry(h, rel_path="", full_path=p, st=st, label=label)
        else:
            h.update(b"D")
            h.update(frame(b""))
    else:
        hash_entry(h, rel_path="", full_path=p, st=st, label=label)
    if not is_dir:
        return False

    root_real = os.path.realpath(p)
    for rel, entry_path, entry_st in iter_tree_entries(p, ignore):
        if stat.S_ISLNK(entry_st.st_mode):
            validate_intra_tree_symlink(
                root_real, rel, entry_path, os.readlink(entry_path), label=label
            )
        hash_entry(h, rel_path=rel, full_path=entry_path, st=entry_st, label=label)
    return True


def hash_path(path: str, *, ignore: tuple[str, ...] = (), label: str = "copy()") -> str:
    """Compute a length-framed, mode-aware sha256 of a file or directory tree."""
    h = hashlib.sha256()
    hash_source_into(path, h, ignore=ignore, label=label)
    return h.hexdigest()


def _hash_source(
    src: str,
    *,
    ignore: tuple[str, ...],
    context_dir: str | None = None,
    label: str = "copy()",
    preserved: str | None = None,
) -> tuple[bytes, bool]:
    """Digest one source in isolation and report whether it is a directory.

    ``preserved`` is the context-relative path a ``COPY --parents`` source keeps
    in the image; each ancestor directory's path and mode then join the digest
    because BuildKit carries them into the image too. ``None`` is a flat copy,
    whose identity never depends on host parent directories or their modes.
    """
    h = hashlib.sha256()
    host_path = resolve_copy_host_path(src, context_dir, label=label)
    is_dir = hash_source_into(
        str(host_path), h, ignore=ignore, label=label, include_root_mode=preserved is not None
    )
    if preserved is not None:
        # ``COPY --parents`` also places every ancestor directory, each with its
        # own mode, so a mode edit anywhere on the chain changes the identity.
        # Hashed after the source so a missing source keeps its own diagnostic.
        for ancestor in preserved_ancestors(host_path, preserved):
            h.update(b"A")
            h.update(struct.pack(">I", ancestor.mode))
            h.update(frame(os.fsencode(ancestor.relative_path)))
    return h.digest(), is_dir


@dataclass(frozen=True)
class CopySourceHash:
    """A source set's content digest plus each source's directory kind and digest."""

    digest: str
    src_is_dir: tuple[bool, ...]
    src_hashes: tuple[str, ...] = ()


def _combine_source_digests(
    sources: Sequence[tuple[str, bytes, bool]], *, parents: bool = False
) -> str:
    """Combine per-source digests under length-framed canonical identities.

    A single ``parents=False`` source is the whole copy, so its digest is that
    source's content digest alone (what ``hash_path()`` returns). Multiple
    sources must be told apart by content, basename, and order, so each
    contributes its canonical identity; each content digest is a fixed 32 bytes,
    so it needs no framing. A ``parents=True`` copy always frames the relative
    path, even for one source, because the image layout depends on it.

    Both construction-time hashing and build-time re-verification of staged
    sources combine here, which is what makes their framing identical by
    construction for relocated copies.
    """
    if len(sources) == 1 and not parents:
        return sources[0][1].hex()
    h = hashlib.sha256()
    for src, digest, is_dir in sources:
        h.update(
            frame(
                os.fsencode(canonical_copy_src(src, is_dir=is_dir, is_glob=False, parents=parents))
            )
        )
        h.update(digest)
    return h.hexdigest()


def hash_copy_sources(
    paths: Sequence[str],
    *,
    ignore: tuple[str, ...] = (),
    context_dir: str | None = None,
    label: str = "copy()",
    parents: bool = False,
) -> CopySourceHash:
    """Hash one or more sources, capturing each source's directory kind and digest.

    ``context_dir`` resolves every source against an explicit build-context root;
    the recorded identity stays the context-relative source, so identical trees
    under different roots share a content hash. ``parents`` records the
    context-relative path in that identity, matching ``COPY --parents`` layout,
    and folds in the mode of every directory above the source, which that layout
    also places in the image.
    """
    sources = [
        (
            path,
            *_hash_source(
                path,
                ignore=ignore,
                context_dir=context_dir,
                label=label,
                preserved=context_relative_path(path) if parents else None,
            ),
        )
        for path in paths
    ]
    return CopySourceHash(
        digest=_combine_source_digests(sources, parents=parents),
        src_is_dir=tuple(is_dir for _, _, is_dir in sources),
        src_hashes=tuple(digest.hex() for _, digest, _ in sources),
    )


def hash_staged_copy_sources(
    pairs: Sequence[tuple[str, Path]], *, label: str = "copy()", parents: bool = False
) -> str:
    """Recompute a source set's hash over every byte in its staged paths.

    ``pairs`` holds each source as the caller wrote it beside the path it was
    staged to, so the canonical identity matches construction-time hashing for
    relocated sources while a changed source kind, content, order, or any
    over-staged excluded file still busts the comparison. A single-source
    ``parents=False`` copy is its own identity, so its staged content digest is
    compared directly; ``parents`` always frames the path and re-reads every
    preserved ancestor's mode from the staged tree, exactly as construction-time
    hashing did.
    """
    if len(pairs) == 1 and not parents:
        return hash_path(str(pairs[0][1]), label=label)
    sources = [
        (
            original_src,
            *_hash_source(
                str(staged_path),
                ignore=(),
                label=label,
                # The staged path may sit under a synthetic prefix, so the
                # preserved path (and therefore the ancestor count) comes from
                # the source the caller wrote, exactly as at construction time.
                preserved=context_relative_path(original_src) if parents else None,
            ),
        )
        for original_src, staged_path in pairs
    ]
    return _combine_source_digests(sources, parents=parents)


def staged_name(
    src: str,
    *,
    basename: str,
    is_dir: bool = False,
    src_hash: str | None = None,
    content_hash: str = "",
    ignore: tuple[str, ...] = (),
    duplicate_index: int = 0,
    parents_path: str | None = None,
) -> str:
    """Name a source under the staged build context, independent of host parents.

    Directories stage directly at ``ctx_<sha256>`` because Docker's
    ``COPY <dir> <dest>`` copies a directory's contents rather than its own
    basename, so relocating a scratch tree emits the exact same ``COPY`` line
    for BuildKit layer cache reuse. Files stage at ``ctx_<sha256>/<basename>``
    so ``COPY <file> /dest/`` and literal-glob escaping preserve the filename.

    Auto-hashed sources (``src_hash`` provided) are addressed by their per-source
    content digest, canonical identity, kind, and ignore patterns. Explicit-hash
    sources (``src_hash=None``) use the caller's ``content_hash`` under the same
    position-independent scheme so adding or removing unrelated stages or earlier
    layers never renames an untouched ``COPY`` source. When distinct host sources
    collide on the same base key within one build context, ``duplicate_index``
    deterministically disambiguates them without depending on host paths.

    A ``COPY --parents`` fallback passes the preserved ``parents_path``, which
    mixes a distinct domain marker into the same digest so it can never collide
    with a flat ``parents=False`` name for the same source. Its caller passes an
    empty ``basename`` because it nests the preserved path under the returned
    ``ctx_<sha256>`` prefix.
    """
    canonical = canonical_copy_src(src, is_dir=is_dir, is_glob=False)
    h = hashlib.sha256(b"containerspec.staged_name.v2\0")
    h.update(b"A" if src_hash is not None else b"E")
    h.update(b"D" if is_dir else b"F")
    h.update(frame(os.fsencode(src_hash if src_hash is not None else content_hash)))
    h.update(frame(os.fsencode(canonical)))
    h.update(struct.pack(">I", len(ignore)))
    for pat in ignore:
        h.update(frame(os.fsencode(pat)))
    if parents_path is not None:
        h.update(b"P")
        h.update(frame(os.fsencode(parents_path)))
    if duplicate_index:
        h.update(struct.pack(">Q", duplicate_index))
    digest = h.hexdigest()
    if is_dir or not basename or basename in (".", ".."):
        return f"ctx_{digest}"
    return f"ctx_{digest}/{basename}"


def _chmod_tree_dirs_topdown(root: str) -> None:
    """Make non-symlink directories at and under ``root`` owner-rwx without touching its parent."""
    with contextlib.suppress(OSError):
        root_st = os.lstat(root)
        if stat.S_ISDIR(root_st.st_mode):
            os.chmod(root, 0o700)

    for dirpath, dirnames, _filenames in os.walk(root, topdown=True, followlinks=False):
        for dirname in dirnames:
            child = os.path.join(dirpath, dirname)
            with contextlib.suppress(OSError):
                child_st = os.lstat(child)
                if stat.S_ISDIR(child_st.st_mode):
                    os.chmod(child, 0o700)


def remove_tree(path: str, *, event_prefix: str = "containerspec.context") -> None:
    """Remove a directory tree, repairing restricted permissions without following symlinks.

    Staged trees copy source mode bits, so read-only or unlistable (``0o000`` /
    ``0o111``) directories can make a plain ``rmtree`` fail. Repairs the failing
    entry and its parent (only inside ``path``) on ``PermissionError``, and if
    directory traversal itself failed (e.g. ``0o000``), runs one top-down
    directory permission repair pass and retries once. Anything still present
    afterwards is logged at ``WARNING``.
    """
    norm_root = Path(os.path.normpath(path))

    def _is_within_root(candidate: str) -> bool:
        return Path(os.path.normpath(candidate)).is_relative_to(norm_root)

    def _repair_and_retry(
        function: Callable[..., Any], failed_path: str, exc: BaseException
    ) -> None:
        """Restore owner access to the entry that failed and retry its removal once."""
        if not isinstance(exc, PermissionError):
            raise exc
        parent = os.path.dirname(failed_path)
        if (
            Path(os.path.normpath(failed_path)) != norm_root
            and _is_within_root(parent)
            and not os.path.islink(parent)
        ):
            # The root's parent is a shared temp directory, not ours to chmod.
            with contextlib.suppress(OSError):
                os.chmod(parent, 0o700)
        if not os.path.islink(failed_path):
            # chmod follows symlinks: changing the mode of a link would change what it
            # points at instead, and a link needs no permission of its own to unlink.
            with contextlib.suppress(OSError):
                os.chmod(failed_path, 0o700)
        if function is os.rmdir or function is os.unlink:
            function(failed_path)
        else:
            raise exc

    last_err: OSError | None = None
    try:
        shutil.rmtree(path, onexc=_repair_and_retry)
    except PermissionError:
        _chmod_tree_dirs_topdown(path)
        try:
            shutil.rmtree(path, onexc=_repair_and_retry)
        except OSError as retry_exc:
            last_err = retry_exc
    except OSError as exc:
        last_err = exc

    if os.path.lexists(path) or (
        last_err is not None and not isinstance(last_err, FileNotFoundError)
    ):
        logger.warning(
            f"{event_prefix}.cleanup_failed",
            extra={
                "path": path,
                "error": redact_text(str(last_err)) if last_err else "path still present",
            },
        )
        return
    logger.debug(f"{event_prefix}.cleaned", extra={"path": path})


async def remove_tree_async(
    path: str,
    *,
    event_prefix: str = "containerspec.context",
) -> None:
    """Remove ``path`` on a worker thread with a bounded caller wait.

    Absorbs repeated caller cancellation up to ``TREE_CLEANUP_TIMEOUT_SECONDS``
    so cleanup completes before returning in the common case. If a large or
    stalled filesystem takes longer, logs ``{event_prefix}.cleanup_slow`` and
    hands the running worker task off to background tracking so the caller is
    never hung indefinitely; only invoked once exclusive ownership of ``path``
    has passed to teardown (zero active borrowers).
    """
    clock = current_clock()
    started = clock.now()
    task = asyncio.create_task(asyncio.to_thread(remove_tree, path, event_prefix=event_prefix))
    completed, was_cancelled = await wait_absorbing_cancel(
        task, timeout=TREE_CLEANUP_TIMEOUT_SECONDS
    )
    if completed:
        task.result()
    else:
        elapsed = round(clock.now() - started, 3)
        logger.warning(
            f"{event_prefix}.cleanup_slow",
            extra={"path": path, "elapsed_seconds": elapsed},
        )
        track_abandoned_task(
            task,
            event=f"{event_prefix}.cleanup_failed",
            extra={"path": path},
        )
    if was_cancelled:
        raise asyncio.CancelledError


class StagingHandoff:
    """Single-owner handoff and borrow-lease tracker for a staged build-context directory.

    Worker threads cannot be interrupted on asyncio cancellation, so staging or
    export workers may outlive a cancelled ``build()`` call. Ownership transfers
    under a lock: whichever side finishes last (the caller's ``release()``, the
    staging worker, or the last borrowed export worker) removes the staged tree.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged_dir: str | None = None
        self._cancelled = False
        self._borrows = 0

    def stage(self, prepare_fn: Callable[[], tuple[str, str]]) -> tuple[str, str]:
        """Stage the build context, or remove it if the caller already gave up.

        A ``"."`` context path means nothing was staged — the working directory is
        the context — so there is nothing for either side to remove.
        """
        context_path, dockerfile = prepare_fn()
        if context_path == ".":
            return context_path, dockerfile
        with self._lock:
            if not self._cancelled:
                self._staged_dir = context_path
                return context_path, dockerfile
        remove_tree(context_path)
        return context_path, dockerfile

    def borrow(self, context_path: str) -> bool:
        """Acquire a lease on ``context_path`` so cleanup waits while a worker reads it."""
        with self._lock:
            if self._staged_dir == context_path and not self._cancelled:
                self._borrows += 1
                return True
            return False

    def unborrow(self) -> None:
        """Release a worker lease, removing the staged directory if the caller already released."""
        to_remove: str | None = None
        with self._lock:
            self._borrows -= 1
            if self._borrows == 0 and self._cancelled and self._staged_dir is not None:
                to_remove = self._staged_dir
                self._staged_dir = None
        if to_remove is not None:
            remove_tree(to_remove)

    def release(self) -> str | None:
        """Relinquish caller ownership and return the directory to remove if no borrows remain."""
        with self._lock:
            self._cancelled = True
            if self._borrows == 0 and self._staged_dir is not None:
                to_remove = self._staged_dir
                self._staged_dir = None
                return to_remove
            return None


_current_handoff: ContextVar[StagingHandoff | None] = ContextVar(
    "containerspec_staging_handoff", default=None
)


@contextlib.contextmanager
def bind_staging_handoff(handoff: StagingHandoff) -> Generator[None]:
    """Bind ``handoff`` to the active async context for ``run_with_context_lease``."""
    token = _current_handoff.set(handoff)
    try:
        yield
    finally:
        _current_handoff.reset(token)


class Lease(Protocol):
    """A resource leased to an in-flight worker so its cleanup follows the last user."""

    def acquire(self) -> bool:
        """Register a worker; ``False`` runs the worker without this lease."""
        ...

    def release(self) -> None:
        """Unregister a worker and run deferred cleanup if it was the last one."""
        ...


class _ContextLease:
    """Lease on the staged build context managed by the bound :class:`StagingHandoff`."""

    def __init__(self, handoff: StagingHandoff, context_path: str) -> None:
        self._handoff = handoff
        self._context_path = context_path

    def acquire(self) -> bool:
        return self._handoff.borrow(self._context_path)

    def release(self) -> None:
        self._handoff.unborrow()


async def run_with_lease[T](
    lease: Lease | None,
    func: Callable[[], T],
    *,
    abandoned_extra: Mapping[str, Any] | None = None,
) -> T:
    """Run ``func`` on a worker thread that holds ``lease`` until it exits.

    Caller cancellation propagates immediately while the worker keeps the lease,
    so the resource's owner can defer cleanup to that worker instead of tearing
    the resource down while the worker is still using it. ``lease=None`` runs
    without a resource lease, with the same abandonment observation.
    """
    return await _run_with_leases(
        () if lease is None else (lease,),
        func,
        abandoned_extra=abandoned_extra,
    )


async def _run_with_leases[T](
    leases: Sequence[Lease],
    func: Callable[[], T],
    *,
    abandoned_extra: Mapping[str, Any] | None,
) -> T:
    """Run ``func`` on a worker thread holding every lease it successfully acquires."""
    active: list[Lease] = []
    try:
        for lease in leases:
            if lease.acquire():
                active.append(lease)
    except BaseException:
        for lease in reversed(active):
            lease.release()
        raise
    abort_before_start = threading.Event()

    def _run() -> T | _Aborted:
        try:
            if abort_before_start.is_set():
                return _ABORTED
            return func()
        finally:
            for lease in reversed(active):
                lease.release()

    try:
        worker = asyncio.create_task(asyncio.to_thread(_run))
    except BaseException:
        for lease in reversed(active):
            lease.release()
        raise

    try:
        await asyncio.shield(worker)
    except BaseException as exc:
        abort_before_start.set()
        observe_abandoned_task(
            worker,
            exc,
            event="containerspec.build.abandoned_worker_failed",
            extra=abandoned_extra or {},
        )
        raise

    result = worker.result()
    if isinstance(result, _Aborted):
        raise asyncio.CancelledError
    return result


async def run_with_context_lease[T](
    context_path: str,
    func: Callable[[], T],
    *,
    operation: str,
    additional_leases: Sequence[Lease] = (),
) -> T:
    """Run ``func`` on a worker thread while holding a lease on ``context_path``.

    If ``build()`` is cancelled while ``func`` is running, cancellation propagates
    immediately while the worker holds the lease until it exits and deletes the
    staged context directory itself. ``additional_leases`` (such as a Docker
    client) are held for the same worker lifetime under the same deferral rules.
    ``operation`` labels an abandoned-worker failure so it names the work that
    failed rather than only the path it was reading.
    """
    handoff = _current_handoff.get()
    leases: list[Lease] = []
    extra: dict[str, Any] = {"operation": operation}
    if handoff is not None:
        leases.append(_ContextLease(handoff, context_path))
        extra["context_path"] = context_path
    leases.extend(additional_leases)
    return await _run_with_leases(
        leases,
        func,
        abandoned_extra=extra,
    )
