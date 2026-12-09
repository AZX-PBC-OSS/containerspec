"""Build-context hashing, ignore matching, ``.dockerignore`` loading, symlink validation, staging handoff, and cleanup."""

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
from collections.abc import Callable, Generator, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Final, Protocol

from containerspec._process import (
    current_clock,
    redact_text,
    track_abandoned_task,
    wait_absorbing_cancel,
)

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


def canonical_copy_src(src: str, *, is_dir: bool = False, is_glob: bool = True) -> str:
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
    """
    if is_dir:
        return "."
    if is_glob and any(char in src for char in "*?["):
        return src
    name = PurePosixPath(src.rstrip("/")).name
    if name in ("", ".", ".."):
        return "."
    # The discarded absolute parent made a leading sign valid. Restore a safe
    # relative spelling: ``./`` stops ``-`` becoming a COPY option and keeps
    # both sign-prefixed basenames inside the source allowlist.
    return f"./{name}" if name.startswith(("-", "+")) else name


def hash_entry(h: Hasher, *, rel_path: str, full_path: Path, st: os.stat_result) -> None:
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

    raise ValueError(f"Unsupported file type for copy() hashing: {full_path}")


def normalize_glob_pattern(pattern: str) -> tuple[str, bool, bool]:
    """Normalize an ignore pattern into ``(clean_pattern, dir_only, root_anchored)``.

    Rejects empty, whitespace-only, negation, and degenerate (empty after
    stripping leading ``./`` or ``/`` and trailing ``/``) patterns. A leading
    ``/``, leading ``./``, or internal ``/`` anchors matching to the relative
    path from the copied root instead of matching basenames at any depth.
    """
    if not pattern or not pattern.strip():
        raise ValueError("copy() ignore patterns cannot be empty or whitespace-only")
    if pattern.startswith("!"):
        raise ValueError("copy() ignore does not support negation patterns starting with '!'")
    pat = pattern
    had_anchor = False
    while pat.startswith(("./", "/")):
        had_anchor = True
        pat = pat[2:] if pat.startswith("./") else pat.lstrip("/")
    dir_only = pat.endswith("/")
    clean_pat = pat.rstrip("/")
    if not clean_pat:
        raise ValueError(f"Invalid ignore pattern {pattern!r}: pattern cannot be empty")
    root_anchored = had_anchor or ("/" in clean_pat)
    return clean_pat, dir_only, root_anchored


type _CompiledIgnoreRule = tuple[re.Pattern[str], bool, bool]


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
            raise ValueError(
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
                raise ValueError("malformed character class")
            # POSIX glob allows a leading ']' as a literal member (e.g. `[]]`, `[^]]`).
        elif ch == "-":
            raise ValueError("malformed character class")

        lo = ch
        j += 1
        if j < n and pattern[j] == "-":
            j += 1
            if j >= n or pattern[j] in "]-":
                raise ValueError("malformed character class")
            hi = pattern[j]
            if ord(lo) > ord(hi):
                raise ValueError(f"bad character range {lo}-{hi}")
            regex_items.append(f"{_escape_char_class_char(lo)}-{_escape_char_class_char(hi)}")
            j += 1
        else:
            regex_items.append(_escape_char_class_char(lo))

    if not closed:
        raise ValueError("character class is never closed")

    inner = "".join(regex_items)
    if negated:
        return f"[^{inner}/]", j
    return f"(?!/)([{inner}])", j


def _compile_ignore_rule(pattern: str, *, strict_docker: bool = False) -> _CompiledIgnoreRule:
    """Compile an ignore pattern into ``(regex, dir_only, root_anchored)``."""
    clean_pat, dir_only, root_anchored = normalize_glob_pattern(pattern)
    i = 0
    n = len(clean_pat)
    parts: list[str] = ["^"]
    try:
        while i < n:
            ch = clean_pat[i]
            if ch == "*":
                if i + 1 < n and clean_pat[i + 1] == "*":
                    j = i + 2
                    while j < n and clean_pat[j] == "*":
                        j += 1
                    if j < n and clean_pat[j] == "/":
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
                fragment, i = _parse_char_class(clean_pat, i, strict_docker=strict_docker)
                parts.append(fragment)
            else:
                parts.append(re.escape(ch))
                i += 1
        parts.append("$")
        return re.compile("".join(parts)), dir_only, root_anchored
    except (ValueError, re.error) as exc:
        raise ValueError(f"Invalid ignore pattern {pattern!r}: {exc}") from exc


def _compile_ignore_rules(patterns: tuple[str, ...]) -> tuple[_CompiledIgnoreRule, ...]:
    """Compile an ignore pattern tuple once for reuse across a tree walk."""
    return tuple(_compile_ignore_rule(raw) for raw in patterns)


def _matches_compiled_rules(
    rel_posix: str,
    name: str,
    rules: tuple[_CompiledIgnoreRule, ...],
    *,
    is_dir: bool = False,
) -> bool:
    for regex, dir_only, root_anchored in rules:
        if dir_only and not is_dir:
            continue
        target = rel_posix if root_anchored else name
        if regex.match(target) is not None:
            return True
    return False


def compile_glob_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a segment-aware glob pattern into an anchored regular expression."""
    return _compile_ignore_rule(pattern)[0]


def _translate_dockerignore_rule(rule: str, where: str) -> str:
    """Validate one ``.dockerignore`` rule and translate it to a pattern for ``ignore=``.

    ``where`` is the ``{path}:{lineno}`` prefix used for every diagnostic.
    """
    if rule.startswith("!"):
        raise ValueError(f"{where}: negation rules starting with '!' are not supported: {rule!r}")
    if "\\" in rule:
        raise ValueError(f"{where}: backslash escapes are not supported: {rule!r}")

    segments = [segment for segment in rule.split("/") if segment not in ("", ".")]
    if ".." in segments:
        raise ValueError(f"{where}: '..' path segments are not supported: {rule!r}")
    for segment in segments:
        # Docker's ``**`` wildcard spans directories only as a whole segment
        # (``**/foo``, ``foo/**``, ``a/**/b``); embedded in a segment it would
        # compile to a cross-directory run that silently over-excludes.
        if "**" in segment and segment != "**":
            raise ValueError(
                f"{where}: '**' must be a whole path segment, not part of {segment!r}: {rule!r}"
            )
    if not segments:
        raise ValueError(f"{where}: rule {rule!r} does not name any path after normalization")

    translated = "/".join(segments)
    # Docker rules without a slash are matched against paths relative to the
    # context root only, while an unanchored copy() pattern would match the
    # basename at any depth — anchor them explicitly.
    if translated != "**" and "/" not in translated:
        translated = f"/{translated}"

    try:
        _compile_ignore_rule(translated, strict_docker=True)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    return translated


def load_dockerignore(path: str | os.PathLike[str]) -> tuple[str, ...]:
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
    - A trailing ``/`` is dropped: Docker ignores it rather than restricting the
      rule to directories. ``./foo`` normalizes to ``foo`` and redundant
      slashes collapse.
    - ``*`` and ``?`` stay within one path segment, ``**`` matches across
      segments only when it is a whole path segment (``**/foo``, ``foo/**``,
      ``a/**/b``), and ``[^...]`` character classes are supported.

    Args:
        path: Path to the ``.dockerignore`` file.

    Returns:
        Translated ignore patterns in file order, ready to pass to ``ImageSpec.copy()``.

    Raises:
        ValueError: Fail-closed on unsupported Docker syntax — leading ``!``
            negation, backslash escapes, ``..`` path segments, ``**`` embedded in
            a path segment, degenerate rules (``.``, ``/``, or empty after
            normalization), ``[!...]`` character-class negation, and unclosed or
            malformed character classes. Diagnostics cite ``{path}:{lineno}``.

    File read and decode errors (``FileNotFoundError``, ``UnicodeDecodeError``)
    propagate unchanged.
    """
    file_path = os.fspath(path)
    patterns: list[str] = []
    for lineno, raw in enumerate(Path(file_path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if raw.startswith("#"):
            continue
        rule = raw.strip()
        if not rule:
            continue
        patterns.append(_translate_dockerignore_rule(rule, f"{file_path}:{lineno}"))
    return tuple(patterns)


def is_ignored(
    rel_posix: str,
    name: str,
    patterns: tuple[str, ...],
    *,
    is_dir: bool = False,
) -> bool:
    """Return True if an entry matches any segment-aware ignore pattern.

    Patterns with a leading ``/`` or ``./``, or containing an internal ``/``
    (after stripping trailing ``/``), match against ``rel_posix`` only, where
    ``*`` and ``?`` do not cross ``/`` and ``**`` matches across path segments.
    Unanchored patterns without ``/`` match the entry basename at any depth.
    Patterns ending with ``/`` match directories only.
    """
    if not patterns:
        return False
    return _matches_compiled_rules(rel_posix, name, _compile_ignore_rules(patterns), is_dir=is_dir)


def make_copytree_ignore(
    root: Path, patterns: tuple[str, ...]
) -> Callable[[str | os.PathLike[str], list[str]], set[str]]:
    """Build a ``shutil.copytree`` ignore callback with patterns compiled once."""
    rules = _compile_ignore_rules(patterns)

    def _ignore(directory: str | os.PathLike[str], names: list[str]) -> set[str]:
        if not rules:
            return set()
        dir_path = Path(directory)
        ignored: set[str] = set()
        for name in names:
            entry_path = dir_path / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if _matches_compiled_rules(rel, name, rules, is_dir=stat.S_ISDIR(entry_st.st_mode)):
                ignored.add(name)
        return ignored

    return _ignore


def symlinked_source_error(path: str) -> ValueError:
    """Build the error for a ``copy()`` source root that is itself a symlink."""
    return ValueError(
        f"copy() source '{path}' is a symlink. A symlinked source root cannot be staged "
        "into the build context without pointing outside it; pass the resolved target "
        "path (or its parent directory) instead."
    )


def ignore_requires_directory_error() -> ValueError:
    """Build the error for ``copy(..., ignore=...)`` given only non-directory sources."""
    return ValueError("copy() ignore patterns apply only to directory sources, not regular files")


def require_ignore_directory(stats: Sequence[os.stat_result]) -> None:
    """Reject ``ignore=`` unless at least one ``copy()`` source is a directory.

    Shared by construction-time hashing and build-time staging so both entry
    points reject the same source set with the same error, whatever the file
    type (regular files, special files, or directories).
    """
    if not any(stat.S_ISDIR(st.st_mode) for st in stats):
        raise ignore_requires_directory_error()


def ensure_ignore_has_directory(paths: Sequence[str]) -> None:
    """Reject ``ignore=`` at construction time when no source path is a directory.

    Missing and symlinked sources are skipped so hashing reports their own, more
    specific errors.
    """
    stats: list[os.stat_result] = []
    for path in paths:
        try:
            st = os.lstat(path)
        except OSError:
            return
        if stat.S_ISLNK(st.st_mode):
            return
        stats.append(st)
    require_ignore_directory(stats)


def intra_tree_symlink_error(link_path: Path, target: str, reason: str) -> ValueError:
    """Build the error for a symlink that cannot be staged inside a copied tree."""
    return ValueError(
        f"copy() symlink {str(link_path)!r} -> {target!r} cannot be staged inside the "
        f"copied tree: {reason}. Symlinks inside a copied directory must use a relative "
        "target that stays inside that directory tree."
    )


def validate_intra_tree_symlink(
    root_real: str, rel_posix: str, link_path: Path, target: str
) -> None:
    """Reject a symlink inside a copied directory that leaves that directory tree.

    Symlinks are staged verbatim and backends read the staged directory in place,
    so an escaping link would let the build read arbitrary host paths. Targets must
    therefore be relative, must never walk above the copied root lexically, and must
    still resolve inside it once multi-hop chains are followed. Intra-tree relative
    dangling links and cycles (``loop -> .``) stay valid.
    """
    if os.path.isabs(target):
        raise intra_tree_symlink_error(link_path, target, "its target is an absolute path")

    depth = len(PurePosixPath(rel_posix).parent.parts)
    for segment in PurePosixPath(target).parts:
        if segment == "..":
            depth -= 1
            if depth < 0:
                raise intra_tree_symlink_error(
                    link_path, target, "its target walks above the copied directory"
                )
        elif segment != ".":
            depth += 1

    # ``os.path.realpath`` rather than ``Path.resolve``: a valid intra-tree cycle
    # such as ``a -> b, b -> a`` makes ``Path.resolve`` raise ``RuntimeError``
    # instead of returning the path that is still inside the tree.
    resolved = os.path.realpath(os.path.join(link_path.parent, target))
    if not Path(resolved).is_relative_to(root_real):
        raise intra_tree_symlink_error(
            link_path, target, f"it resolves to {resolved!r}, outside the copied directory"
        )


def raise_walk_error(exc: OSError) -> None:
    """Re-raise ``os.walk`` errors so an unreadable directory never hashes as empty."""
    raise exc


def iter_tree_entries(
    root: Path, ignore: tuple[str, ...]
) -> list[tuple[str, Path, os.stat_result]]:
    """List every non-ignored entry under ``root``, sorted by relative POSIX path bytes.

    Ignored directories are pruned so their whole subtree stays out of the result,
    and walk errors propagate instead of silently truncating the tree.
    """
    rules = _compile_ignore_rules(ignore)
    entries: list[tuple[str, Path, os.stat_result]] = []
    for dir_path, dirs, files in os.walk(root, followlinks=False, onerror=raise_walk_error):
        current = Path(dir_path)
        dirs.sort(key=os.fsencode)
        kept_dirs: list[str] = []
        for name in dirs:
            entry_path = current / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if rules and _matches_compiled_rules(
                rel, name, rules, is_dir=stat.S_ISDIR(entry_st.st_mode)
            ):
                continue
            kept_dirs.append(name)
            entries.append((rel, entry_path, entry_st))
        dirs[:] = kept_dirs
        for name in files:
            entry_path = current / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if rules and _matches_compiled_rules(
                rel, name, rules, is_dir=stat.S_ISDIR(entry_st.st_mode)
            ):
                continue
            entries.append((rel, entry_path, entry_st))
    entries.sort(key=lambda entry: os.fsencode(entry[0]))
    return entries


def validate_tree_symlinks(root: Path, ignore: tuple[str, ...]) -> None:
    """Validate every non-ignored symlink under ``root`` stays inside the tree."""
    root_real = os.path.realpath(root)
    for rel, entry_path, entry_st in iter_tree_entries(root, ignore):
        if stat.S_ISLNK(entry_st.st_mode):
            validate_intra_tree_symlink(root_real, rel, entry_path, os.readlink(entry_path))


def hash_source_into(path: str, h: Hasher, *, ignore: tuple[str, ...] = ()) -> bool:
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
            f"copy() source '{path}' does not exist. "
            f"The file must exist at spec construction time for content hashing."
        ) from None

    if stat.S_ISLNK(st.st_mode):
        raise symlinked_source_error(path)

    is_dir = stat.S_ISDIR(st.st_mode)
    if not is_dir and not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Unsupported file type for copy() hashing: {path}")

    hash_entry(h, rel_path="", full_path=p, st=st)
    if not is_dir:
        return False

    root_real = os.path.realpath(p)
    for rel, entry_path, entry_st in iter_tree_entries(p, ignore):
        if stat.S_ISLNK(entry_st.st_mode):
            validate_intra_tree_symlink(root_real, rel, entry_path, os.readlink(entry_path))
        hash_entry(h, rel_path=rel, full_path=entry_path, st=entry_st)
    return True


def hash_path(path: str, *, ignore: tuple[str, ...] = ()) -> str:
    """Compute a length-framed, mode-aware sha256 of a file or directory tree."""
    h = hashlib.sha256()
    hash_source_into(path, h, ignore=ignore)
    return h.hexdigest()


def _hash_source(path: str, *, ignore: tuple[str, ...]) -> tuple[bytes, bool]:
    """Digest one copy source in isolation and report whether it is a directory."""
    h = hashlib.sha256()
    is_dir = hash_source_into(path, h, ignore=ignore)
    return h.digest(), is_dir


@dataclass(frozen=True)
class CopySourceHash:
    """A copy() source set's content digest plus each source's directory kind and digest."""

    digest: str
    src_is_dir: tuple[bool, ...]
    src_hashes: tuple[str, ...] = ()


def _combine_source_digests(
    sources: Sequence[tuple[str, bytes, bool]],
) -> str:
    """Combine per-source digests under length-framed canonical identities.

    A single source is the whole copy, so its digest is that source's content
    digest alone (what ``hash_path()`` returns). Multiple sources must be told
    apart by content, basename, and order, so each contributes its canonical
    identity; each content digest is a fixed 32 bytes, so it needs no framing.

    Both construction-time hashing and build-time re-verification of staged
    sources combine here, which is what makes their framing identical by
    construction for relocated copies.
    """
    if len(sources) == 1:
        return sources[0][1].hex()
    h = hashlib.sha256()
    for src, digest, is_dir in sources:
        h.update(frame(os.fsencode(canonical_copy_src(src, is_dir=is_dir, is_glob=False))))
        h.update(digest)
    return h.hexdigest()


def hash_copy_sources(paths: Sequence[str], *, ignore: tuple[str, ...] = ()) -> CopySourceHash:
    """Hash one or more copy() sources, capturing each source's directory kind and digest."""
    sources = [(path, *_hash_source(path, ignore=ignore)) for path in paths]
    return CopySourceHash(
        digest=_combine_source_digests(sources),
        src_is_dir=tuple(is_dir for _, _, is_dir in sources),
        src_hashes=tuple(digest.hex() for _, digest, _ in sources),
    )


def hash_staged_copy_sources(
    pairs: Sequence[tuple[str, Path]], *, ignore: tuple[str, ...] = ()
) -> str:
    """Recompute a copy() source set's hash over its staged paths.

    ``pairs`` holds each source as the caller wrote it beside the path it was
    staged to, so the canonical identity matches construction-time hashing for
    relocated sources while a changed source kind, content, or order still busts
    the comparison. A single-source copy is its own identity, so its staged
    content digest is compared directly.
    """
    if len(pairs) == 1:
        return hash_path(str(pairs[0][1]), ignore=ignore)
    sources = [
        (original_src, *_hash_source(str(staged_path), ignore=ignore))
        for original_src, staged_path in pairs
    ]
    return _combine_source_digests(sources)


def staged_name(
    src: str,
    *,
    basename: str,
    is_dir: bool = False,
    src_hash: str | None = None,
    content_hash: str = "",
    ignore: tuple[str, ...] = (),
    spec_idx: int = 0,
    layer_idx: int = 0,
    source_idx: int = 0,
    duplicate_index: int = 0,
) -> str:
    """Name a source under the staged build context, independent of host parents.

    Directories stage directly at ``ctx_<sha256>`` because Docker's
    ``COPY <dir> <dest>`` copies a directory's contents rather than its own
    basename, so relocating a scratch tree emits the exact same ``COPY`` line
    for BuildKit layer cache reuse. Files stage at ``ctx_<sha256>/<basename>``
    so ``COPY <file> /dest/`` and literal-glob escaping preserve the filename.

    Auto-hashed sources (``src_hash`` provided) are addressed purely by their
    per-source content digest, canonical identity, kind, and ignore patterns so
    identical inputs across scratch paths share a staged name without
    cross-stage bleed. When distinct host sources share identical content
    within one build context, ``duplicate_index`` deterministically disambiguates
    them without depending on host paths. Explicit-hash sources (``src_hash=None``)
    fold in ``content_hash`` and ``(spec_idx, layer_idx, source_idx)`` so distinct
    local files sharing an explicit hash never clobber each other while
    relocated runs stay host-path-independent and disk-free.
    """
    canonical = canonical_copy_src(src, is_dir=is_dir, is_glob=False)
    h = hashlib.sha256(b"containerspec.staged_name.v2\0")
    kind = b"D" if is_dir else b"F"
    if src_hash is not None:
        h.update(b"A")
        h.update(kind)
        h.update(frame(os.fsencode(src_hash)))
        h.update(frame(os.fsencode(canonical)))
        h.update(struct.pack(">I", len(ignore)))
        for pat in ignore:
            h.update(frame(os.fsencode(pat)))
    else:
        h.update(b"E")
        h.update(kind)
        h.update(frame(os.fsencode(content_hash)))
        h.update(frame(os.fsencode(canonical)))
        h.update(struct.pack(">I", len(ignore)))
        for pat in ignore:
            h.update(frame(os.fsencode(pat)))
        h.update(struct.pack(">QQQ", spec_idx, layer_idx, source_idx))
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


async def run_with_context_lease[T](context_path: str, func: Callable[[], T]) -> T:
    """Run ``func`` on a worker thread while holding a lease on ``context_path``.

    If ``build()`` is cancelled while ``func`` is running, cancellation propagates
    immediately while the worker holds the lease until it exits and deletes the
    staged context directory itself.
    """
    handoff = _current_handoff.get()
    if handoff is None or not handoff.borrow(context_path):
        return await asyncio.to_thread(func)

    abort_before_start = threading.Event()

    def _run() -> T | _Aborted:
        try:
            if abort_before_start.is_set():
                return _ABORTED
            return func()
        finally:
            handoff.unborrow()

    try:
        worker = asyncio.create_task(asyncio.to_thread(_run))
    except BaseException:
        handoff.unborrow()
        raise

    try:
        await asyncio.shield(worker)
    except BaseException:
        abort_before_start.set()
        if not worker.done():
            track_abandoned_task(
                worker,
                event="containerspec.build.abandoned_worker_failed",
                extra={"context_path": context_path},
            )
        elif not worker.cancelled():
            worker.exception()
        raise

    result = worker.result()
    if isinstance(result, _Aborted):
        raise asyncio.CancelledError
    return result
