"""Build-context hashing, ignore matching, symlink validation, staging handoff, and cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import functools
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
from pathlib import Path, PurePosixPath
from typing import Any, Final, Protocol

logger = logging.getLogger("containerspec")

HASH_CHUNK_SIZE: Final[int] = 65536


class Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...


class _Aborted:
    """Sentinel returned by a leased worker cancelled before starting."""


_ABORTED: Final[_Aborted] = _Aborted()


def frame(data: bytes) -> bytes:
    """Length-prefix a byte sequence with a big-endian uint64."""
    return struct.pack(">Q", len(data)) + data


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


def normalize_glob_pattern(pattern: str) -> tuple[str, bool]:
    """Normalize an ignore pattern and detect trailing-slash directory-only semantics.

    Returns ``(clean_pattern, dir_only)`` after rejecting empty, whitespace-only,
    negation, and degenerate (empty after stripping ``./`` and ``/``) patterns.
    """
    if not pattern or not pattern.strip():
        raise ValueError("copy() ignore patterns cannot be empty or whitespace-only")
    if pattern.startswith("!"):
        raise ValueError("copy() ignore does not support negation patterns starting with '!'")
    pat = pattern
    while pat.startswith("./"):
        pat = pat[2:]
    dir_only = pat.endswith("/")
    clean_pat = pat.rstrip("/")
    if not clean_pat:
        raise ValueError(f"Invalid ignore pattern {pattern!r}: pattern cannot be empty")
    return clean_pat, dir_only


@functools.lru_cache(maxsize=256)
def compile_glob_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a segment-aware glob pattern into an anchored regular expression."""
    clean_pat, _ = normalize_glob_pattern(pattern)
    i = 0
    n = len(clean_pat)
    parts: list[str] = ["^"]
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
            j = i + 1
            if j < n and clean_pat[j] in ("!", "^"):
                j += 1
            if j < n and clean_pat[j] == "]":
                j += 1
            while j < n and clean_pat[j] != "]":
                j += 1
            if j >= n:
                parts.append(re.escape(ch))
                i += 1
            else:
                inner = clean_pat[i + 1 : j]
                negated = False
                if inner.startswith(("!", "^")):
                    negated = True
                    inner = inner[1:]
                inner = inner.replace("\\", "\\\\")
                if negated:
                    parts.append(f"[^{inner}/]")
                else:
                    parts.append(f"(?!/)([{inner}])")
                i = j + 1
        else:
            parts.append(re.escape(ch))
            i += 1
    parts.append("$")
    try:
        return re.compile("".join(parts))
    except re.error as exc:
        raise ValueError(f"Invalid ignore pattern {pattern!r}: {exc}") from exc


def is_ignored(
    rel_posix: str,
    name: str,
    patterns: tuple[str, ...],
    *,
    is_dir: bool = False,
) -> bool:
    """Return True if an entry matches any segment-aware ignore pattern.

    Patterns containing ``/`` (after stripping leading ``./`` and trailing ``/``)
    match against ``rel_posix`` only, where ``*`` and ``?`` do not cross ``/``
    and ``**`` matches across path segments. Patterns without ``/`` match the
    entry basename at any depth. Patterns ending with ``/`` match directories only.
    """
    if not patterns:
        return False
    for raw in patterns:
        clean_pat, dir_only = normalize_glob_pattern(raw)
        if dir_only and not is_dir:
            continue
        regex = compile_glob_pattern(raw)
        target = rel_posix if "/" in clean_pat else name
        if regex.match(target) is not None:
            return True
    return False


def make_copytree_ignore(
    root: Path, patterns: tuple[str, ...]
) -> Callable[[str | os.PathLike[str], list[str]], set[str]]:
    """Build a ``shutil.copytree`` ignore callback backed by ``is_ignored``."""

    def _ignore(directory: str | os.PathLike[str], names: list[str]) -> set[str]:
        dir_path = Path(directory)
        ignored: set[str] = set()
        for name in names:
            entry_path = dir_path / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if is_ignored(rel, name, patterns, is_dir=stat.S_ISDIR(entry_st.st_mode)):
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
    entries: list[tuple[str, Path, os.stat_result]] = []
    for dir_path, dirs, files in os.walk(root, followlinks=False, onerror=raise_walk_error):
        current = Path(dir_path)
        dirs.sort(key=os.fsencode)
        kept_dirs: list[str] = []
        for name in dirs:
            entry_path = current / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if is_ignored(rel, name, ignore, is_dir=stat.S_ISDIR(entry_st.st_mode)):
                continue
            kept_dirs.append(name)
            entries.append((rel, entry_path, entry_st))
        dirs[:] = kept_dirs
        for name in files:
            entry_path = current / name
            entry_st = os.lstat(entry_path)
            rel = entry_path.relative_to(root).as_posix()
            if is_ignored(rel, name, ignore, is_dir=stat.S_ISDIR(entry_st.st_mode)):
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


def hash_path_into(path: str, h: Hasher, *, ignore: tuple[str, ...] = ()) -> None:
    """Hash a regular file or a directory tree into ``h`` without following symlinks.

    Symlinks inside a copied directory are hashed as links after containment is
    validated; a symlinked source root is rejected because staging would reproduce
    a link pointing outside the build context.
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

    if stat.S_ISREG(st.st_mode):
        hash_entry(h, rel_path="", full_path=p, st=st)
        return

    if stat.S_ISDIR(st.st_mode):
        hash_entry(h, rel_path="", full_path=p, st=st)
        root_real = os.path.realpath(p)
        for rel, entry_path, entry_st in iter_tree_entries(p, ignore):
            if stat.S_ISLNK(entry_st.st_mode):
                validate_intra_tree_symlink(root_real, rel, entry_path, os.readlink(entry_path))
            hash_entry(h, rel_path=rel, full_path=entry_path, st=entry_st)
        return

    raise ValueError(f"Unsupported file type for copy() hashing: {path}")


def hash_path(path: str, *, ignore: tuple[str, ...] = ()) -> str:
    """Compute a length-framed, mode-aware sha256 of a file or directory tree."""
    h = hashlib.sha256()
    hash_path_into(path, h, ignore=ignore)
    return h.hexdigest()


def hash_paths(paths: Sequence[str], *, ignore: tuple[str, ...] = ()) -> str:
    """Compute a deterministic content hash across one or more copy sources."""
    if len(paths) == 1:
        return hash_path(paths[0], ignore=ignore)
    h = hashlib.sha256()
    for path in paths:
        h.update(frame(os.fsencode(path)))
        hash_path_into(path, h, ignore=ignore)
    return h.hexdigest()


def hash_staged_paths(pairs: Sequence[tuple[str, Path]], *, ignore: tuple[str, ...] = ()) -> str:
    """Compute the same deterministic content hash over staged paths."""
    if len(pairs) == 1:
        return hash_path(str(pairs[0][1]), ignore=ignore)
    h = hashlib.sha256()
    for original_src, staged_path in pairs:
        h.update(frame(os.fsencode(original_src)))
        hash_path_into(str(staged_path), h, ignore=ignore)
    return h.hexdigest()


def staged_name(src: str, *, basename: str, ignore: tuple[str, ...] = ()) -> str:
    """Name a source under the staged build context, deterministically.

    Stages each source inside a dedicated ``ctx_<digest>/`` subdirectory rather
    than prefixing the filename: Docker's ``COPY <src> <dest/>`` derives the
    destination filename from the source basename, so altering the filename
    would rename files copied into directory destinations (including every
    multi-source ``copy([a, b], "/dest/")``).

    The discriminator is a sha256 prefix of the source bytes exactly as it
    appears in the spec — the same string the COPY rewrite keys on. Built-in
    ``hash()`` cannot be used here: it is PYTHONHASHSEED-salted for ``str``, so
    it would emit a different Dockerfile, and therefore a different image, on
    every run of an otherwise identical build. When ``ignore`` is non-empty,
    the sorted patterns are folded into the discriminator so two copies of the
    same directory with different ignore filters stage separately.
    """
    key = src if not ignore else f"{src}\0" + "\0".join(ignore)
    digest = hashlib.sha256(os.fsencode(key)).hexdigest()[:8]
    if not basename or basename in (".", ".."):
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
    norm_root = os.path.normpath(path)
    root_prefix = norm_root if norm_root.endswith(os.sep) else norm_root + os.sep

    def _is_within_root(candidate: str) -> bool:
        norm_candidate = os.path.normpath(candidate)
        return norm_candidate == norm_root or norm_candidate.startswith(root_prefix)

    def _repair_and_retry(
        function: Callable[..., Any], failed_path: str, exc: BaseException
    ) -> None:
        """Restore owner access to the entry that failed and retry its removal once."""
        if not isinstance(exc, PermissionError):
            raise exc
        parent = os.path.dirname(failed_path)
        if (
            os.path.normpath(failed_path) != norm_root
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
            extra={"path": path, "error": str(last_err) if last_err else "path still present"},
        )
        return
    logger.debug(f"{event_prefix}.cleaned", extra={"path": path})


async def await_uninterruptible[T](task: asyncio.Task[T]) -> T:
    """Await ``task`` to completion even across repeated caller cancellations."""
    cancelled_exc: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled_exc = exc
    result = task.result()
    if cancelled_exc is not None:
        raise cancelled_exc
    return result


async def remove_tree_async(path: str, *, event_prefix: str = "containerspec.context") -> None:
    """Remove ``path`` on a worker thread without blocking the event loop or losing cleanup."""
    task = asyncio.create_task(asyncio.to_thread(remove_tree, path, event_prefix=event_prefix))
    await await_uninterruptible(task)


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

_abandoned_workers: set[asyncio.Task[Any]] = set()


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

    def _on_abandoned_done(done_task: asyncio.Task[T | _Aborted]) -> None:
        _abandoned_workers.discard(done_task)
        if done_task.cancelled():
            return
        exc = done_task.exception()
        if exc is not None:
            logger.warning(
                "containerspec.build.abandoned_worker_failed",
                extra={"context_path": context_path, "error": str(exc)},
            )

    try:
        worker = asyncio.create_task(asyncio.to_thread(_run))
    except BaseException:
        handoff.unborrow()
        raise

    try:
        await asyncio.shield(worker)
    except asyncio.CancelledError:
        abort_before_start.set()
        _abandoned_workers.add(worker)
        worker.add_done_callback(_on_abandoned_done)
        raise

    result = worker.result()
    if isinstance(result, _Aborted):
        raise asyncio.CancelledError
    return result
