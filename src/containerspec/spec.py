"""ImageSpec — fluent, immutable image specification."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import struct
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, Protocol

from containerspec.backends import BuildError
from containerspec.layers import (
    AddPython,
    ApkInstall,
    AptInstall,
    Arg,
    AurInstall,
    BrewInstall,
    CargoInstall,
    Chown,
    Cmd,
    Copy,
    CopyFromImage,
    CopyFromStage,
    DnfInstall,
    Entrypoint,
    Env,
    Expose,
    GemInstall,
    GoInstall,
    Healthcheck,
    Layer,
    NpmInstall,
    NvmInstall,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    RunCommands,
    RustInstall,
    SwitchUser,
    User,
    UvPipInstall,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    frozen_mapping,
    layer_payload,
)
from containerspec.renderers import (
    add_python_bootstrap_identity,
    build_render_context,
    render_layer,
)
from containerspec.rootfs import MissingToolError
from containerspec.validation import (
    validate_copy_dest,
    validate_fs_path,
    validate_image_ref,
    validate_int,
    validate_name,
)

if TYPE_CHECKING:
    from containerspec.targets import BuildTarget

logger = logging.getLogger("containerspec")


@dataclass(frozen=True)
class StageSpec:
    """A named build stage for multi-stage Dockerfiles."""

    name: str
    spec: ImageSpec


_VALID_DISTROS = ("debian", "alpine", "rhel", "fedora", "arch", "opensuse", "busybox")
_HASH_CHUNK_SIZE = 65536


class _Hasher(Protocol):
    def update(self, data: bytes, /) -> None: ...


def _frame(data: bytes) -> bytes:
    """Length-prefix a byte sequence with a big-endian uint64."""
    return struct.pack(">Q", len(data)) + data


def _hash_entry(h: _Hasher, *, rel_path: str, full_path: Path, st: os.stat_result) -> None:
    """Hash a single filesystem entry with kind tag, mode, framed path, and content."""
    mode = struct.pack(">I", stat.S_IMODE(st.st_mode))
    rel_bytes = _frame(rel_path.encode("utf-8"))

    if stat.S_ISLNK(st.st_mode):
        h.update(b"L")
        h.update(mode)
        h.update(rel_bytes)
        h.update(_frame(os.readlink(full_path).encode("utf-8")))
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
            while chunk := f.read(_HASH_CHUNK_SIZE):
                h.update(chunk)
                bytes_read += len(chunk)
        if bytes_read != st.st_size:
            raise OSError(
                f"File size changed while hashing {full_path}: "
                f"expected {st.st_size} bytes, read {bytes_read}"
            )
        return

    raise ValueError(f"Unsupported file type for copy() hashing: {full_path}")


@functools.lru_cache(maxsize=256)
def _compile_glob_pattern(pattern: str) -> re.Pattern[str]:
    """Compile a segment-aware glob pattern into an anchored regular expression."""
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
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                parts.append(re.escape(ch))
                i += 1
            else:
                inner = pattern[i + 1 : j]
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


def _normalize_glob_pattern(pattern: str) -> str:
    """Strip leading ``./`` and trailing ``/`` from an ignore pattern."""
    pat = pattern
    while pat.startswith("./"):
        pat = pat[2:]
    return pat.rstrip("/")


def _is_ignored(rel_posix: str, name: str, patterns: tuple[str, ...]) -> bool:
    """Return True if an entry matches any segment-aware ignore pattern.

    Patterns containing ``/`` (after stripping leading ``./`` and trailing ``/``)
    match against ``rel_posix`` only, where ``*`` and ``?`` do not cross ``/``
    and ``**`` matches across path segments. Patterns without ``/`` match the
    entry basename at any depth.
    """
    if not patterns:
        return False
    for raw in patterns:
        pat = _normalize_glob_pattern(raw)
        if not pat:
            continue
        regex = _compile_glob_pattern(pat)
        target = rel_posix if "/" in pat else name
        if regex.match(target) is not None:
            return True
    return False


def _make_copytree_ignore(
    root: Path, patterns: tuple[str, ...]
) -> Callable[[str | os.PathLike[str], list[str]], set[str]]:
    """Build a ``shutil.copytree`` ignore callback backed by ``_is_ignored``."""

    def _ignore(directory: str | os.PathLike[str], names: list[str]) -> set[str]:
        dir_path = Path(directory)
        ignored: set[str] = set()
        for name in names:
            rel = (dir_path / name).relative_to(root).as_posix()
            if _is_ignored(rel, name, patterns):
                ignored.add(name)
        return ignored

    return _ignore


def _symlinked_source_error(path: str) -> ValueError:
    """Build the error for a ``copy()`` source root that is itself a symlink."""
    return ValueError(
        f"copy() source '{path}' is a symlink. A symlinked source root cannot be staged "
        "into the build context without pointing outside it; pass the resolved target "
        "path (or its parent directory) instead."
    )


def _intra_tree_symlink_error(link_path: Path, target: str, reason: str) -> ValueError:
    """Build the error for a symlink that cannot be staged inside a copied tree."""
    return ValueError(
        f"copy() symlink {str(link_path)!r} -> {target!r} cannot be staged inside the "
        f"copied tree: {reason}. Symlinks inside a copied directory must use a relative "
        "target that stays inside that directory tree."
    )


def _validate_intra_tree_symlink(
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
        raise _intra_tree_symlink_error(link_path, target, "its target is an absolute path")

    depth = len(PurePosixPath(rel_posix).parent.parts)
    for segment in PurePosixPath(target).parts:
        if segment == "..":
            depth -= 1
            if depth < 0:
                raise _intra_tree_symlink_error(
                    link_path, target, "its target walks above the copied directory"
                )
        elif segment != ".":
            depth += 1

    # ``os.path.realpath`` rather than ``Path.resolve``: a valid intra-tree cycle
    # such as ``a -> b, b -> a`` makes ``Path.resolve`` raise ``RuntimeError``
    # instead of returning the path that is still inside the tree.
    resolved = os.path.realpath(os.path.join(link_path.parent, target))
    if not Path(resolved).is_relative_to(root_real):
        raise _intra_tree_symlink_error(
            link_path, target, f"it resolves to {resolved!r}, outside the copied directory"
        )


def _raise_walk_error(exc: OSError) -> None:
    """Re-raise ``os.walk`` errors so an unreadable directory never hashes as empty."""
    raise exc


def _iter_tree_entries(
    root: Path, ignore: tuple[str, ...]
) -> list[tuple[str, Path, os.stat_result]]:
    """List every non-ignored entry under ``root``, sorted by relative POSIX path.

    Ignored directories are pruned so their whole subtree stays out of the result,
    and walk errors propagate instead of silently truncating the tree.
    """
    entries: list[tuple[str, Path, os.stat_result]] = []
    for dir_path, dirs, files in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        current = Path(dir_path)
        dirs.sort()
        kept_dirs: list[str] = []
        for name in dirs:
            entry_path = current / name
            rel = entry_path.relative_to(root).as_posix()
            if _is_ignored(rel, name, ignore):
                continue
            kept_dirs.append(name)
            entries.append((rel, entry_path, os.lstat(entry_path)))
        dirs[:] = kept_dirs
        for name in files:
            entry_path = current / name
            rel = entry_path.relative_to(root).as_posix()
            if _is_ignored(rel, name, ignore):
                continue
            entries.append((rel, entry_path, os.lstat(entry_path)))
    entries.sort(key=lambda entry: entry[0])
    return entries


def _validate_tree_symlinks(root: Path, ignore: tuple[str, ...]) -> None:
    """Validate every non-ignored symlink under ``root`` stays inside the tree."""
    root_real = os.path.realpath(root)
    for rel, entry_path, entry_st in _iter_tree_entries(root, ignore):
        if stat.S_ISLNK(entry_st.st_mode):
            _validate_intra_tree_symlink(root_real, rel, entry_path, os.readlink(entry_path))


def _hash_path_into(path: str, h: _Hasher, *, ignore: tuple[str, ...] = ()) -> None:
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
        raise _symlinked_source_error(path)

    if stat.S_ISREG(st.st_mode):
        _hash_entry(h, rel_path="", full_path=p, st=st)
        return

    if stat.S_ISDIR(st.st_mode):
        _hash_entry(h, rel_path="", full_path=p, st=st)
        root_real = os.path.realpath(p)
        for rel, entry_path, entry_st in _iter_tree_entries(p, ignore):
            if stat.S_ISLNK(entry_st.st_mode):
                _validate_intra_tree_symlink(root_real, rel, entry_path, os.readlink(entry_path))
            _hash_entry(h, rel_path=rel, full_path=entry_path, st=entry_st)
        return

    raise ValueError(f"Unsupported file type for copy() hashing: {path}")


def _hash_path(path: str, *, ignore: tuple[str, ...] = ()) -> str:
    """Compute a length-framed, mode-aware sha256 of a file or directory tree."""
    h = hashlib.sha256()
    _hash_path_into(path, h, ignore=ignore)
    return h.hexdigest()


def _hash_paths(paths: Sequence[str], *, ignore: tuple[str, ...] = ()) -> str:
    """Compute a deterministic content hash across one or more copy sources."""
    if len(paths) == 1:
        return _hash_path(paths[0], ignore=ignore)
    h = hashlib.sha256()
    for path in paths:
        h.update(_frame(path.encode("utf-8")))
        _hash_path_into(path, h, ignore=ignore)
    return h.hexdigest()


def _hash_staged_paths(pairs: Sequence[tuple[str, Path]], *, ignore: tuple[str, ...] = ()) -> str:
    """Compute the same deterministic content hash over staged paths."""
    if len(pairs) == 1:
        return _hash_path(str(pairs[0][1]), ignore=ignore)
    h = hashlib.sha256()
    for original_src, staged_path in pairs:
        h.update(_frame(original_src.encode("utf-8")))
        _hash_path_into(str(staged_path), h, ignore=ignore)
    return h.hexdigest()


def _normalize_copy_src(src: str | Sequence[str]) -> str | tuple[str, ...]:
    """Normalize a COPY source argument to a single str or multi-element tuple."""
    if isinstance(src, str):
        return src
    paths = tuple(src)
    if not paths:
        raise ValueError("copy source sequence cannot be empty")
    if len(paths) == 1:
        return paths[0]
    return paths


def _copy_source_paths(src: str | tuple[str, ...]) -> tuple[str, ...]:
    """Expand a normalized COPY source into its individual source paths."""
    return (src,) if isinstance(src, str) else src


def _staged_name(src: str, *, basename: str, ignore: tuple[str, ...] = ()) -> str:
    """Name a source under the staged build context, deterministically.

    Stages each source inside a dedicated ``ctx_<digest>/`` subdirectory rather
    than prefixing the filename: Docker's ``COPY <src> <dest/>`` derives the
    destination filename from the source basename, so altering the filename
    would rename files copied into directory destinations (including every
    multi-source ``copy([a, b], "/dest/")``).

    The discriminator is a sha256 prefix of the source string exactly as it
    appears in the spec — the same string the COPY rewrite keys on. Built-in
    ``hash()`` cannot be used here: it is PYTHONHASHSEED-salted for ``str``, so
    it would emit a different Dockerfile, and therefore a different image, on
    every run of an otherwise identical build. When ``ignore`` is non-empty,
    the sorted patterns are folded into the discriminator so two copies of the
    same directory with different ignore filters stage separately.
    """
    key = src if not ignore else f"{src}\0" + "\0".join(ignore)
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
    if not basename or basename in (".", ".."):
        return f"ctx_{digest}"
    return f"ctx_{digest}/{basename}"


def _remove_context_dir(path: str) -> None:
    """Remove a staged build-context directory, repairing read-only entries.

    ``_prepare_build_context`` copies sources with their mode bits, so a read-only
    source tree lands read-only and a plain ``rmtree`` cannot empty it. Restore the
    owner's access to the entry that failed and retry that operation once. Anything
    still standing afterwards is reported: a leaked context is a full copy of the
    user's sources, so it must never disappear silently.
    """

    def _repair_and_retry(
        function: Callable[..., Any], failed_path: str, exc: BaseException
    ) -> None:
        """Restore owner access to the entry that failed and retry its removal once."""
        if not isinstance(exc, PermissionError):
            raise exc
        if os.path.normpath(failed_path) != os.path.normpath(path):
            # The context root's parent is the shared temp directory, not ours to chmod.
            with contextlib.suppress(OSError):
                os.chmod(os.path.dirname(failed_path), 0o700)
        if not os.path.islink(failed_path):
            # chmod follows symlinks: changing the mode of a link would change what it
            # points at instead, and a link needs no permission of its own to unlink.
            with contextlib.suppress(OSError):
                os.chmod(failed_path, 0o700)
        if function is os.rmdir or function is os.unlink:
            function(failed_path)
        else:
            # Only removals can be retried: re-opening a directory hands back a
            # handle rmtree can no longer adopt, and leaving the subtree in place
            # surfaces as the warning below rather than a silent leak.
            raise exc

    failure: OSError | None = None
    try:
        shutil.rmtree(path, onexc=_repair_and_retry)
    except OSError as exc:
        failure = exc
    if os.path.lexists(path):
        logger.warning(
            "containerspec.context.cleanup_failed",
            extra={"path": path, "error": str(failure) if failure else "path still present"},
        )
        return
    logger.debug("containerspec.context.cleaned", extra={"path": path})


class _StagingHandoff:
    """Single-owner handoff of a build-context directory staged on a worker thread.

    ``asyncio.to_thread`` cannot interrupt its worker, so when ``build()`` is
    cancelled mid-staging the thread keeps copying and eventually produces a
    ``containerspec-context-*`` directory the caller never sees. Whoever takes the
    lock second owns the removal: the caller when staging had already finished, the
    worker when it finished after the caller had gone.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._staged_dir: str | None = None

    def stage(self, prepare: Callable[[], tuple[str, str]]) -> tuple[str, str]:
        """Stage the build context, or remove it if the caller already gave up.

        A ``"."`` context path means nothing was staged — the working directory is
        the context — so there is nothing for either side to remove.
        """
        context_path, dockerfile = prepare()
        if context_path == ".":
            return context_path, dockerfile
        with self._lock:
            if not self._cancelled:
                self._staged_dir = context_path
                return context_path, dockerfile
        _remove_context_dir(context_path)
        return context_path, dockerfile

    def release(self) -> str | None:
        """Give up the handoff and return the directory left for the caller to remove."""
        with self._lock:
            self._cancelled = True
            staged_dir = self._staged_dir
            self._staged_dir = None
        return staged_dir


@dataclass(frozen=True)
class ImageSpec:
    """Fluent, immutable image specification.

    Build with ``ImageSpec.from_registry(base).apt_install(...).uv_pip_install(...)``
    and call ``.build(target)`` to produce a Docker image, Firecracker rootfs, or OCI tarball.

    For multi-stage builds, use ``copy_from_stage()`` to compose a build stage
    into a runtime image.
    """

    base: str
    pin_digest: bool = True
    layers: tuple[Layer, ...] = ()
    stages: tuple[StageSpec, ...] = ()
    distro: str | None = None
    stage_name: str | None = None

    @classmethod
    def from_registry(
        cls,
        base: str,
        *,
        pin_digest: bool = True,
        distro: str | None = None,
        stage_name: str | None = None,
    ) -> ImageSpec:
        """Create an ImageSpec from a base image.

        Args:
            base: Base image reference (e.g. ``"python:3.12-slim"``, ``"alpine:3.20"``).
            pin_digest: When True, resolve and pin the base image manifest digest in the hash.
            distro: Declare the base image's distro family for correct rendering before any
                package install. One of ``"debian"``, ``"alpine"``, ``"rhel"``, ``"fedora"``,
                ``"arch"``, ``"opensuse"``, ``"busybox"``. When None (default), inferred from
                the first package-install call. Set explicitly if ``.user()`` precedes any
                package install on a non-Debian base (e.g. Alpine). An explicitly-set distro
                always participates in the content hash, so adding it to a previously-distro-less
                spec changes the cache key (one-time cache miss) even when rendering is
                identical.
            stage_name: Optional ``AS <name>`` alias for the final stage.
        """
        if not base or not base.strip():
            raise ValueError("from_registry requires a non-empty base image reference")
        if distro is not None and distro not in _VALID_DISTROS:
            raise ValueError(
                f"distro must be one of 'debian', 'alpine', 'rhel', 'fedora', "
                f"'arch', 'opensuse', 'busybox' — got {distro!r}"
            )
        return cls(
            base=base,
            pin_digest=pin_digest,
            layers=(),
            stages=(),
            distro=distro,
            stage_name=stage_name,
        )

    @classmethod
    def from_stage(
        cls,
        stage: StageSpec,
        *,
        stage_name: str | None = None,
        distro: str | None = None,
    ) -> ImageSpec:
        """Create an ImageSpec whose base is an earlier named build stage."""
        if distro is not None and distro not in _VALID_DISTROS:
            raise ValueError(
                f"distro must be one of 'debian', 'alpine', 'rhel', 'fedora', "
                f"'arch', 'opensuse', 'busybox' — got {distro!r}"
            )
        effective_distro = distro if distro is not None else stage.spec.distro
        return cls(
            base=stage.name,
            pin_digest=False,
            layers=(),
            stages=(stage,),
            distro=effective_distro,
            stage_name=stage_name,
        )

    def _with(self, layer: Layer) -> ImageSpec:
        return replace(self, layers=(*self.layers, layer))

    def _with_stage(self, stage: StageSpec) -> ImageSpec:
        return replace(self, stages=(*self.stages, stage))

    def add_python(self, version: str) -> ImageSpec:
        """Install Python via uv and create a virtual environment.

        The environment is created at ``/opt/venv``, except non-root portable
        rendering uses ``{home}/.venv``.

        ``version`` must be a single selector like ``"3.12"`` or
        ``"pypy@3.10"``. uv's range-specifier syntax (``">=3.12,<3.13"``) is
        intentionally rejected: the version renders into a shell-form ``RUN``
        line, where ``<``/``>`` would be interpreted as redirections.

        BuildKit rendering copies ``uv``/``uvx`` from a digest-pinned
        ``ghcr.io/astral-sh/uv`` image; portable rendering downloads a
        SHA-256-verified ``uv`` release tarball. BusyBox bases are rejected at
        render time in both modes: uv-managed Python needs a glibc or musl loader
        that BusyBox does not provide.
        """
        return self._with(AddPython(version=version))

    def apt_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("apt_install requires at least one package")
        return self._with(AptInstall(packages=tuple(sorted(packages))))

    def apt_update(self) -> ImageSpec:
        """Run apt-get update && apt-get dist-upgrade -y to bring base image to latest."""
        return self._with(
            RunCommands(
                commands=(
                    "DEBIAN_FRONTEND=noninteractive apt-get update && "
                    "apt-get dist-upgrade -y --no-install-recommends && "
                    "apt-get clean && rm -rf /var/lib/apt/lists/*",
                )
            )
        )

    def apk_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("apk_install requires at least one package")
        return self._with(ApkInstall(packages=tuple(sorted(packages))))

    def dnf_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("dnf_install requires at least one package")
        return self._with(DnfInstall(packages=tuple(sorted(packages))))

    def dnf_update(self) -> ImageSpec:
        """Run dnf upgrade to bring base image to latest."""
        return self._with(RunCommands(commands=("dnf upgrade -y && dnf clean all",)))

    def pacman_install(self, *packages: str) -> ImageSpec:
        """Install packages via pacman (Arch Linux). Sorted within layer.

        Supports version pins (``pkg=1.2.3``), git AUR helpers, and exact versions.
        """
        if not packages:
            raise ValueError("pacman_install requires at least one package")
        return self._with(PacmanInstall(packages=tuple(sorted(packages))))

    def pacman_update(self) -> ImageSpec:
        """Run pacman -Syu to bring Arch base to latest."""
        return self._with(RunCommands(commands=("pacman -Syu --noconfirm",)))

    def aur_install(self, *packages: str) -> ImageSpec:
        """Install packages from the AUR (Arch User Repository).

        Uses yay as the AUR helper. Requires yay installed (via run_commands or base image).
        Sorted within layer for hash stability.
        """
        if not packages:
            raise ValueError("aur_install requires at least one package")
        return self._with(AurInstall(packages=tuple(sorted(packages))))

    def zypper_install(self, *packages: str) -> ImageSpec:
        """Install packages via zypper (openSUSE). Sorted within layer."""
        if not packages:
            raise ValueError("zypper_install requires at least one package")
        return self._with(ZypperInstall(packages=tuple(sorted(packages))))

    def zypper_update(self) -> ImageSpec:
        """Run zypper update to bring openSUSE base to latest."""
        return self._with(RunCommands(commands=("zypper update -y",)))

    def yarn_install(self, *packages: str) -> ImageSpec:
        """Install npm packages globally via yarn. Requires nvm_install or base with node."""
        if not packages:
            raise ValueError("yarn_install requires at least one package")
        return self._with(YarnInstall(packages=tuple(sorted(packages))))

    def gem_install(self, *packages: str) -> ImageSpec:
        """Install Ruby gems. Requires Ruby in base image or installed via run_commands."""
        if not packages:
            raise ValueError("gem_install requires at least one package")
        return self._with(GemInstall(packages=tuple(sorted(packages))))

    def go_install(self, *packages: str) -> ImageSpec:
        """Install Go packages. Requires Go in base image or installed via run_commands.

        Supports version pins (``pkg@v1.2.3``) and git URLs.
        """
        if not packages:
            raise ValueError("go_install requires at least one package")
        return self._with(GoInstall(packages=tuple(sorted(packages))))

    def uv_pip_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("uv_pip_install requires at least one package")
        return self._with(UvPipInstall(packages=tuple(sorted(packages))))

    def pip_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("pip_install requires at least one package")
        return self._with(PipInstall(packages=tuple(sorted(packages))))

    def env(self, vars: Mapping[str, str], *, expand: bool = False) -> ImageSpec:
        """Set environment variables (ENV).

        By default (``expand=False``), ``$`` characters are escaped so literal
        values survive Docker build-time substitution intact. Pass
        ``expand=True`` to allow intentional build-time variable expansion such
        as ``{"PATH": "/app/.venv/bin:$PATH"}``.
        """
        sorted_vars = {k: vars[k] for k in sorted(vars)}
        return self._with(Env(vars=frozen_mapping(sorted_vars), expand=expand))

    def arg(self, name: str, default: str | None = None) -> ImageSpec:
        """Declare a build argument (ARG)."""
        return self._with(Arg(name=name, default=default))

    def run_commands(self, *commands: str) -> ImageSpec:
        if not commands:
            raise ValueError("run_commands requires at least one command")
        return self._with(RunCommands(commands=tuple(commands)))

    def workdir(self, path: str) -> ImageSpec:
        """Set the working directory (WORKDIR).

        The path must be a literal: ``$VAR`` expansion (e.g. ``WORKDIR
        $APP_HOME``) is rejected because ``$`` is a shell metacharacter in the
        chown/workdir path validator. Use the resolved literal path instead.
        """
        return self._with(Workdir(path=path))

    def chown(self, path: str, *, uid: int | None = None, gid: int | None = None) -> ImageSpec:
        """Take ownership of ``path`` recursively, creating the directory if needed.

        Ownership defaults to the active user: the numeric uid and gid established by
        the nearest preceding ``.user()`` or ``.switch_user()``, including a selection
        inherited from a parent stage. Pass ``uid`` and ``gid`` together to override.

        Raises:
            ValueError: If only one of ``uid``/``gid`` is given, if no user has been
                selected yet, or if the active user has no statically known numeric
                uid and gid (for example ``switch_user("nobody")``).
        """
        return self._with(Chown(path=path, uid=uid, gid=gid))

    def user(self, *, uid: int, gid: int, name: str, alpine: bool = False) -> ImageSpec:
        """Create a non-root user.

        Args:
            uid: User ID.
            gid: Group ID.
            name: Username (also used for group name and home directory).
            alpine: Set True for Alpine/BusyBox-based images (uses addgroup/adduser -D
                instead of groupadd/useradd). Inferred automatically if .apk_install()
                precedes this layer, but set explicitly if .user() comes before any
                package install on an Alpine base.
        """
        return self._with(User(uid=uid, gid=gid, name=name, alpine=alpine))

    def switch_user(self, user: str, *, home: str | None = None) -> ImageSpec:
        """Emit a bare ``USER <user>`` directive without creating an account.

        Pass ``home`` when switching to a numeric UID or an existing account
        whose home directory differs from ``/home/<user>`` and subsequent
        layers need the home path for caches or tool installs.
        """
        if home is not None:
            validate_fs_path(home, field="switch_user home")
        return self._with(SwitchUser(user=user, home=home))

    def entrypoint(self, commands: Sequence[str] | None) -> ImageSpec:
        normalized: tuple[str, ...] | None = tuple(commands) if commands is not None else None
        return self._with(Entrypoint(commands=normalized))

    def expose(self, *ports: int) -> ImageSpec:
        return self._with(Expose(ports=tuple(sorted(ports))))

    def cmd(self, commands: Sequence[str] | None) -> ImageSpec:
        normalized: tuple[str, ...] | None = tuple(commands) if commands is not None else None
        return self._with(Cmd(commands=normalized))

    def volume(self, *paths: str) -> ImageSpec:
        return self._with(Volume(paths=tuple(sorted(paths))))

    def healthcheck(
        self,
        cmd: str | Sequence[str] | None,
        *,
        interval: str | None = None,
        timeout: str | None = None,
        start_period: str | None = None,
        start_interval: str | None = None,
        retries: int | None = None,
    ) -> ImageSpec:
        """Configure a container healthcheck (``HEALTHCHECK``).

        Pass ``cmd=None`` to disable any inherited healthcheck (``HEALTHCHECK NONE``);
        Docker forbids timing/retry options with ``HEALTHCHECK NONE``.
        Pass a shell string for ``HEALTHCHECK CMD <cmd>`` or a sequence of strings
        for exec-form ``HEALTHCHECK CMD [...]``.
        """
        if cmd is None:
            if any(
                opt is not None
                for opt in (interval, timeout, start_period, start_interval, retries)
            ):
                raise ValueError("healthcheck(None) does not accept timing/retry options")
            normalized_cmd: str | tuple[str, ...] | None = None
        elif isinstance(cmd, str):
            if not cmd or not cmd.strip():
                raise ValueError("healthcheck command cannot be empty")
            normalized_cmd = cmd
        else:
            cmd_tuple = tuple(cmd)
            if not cmd_tuple:
                raise ValueError("healthcheck command sequence cannot be empty")
            normalized_cmd = cmd_tuple
        return self._with(
            Healthcheck(
                cmd=normalized_cmd,
                interval=interval,
                timeout=timeout,
                start_period=start_period,
                start_interval=start_interval,
                retries=retries,
            )
        )

    def copy(
        self,
        src: str | Sequence[str],
        dest: str,
        *,
        content_hash: str | None = None,
        chown: str | None = None,
        ignore: Sequence[str] | None = None,
    ) -> ImageSpec:
        """Copy one or more files or directories into the image (COPY).

        A sequence of two or more sources renders ``COPY s1 s2 ... <dest>``,
        where ``dest`` must be a directory ending in ``/`` — ``docker build``
        treats any other destination as a single file name and rejects the
        copy. Single-source destinations have no such rule.

        For cache busting, the source content is hashed and included in the
        canonical payload. Two modes:

        1. Local source exists: ``copy("./app.py", "/app/app.py")`` — hashes the
           file or directory content automatically, and ``build()`` re-verifies the
           staged bytes against that hash.
        2. Caller provides the hash: ``copy("./artifact.tar", "/app/artifact.tar",
           content_hash="sha256:...")`` — skips construction-time hashing for
           pre-computed digests, large trees, or Dockerfile-only rendering.
           ``content_hash()``, ``tag()``, and ``to_dockerfile()`` then never touch
           the disk. The supplied hash is trusted rather than recomputed at build
           time, but ``build()`` still stages every source, so each path must exist
           locally when the spec is built.

        Optional ``ignore`` accepts segment-aware glob patterns (e.g.
        ``["__pycache__", "*.pyc", "node_modules/", "sub/*.tmp", "dist/**"]``).
        Patterns without ``/`` match the entry basename at any depth; patterns
        containing ``/`` match the relative POSIX path from the copied directory
        root, with ``*`` and ``?`` restricted to a single path segment and ``**``
        matching across segments. Negation patterns starting with ``!`` and
        malformed patterns (for example an invalid character range like ``[z-a]``)
        raise ``ValueError`` at construction time. Ignored files and directories
        are excluded from both content hashing and the staged build context, and
        are never symlink-validated.

        Symlinks inside a copied directory must use a relative target that stays
        inside that directory tree (``link -> target.txt``,
        ``sub/link -> ../shared.txt``) and are staged verbatim. Absolute targets,
        targets that escape the tree, and symlinked copy sources raise
        ``ValueError``, because the build context would otherwise link outside
        itself. Pass the resolved target path (or its parent directory) instead of
        a symlink source.

        If a file doesn't exist AND no ``content_hash`` is provided, raises
        ``FileNotFoundError`` with a clear message.
        """
        ignore_patterns: tuple[str, ...] = ()
        if ignore is not None:
            if isinstance(ignore, str):
                raise ValueError("copy() ignore must be a sequence of patterns, not a bare str")
            cleaned: list[str] = []
            for pat in ignore:
                if not pat or not pat.strip():
                    raise ValueError("copy() ignore patterns cannot be empty or whitespace-only")
                if pat.startswith("!"):
                    raise ValueError(
                        "copy() ignore does not support negation patterns starting with '!'"
                    )
                normalized_pat = _normalize_glob_pattern(pat)
                if normalized_pat:
                    _compile_glob_pattern(normalized_pat)
                cleaned.append(pat)
            ignore_patterns = tuple(sorted(set(cleaned)))

        normalized_src = _normalize_copy_src(src)
        src_paths = _copy_source_paths(normalized_src)
        validate_copy_dest(dest, field="copy dest", source_count=len(src_paths))
        if content_hash is not None:
            return self._with(
                Copy(
                    src=normalized_src,
                    dest=dest,
                    content_hash=content_hash,
                    chown=chown,
                    ignore=ignore_patterns,
                    auto_hashed=False,
                )
            )
        try:
            computed = _hash_paths(src_paths, ignore=ignore_patterns)
        except FileNotFoundError as exc:
            missing = exc.args[0] if exc.args else f"copy() source '{src}' does not exist."
            raise FileNotFoundError(
                f"{missing} "
                f"Either provide a local path that exists, or pass content_hash= "
                f"explicitly: copy({src!r}, {dest!r}, content_hash='sha256:...')"
            ) from None
        return self._with(
            Copy(
                src=normalized_src,
                dest=dest,
                content_hash=computed,
                chown=chown,
                ignore=ignore_patterns,
                auto_hashed=True,
            )
        )

    def copy_from_stage(
        self,
        stage: StageSpec,
        src: str | Sequence[str],
        dest: str,
        *,
        chown: str | None = None,
    ) -> ImageSpec:
        """Copy from a named build stage into this image (COPY --from=<stage>).

        A multi-source copy requires ``dest`` to end in ``/`` — ``docker build``
        treats any other destination as a single file name and rejects the copy.

        The stage's content hash is included in the canonical payload, so changes
        to the stage's spec bust the cache. Identical duplicate stages are
        deduplicated; reusing a stage name with a different spec raises
        ``ValueError``.
        """
        normalized_src = _normalize_copy_src(src)
        validate_copy_dest(
            dest,
            field="copy_from_stage dest",
            source_count=len(_copy_source_paths(normalized_src)),
        )
        collected = self._with_stage(stage)._collect_stages_with_hashes(
            client=None, _warned_pin=[True]
        )
        stage_hash = next(h for s, h in collected if s.name == stage.name)

        with_layer = self._with(
            CopyFromStage(
                stage_name=stage.name,
                stage_hash=stage_hash,
                src=normalized_src,
                dest=dest,
                chown=chown,
            )
        )
        if any(s.name == stage.name for s in with_layer.stages):
            return with_layer
        return with_layer._with_stage(stage)

    def copy_from_image(
        self,
        image: str,
        src: str | Sequence[str],
        dest: str,
        *,
        chown: str | None = None,
    ) -> ImageSpec:
        """Copy files from an external image reference without registering a stage.

        A multi-source copy requires ``dest`` to end in ``/`` — ``docker build``
        treats any other destination as a single file name and rejects the copy.
        """
        normalized_src = _normalize_copy_src(src)
        validate_copy_dest(
            dest,
            field="copy_from_image dest",
            source_count=len(_copy_source_paths(normalized_src)),
        )
        return self._with(CopyFromImage(image=image, src=normalized_src, dest=dest, chown=chown))

    def with_stage(self, name: str) -> StageSpec:
        """Create a named build stage from this spec for use in multi-stage builds."""
        return StageSpec(name=name, spec=self)

    def nvm_install(self, version: str) -> ImageSpec:
        """Install Node.js via nvm. Symlinks node/npm/npx to /usr/local/bin.

        ``version`` must be a concrete selector like ``"20"`` or
        ``"lts/hydrogen"``. Globbed aliases (``"lts/*"``) are intentionally
        rejected: the version renders into a shell-form ``RUN`` line, where
        ``*`` would be shell-expanded.
        """
        return self._with(NvmInstall(version=version))

    def npm_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("npm_install requires at least one package")
        return self._with(NpmInstall(packages=tuple(sorted(packages))))

    def pnpm_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("pnpm_install requires at least one package")
        return self._with(PnpmInstall(packages=tuple(sorted(packages))))

    def brew_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("brew_install requires at least one package")
        return self._with(BrewInstall(packages=tuple(sorted(packages))))

    def rust_install(self) -> ImageSpec:
        """Install Rust via rustup. Sets PATH for cargo/rustc."""
        return self._with(RustInstall())

    def cargo_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("cargo_install requires at least one package")
        return self._with(CargoInstall(packages=tuple(sorted(packages))))

    def uvx_install(self, *packages: str) -> ImageSpec:
        if not packages:
            raise ValueError("uvx_install requires at least one package")
        return self._with(UvxInstall(packages=tuple(sorted(packages))))

    def _build_canonical_payload(
        self,
        *,
        client: Any,
        resolved_digests: dict[str, str],
        buildkit: bool,
        stages_with_hashes: tuple[tuple[StageSpec, str], ...],
        warned_pin: list[bool],
    ) -> dict[str, Any]:
        stage_names = {s.name for s, _ in stages_with_hashes}

        if self.pin_digest and self.base in resolved_digests:
            base_entry: dict[str, Any] = {"ref": self.base, "digest": resolved_digests[self.base]}
        elif (
            self.pin_digest
            and client is None
            and "@" not in self.base
            and self.base not in stage_names
        ):
            if not warned_pin[0]:
                warned_pin[0] = True
                logger.warning(
                    "containerspec.hash.pin_digest_skipped",
                    extra={"reason": "no client available for daemonless target, using tag string"},
                )
            base_entry = {"ref": self.base}
        else:
            base_entry = {"ref": self.base}

        if self.pin_digest and client is None and not warned_pin[0]:
            for layer in self.layers:
                if isinstance(layer, CopyFromImage) and "@" not in layer.image:
                    warned_pin[0] = True
                    logger.warning(
                        "containerspec.hash.pin_digest_skipped",
                        extra={
                            "reason": "no client available for daemonless target, using tag string"
                        },
                    )
                    break

        layers: list[dict[str, Any]] = []
        for index, layer in enumerate(self.layers):
            entry = layer_payload(
                layer,
                resolved_digests=resolved_digests,
                pin_digest=self.pin_digest,
            )
            if isinstance(layer, AddPython):
                entry.update(add_python_bootstrap_identity(self, layer, index, buildkit=buildkit))
            layers.append(entry)

        payload: dict[str, Any] = {
            "base": base_entry,
            "pin_digest": self.pin_digest,
            "layers": layers,
        }
        if not buildkit:
            payload["buildkit"] = False
        if self.distro:
            payload["distro"] = self.distro
        if self.stage_name:
            payload["stage_name"] = self.stage_name
        if stages_with_hashes:
            payload["stages"] = [
                {"name": s.name, "hash": stage_hash} for s, stage_hash in stages_with_hashes
            ]
        return payload

    def _collect_stages_with_hashes(
        self,
        *,
        client: Any = None,
        resolved_digests: dict[str, str] | None = None,
        buildkit: bool = True,
        _memo: dict[int, tuple[str, tuple[tuple[StageSpec, str], ...]]] | None = None,
        _warned_pin: list[bool] | None = None,
    ) -> tuple[tuple[StageSpec, str], ...]:
        """Collect transitive stages in dependency order and hash each stage bottom-up once.

        Raises ``ValueError`` if two stages share a name with different specs.
        """
        digests = resolved_digests if resolved_digests is not None else {}
        memo = _memo if _memo is not None else {}
        warned_pin = _warned_pin if _warned_pin is not None else [False]

        ordered: list[tuple[StageSpec, str]] = []
        seen: dict[str, str] = {}

        def _add(stage: StageSpec, stage_hash: str) -> None:
            if stage.name in seen:
                if seen[stage.name] != stage_hash:
                    raise ValueError(
                        f"Conflicting duplicate stage name {stage.name!r}: "
                        f"two stages share the name {stage.name!r} with different specs"
                    )
                return
            seen[stage.name] = stage_hash
            ordered.append((stage, stage_hash))

        def _visit(stage: StageSpec) -> None:
            spec_id = id(stage.spec)
            if spec_id in memo:
                stage_hash, dep_entries = memo[spec_id]
                for dep_stage, dep_hash in dep_entries:
                    _add(dep_stage, dep_hash)
                _add(stage, stage_hash)
                return

            dep_entries = stage.spec._collect_stages_with_hashes(
                client=client,
                resolved_digests=digests,
                buildkit=buildkit,
                _memo=memo,
                _warned_pin=warned_pin,
            )
            for dep_stage, dep_hash in dep_entries:
                _add(dep_stage, dep_hash)

            payload = stage.spec._build_canonical_payload(
                client=client,
                resolved_digests=digests,
                buildkit=buildkit,
                stages_with_hashes=dep_entries,
                warned_pin=warned_pin,
            )
            stage_hash = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
            memo[spec_id] = (stage_hash, dep_entries)
            _add(stage, stage_hash)

        for stage in self.stages:
            _visit(stage)

        return tuple(ordered)

    def _collect_stages(self) -> tuple[StageSpec, ...]:
        """Collect all stages transitively in dependency order, deduplicating identical stages.

        Raises ``ValueError`` if two stages share a name with different specs.
        """
        return tuple(
            stage for stage, _ in self._collect_stages_with_hashes(client=None, _warned_pin=[True])
        )

    def _resolve_digest(self, *, client: Any) -> str | None:
        if not self.pin_digest or client is None or "@" in self.base:
            return None
        digest = client.images.get_registry_data(self.base).id
        return str(digest) if digest is not None else None

    def _resolve_all_digests(self, *, client: Any) -> dict[str, str]:
        """Resolve registry digests once for all unique pinned image refs across stages and self."""
        if client is None:
            return {}
        stages = self._collect_stages()
        stage_names = {s.name for s in stages}
        resolved: dict[str, str] = {}

        def _resolve_ref(ref: str) -> None:
            if "@" not in ref and ref not in resolved:
                digest = client.images.get_registry_data(ref).id
                if digest is not None:
                    resolved[ref] = str(digest)

        for spec in (*(s.spec for s in stages), self):
            if not spec.pin_digest:
                continue
            if spec.base not in stage_names:
                _resolve_ref(spec.base)
            for layer in spec.layers:
                if isinstance(layer, CopyFromImage):
                    _resolve_ref(layer.image)

        return resolved

    def _canonical_payload(
        self,
        *,
        client: Any,
        resolved_digests: dict[str, str] | None = None,
        buildkit: bool = True,
    ) -> dict[str, Any]:
        digests = (
            resolved_digests
            if resolved_digests is not None
            else self._resolve_all_digests(client=client)
        )
        warned_pin = [False]
        stages_with_hashes = self._collect_stages_with_hashes(
            client=client,
            resolved_digests=digests,
            buildkit=buildkit,
            _warned_pin=warned_pin,
        )
        return self._build_canonical_payload(
            client=client,
            resolved_digests=digests,
            buildkit=buildkit,
            stages_with_hashes=stages_with_hashes,
            warned_pin=warned_pin,
        )

    def _canonical_json(
        self,
        *,
        client: Any,
        resolved_digests: dict[str, str] | None = None,
        buildkit: bool = True,
    ) -> str:
        return json.dumps(
            self._canonical_payload(
                client=client, resolved_digests=resolved_digests, buildkit=buildkit
            ),
            sort_keys=True,
        )

    def _content_hash(
        self,
        *,
        client: Any = None,
        resolved_digests: dict[str, str] | None = None,
        buildkit: bool = True,
    ) -> str:
        return hashlib.sha256(
            self._canonical_json(
                client=client, resolved_digests=resolved_digests, buildkit=buildkit
            ).encode()
        ).hexdigest()

    def content_hash(self, *, client: Any = None, buildkit: bool = True) -> str:
        return self._content_hash(client=client, buildkit=buildkit)

    def tag(self, name: str, *, client: Any = None, buildkit: bool = True) -> str:
        return f"{name}:sha-{self.content_hash(client=client, buildkit=buildkit)[:16]}"

    def to_dockerfile(self, *, buildkit: bool = True) -> str:
        """Generate a Dockerfile from the layer sequence. Pure — no Docker needed."""
        return self._render_dockerfile(from_ref=self.base, buildkit=buildkit)

    def _to_build_dockerfile(
        self,
        *,
        client: Any,
        buildkit: bool = True,
        resolved_digests: dict[str, str] | None = None,
    ) -> str:
        digests = (
            resolved_digests
            if resolved_digests is not None
            else self._resolve_all_digests(client=client)
        )
        from_ref = self.base
        if self.pin_digest and self.base in digests:
            from_ref = f"{self.base}@{digests[self.base]}"
        return self._render_dockerfile(
            from_ref=from_ref,
            buildkit=buildkit,
            resolved_digests=digests,
        )

    def _render_dockerfile(
        self,
        *,
        from_ref: str,
        buildkit: bool = True,
        include_header: bool = True,
        stage_as: str | None = None,
        resolved_digests: dict[str, str] | None = None,
        include_stages: bool = True,
    ) -> str:
        lines: list[str] = []
        if include_header and buildkit:
            lines.append("# syntax=docker/dockerfile:1.7")

        digests = resolved_digests or {}
        collected_stages: tuple[StageSpec, ...] = ()
        if include_stages:
            collected_stages = self._collect_stages()
            for stage in collected_stages:
                stage_from = stage.spec.base
                if stage.spec.pin_digest and stage_from in digests:
                    stage_from = f"{stage_from}@{digests[stage_from]}"
                stage_df = stage.spec._render_dockerfile(
                    from_ref=stage_from,
                    buildkit=buildkit,
                    include_header=False,
                    stage_as=stage.name,
                    resolved_digests=digests,
                    include_stages=False,
                )
                lines.extend(stage_df.rstrip("\n").split("\n"))
                lines.append("")

        effective_stage_as = stage_as if stage_as is not None else self.stage_name
        if effective_stage_as is not None:
            validated_as = validate_name(effective_stage_as, field="stage name")
            if include_stages and any(s.name == validated_as for s in collected_stages):
                raise ValueError(
                    f"Final stage name {validated_as!r} conflicts with an earlier stage of the same name"
                )
            field = "stage base image" if stage_as is not None else "base image"
            validated_from = validate_image_ref(from_ref, field=field)
            lines.append(f"FROM {validated_from} AS {validated_as}")
        else:
            validated_from = validate_image_ref(from_ref, field="base image")
            lines.append(f"FROM {validated_from}")

        ctx = build_render_context(self, up_to=0, buildkit=buildkit)
        for i, layer in enumerate(self.layers):
            lines.append("")
            lines.extend(render_layer(self, layer, i, ctx, resolved_digests=digests))
            ctx.update(layer)
        return "\n".join(lines) + "\n"

    def _prepare_build_context(self, dockerfile: str) -> tuple[str, str]:
        """Create a build context directory from Copy layers across all stages.

        Collects Copy layers from the main spec AND all transitive stage specs,
        copies their local sources into a temp context directory (preserving
        intra-tree symlinks so staged bytes match what was hashed), verifies
        auto-hashed sources have not changed since spec construction, and rewrites
        COPY lines in the Dockerfile to use context-relative paths.

        A build context can only be staged from real local paths, so every source
        must exist on disk — an explicit ``content_hash=`` skips construction-time
        hashing, never build-time staging.

        Returns ``(context_path, effective_dockerfile)``. The effective
        Dockerfile is the one backends must build: rewritten when a staged
        context was created, the input unchanged otherwise.
        """
        copy_layers_in_order: list[Copy] = []
        for stage in self._collect_stages():
            copy_layers_in_order.extend(
                layer for layer in stage.spec.layers if isinstance(layer, Copy)
            )
        copy_layers_in_order.extend(layer for layer in self.layers if isinstance(layer, Copy))

        if not copy_layers_in_order:
            return ".", dockerfile

        context_dir = tempfile.mkdtemp(prefix="containerspec-context-")
        staged: set[str] = set()
        layer_maps: list[dict[str, str]] = []

        try:
            for layer in copy_layers_in_order:
                layer_map: dict[str, str] = {}
                for src in layer.src_paths:
                    src_path = Path(src)
                    try:
                        st = os.lstat(src_path)
                    except (FileNotFoundError, NotADirectoryError):
                        raise FileNotFoundError(
                            f"copy() source {src!r} does not exist at build time. "
                            "build() stages every copy() source into the build context, so "
                            "each one must exist locally; only ignore= accepts glob "
                            "patterns. Use content_hash= to render a Dockerfile without "
                            "local sources."
                        ) from None
                    if stat.S_ISLNK(st.st_mode):
                        raise _symlinked_source_error(src)
                    dest_name = _staged_name(src, basename=src_path.name, ignore=layer.ignore)
                    layer_map[src] = dest_name
                    # The same (source, ignore) pair may be copied to several destinations;
                    # stage it once.
                    if dest_name not in staged:
                        staged.add(dest_name)
                        ctx_dest = Path(context_dir) / dest_name
                        ctx_dest.parent.mkdir(parents=True, exist_ok=True)
                        if stat.S_ISDIR(st.st_mode):
                            ignore_fn = (
                                _make_copytree_ignore(src_path, layer.ignore)
                                if layer.ignore
                                else None
                            )
                            # Validate the source tree, so a rejected link is reported by the
                            # path the caller wrote. ``copytree(symlinks=True)`` copies link
                            # targets verbatim, and the staged re-hash below re-checks
                            # containment as a backstop against a staging defect.
                            _validate_tree_symlinks(src_path, layer.ignore)
                            shutil.copytree(src_path, ctx_dest, symlinks=True, ignore=ignore_fn)
                        else:
                            shutil.copy2(src_path, ctx_dest)

                if layer.auto_hashed:
                    staged_pairs = [
                        (src, Path(context_dir) / layer_map[src]) for src in layer.src_paths
                    ]
                    staged_hash = _hash_staged_paths(staged_pairs, ignore=layer.ignore)
                    if staged_hash != layer.content_hash:
                        raise ValueError(
                            f"copy() source {layer.src!r} changed after spec construction "
                            f"(expected {layer.content_hash[:16]}, got {staged_hash[:16]}). "
                            "Reconstruct the ImageSpec to include the updated files."
                        )

                layer_maps.append(layer_map)

            rewritten_lines: list[str] = []
            copy_idx = 0
            for line in dockerfile.splitlines():
                if line.startswith("COPY "):
                    tokens = line.split(" ")
                    flag_end = 1
                    while flag_end < len(tokens) and tokens[flag_end].startswith("--"):
                        flag_end += 1
                    flags = tokens[1:flag_end]
                    if (
                        not any(f.startswith("--from=") for f in flags)
                        and len(tokens) - flag_end >= 2
                    ):
                        sources = tokens[flag_end:-1]
                        dest = tokens[-1]
                        if copy_idx < len(copy_layers_in_order):
                            expected = copy_layers_in_order[copy_idx]
                            if tuple(sources) == expected.src_paths and dest == expected.dest:
                                layer_map = layer_maps[copy_idx]
                                copy_idx += 1
                                new_sources = [layer_map.get(s, s) for s in sources]
                                rewritten_lines.append(
                                    " ".join(["COPY", *flags, *new_sources, dest])
                                )
                                continue
                rewritten_lines.append(line)

            if copy_idx != len(copy_layers_in_order):
                raise RuntimeError(
                    f"Failed to rewrite all COPY instructions in build context: "
                    f"rewrote {copy_idx} of {len(copy_layers_in_order)} copy layers"
                )

            rewritten_dockerfile = "\n".join(rewritten_lines) + (
                "\n" if dockerfile.endswith("\n") else ""
            )
            df_path = Path(context_dir) / "Dockerfile"
            df_path.write_text(rewritten_dockerfile)
        except BaseException:
            _remove_context_dir(context_dir)
            raise

        return context_dir, rewritten_dockerfile

    def _enrich_result(self, result: Any) -> Any:
        from containerspec.targets import BuiltImage

        if isinstance(result, BuiltImage):
            return replace(
                result,
                hf_home=self._resolve_hf_home(),
                uid=self._resolve_uid(),
            )
        return result

    def _parent_stage(self) -> StageSpec | None:
        for stage in self.stages:
            if stage.name == self.base:
                return stage
        return None

    def resolve_chown_uid_gid(self, chown: Chown, *, index: int) -> tuple[int, int]:
        """Resolve the uid/gid a ``chown`` layer applies, honouring the active user."""
        if chown.uid is not None and chown.gid is not None:
            return (
                validate_int(chown.uid, field="chown uid"),
                validate_int(chown.gid, field="chown gid"),
            )
        if chown.uid is not None or chown.gid is not None:
            raise ValueError(
                f'chown("{chown.path}"): uid and gid must both be specified or both omitted'
            )
        ctx = build_render_context(self, up_to=index)
        if not ctx.has_selected_user:
            raise ValueError(
                f'chown("{chown.path}"): no preceding .user() or .switch_user() layer. '
                f"Add .user() or .switch_user() before .chown(), or pass uid= and gid= "
                f"explicitly."
            )
        if ctx.uid is None or ctx.gid is None:
            raise ValueError(
                f'chown("{chown.path}"): the active user {ctx.user_directive!r} has no '
                f"statically known numeric uid and gid. Pass uid= and gid= to .chown(), "
                f"or switch with a numeric uid:gid."
            )
        return (
            validate_int(ctx.uid, field="chown uid (from active user)"),
            validate_int(ctx.gid, field="chown gid (from active user)"),
        )

    async def build(
        self,
        target: str | BuildTarget,
        *,
        client: Any = None,
        backend: Any = None,
    ) -> Any:
        """Build an artifact for the given target.

        Blocking Docker client, digest lookup, cache check, and build-context
        staging operations are offloaded to worker threads via
        ``asyncio.to_thread`` so concurrent builds do not block the event loop.
        Cancelling mid-build still removes a staged context: whichever of the caller
        and the staging worker finishes second owns that removal.
        """
        from containerspec.backends import auto_detect_backend
        from containerspec.targets import DockerTarget

        if isinstance(target, str):
            target = DockerTarget(name=target)
        if client is None and target.needs_client:
            import docker

            client = await asyncio.to_thread(docker.from_env)
        if backend is None:
            backend = await asyncio.to_thread(auto_detect_backend, target=target, client=client)

        use_buildkit = bool(getattr(backend, "supports_buildkit", True))
        resolved_digests = await asyncio.to_thread(self._resolve_all_digests, client=client)
        hash_str = self._content_hash(
            client=client, resolved_digests=resolved_digests, buildkit=use_buildkit
        )
        hash_16 = hash_str[:16]

        logger.info(
            "containerspec.build.start",
            extra={
                "target": type(target).__name__,
                "hash": hash_16,
                "base": self.base,
                "backend": type(backend).__name__,
                "buildkit": use_buildkit,
            },
        )

        if await asyncio.to_thread(target.exists, hash=hash_16, client=client):
            logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
            cached = await asyncio.to_thread(target.result_from_cache, hash=hash_16, client=client)
            return self._enrich_result(cached)

        logger.info("containerspec.build.cache_miss", extra={"hash": hash_16})

        tag = f"{target.name}:sha-{hash_16}"
        canonical = self._canonical_json(
            client=client, resolved_digests=resolved_digests, buildkit=use_buildkit
        )
        dockerfile = self._to_build_dockerfile(
            client=client,
            buildkit=use_buildkit,
            resolved_digests=resolved_digests,
        )
        pull = not self.pin_digest

        staging = _StagingHandoff()
        try:
            context_path, dockerfile = await asyncio.to_thread(
                staging.stage, functools.partial(self._prepare_build_context, dockerfile)
            )
            try:
                result = await target.export(
                    dockerfile=dockerfile,
                    tag=tag,
                    canonical_json=canonical,
                    client=client,
                    backend=backend,
                    pull=pull,
                    context_path=context_path,
                )
            except MissingToolError:
                raise
            except Exception as e:
                dockerfile_debug_path: str | None = None
                write_err: OSError | None = None
                fd: int | None = None
                candidate_path: str | None = None
                try:
                    fd, candidate_path = tempfile.mkstemp(
                        suffix=".Dockerfile", prefix=f"containerspec-failed-{hash_16}-"
                    )
                    with os.fdopen(fd, "w") as f:
                        fd = None
                        f.write(dockerfile)
                    dockerfile_debug_path = candidate_path
                except OSError as err:
                    write_err = err
                    if fd is not None:
                        with contextlib.suppress(OSError):
                            os.close(fd)
                    if candidate_path is not None:
                        with contextlib.suppress(OSError):
                            Path(candidate_path).unlink(missing_ok=True)

                logger.error(
                    "containerspec.build.failed",
                    extra={
                        "hash": hash_16,
                        "dockerfile": dockerfile_debug_path,
                        "error": str(e),
                    },
                )
                if dockerfile_debug_path is not None:
                    message = (
                        f"Build failed for {target.name}:sha-{hash_16}. "
                        f"Failed Dockerfile saved to {dockerfile_debug_path}"
                    )
                else:
                    message = (
                        f"Build failed for {target.name}:sha-{hash_16}. "
                        f"Failed to save debug Dockerfile ({write_err})"
                    )
                raise BuildError(message, dockerfile_path=dockerfile_debug_path) from e
        finally:
            # The staged context holds a full copy of the user's sources; it must
            # not survive the build, success or failure. When a worker is still
            # staging it owns the removal instead (see _StagingHandoff). Removal
            # runs inline on purpose: offloading it would let a second cancellation
            # abandon the cleanup.
            staged_dir = staging.release()
            if staged_dir is not None:
                _remove_context_dir(staged_dir)
        logger.info("containerspec.build.complete", extra={"hash": hash_16, "tag": tag})
        return self._enrich_result(result)

    def _resolve_hf_home(self) -> str | None:
        """Resolve HF_HOME from env layers (last one wins) or the active user's home.

        Returns ``None`` when a non-root user is active and its home directory is not
        statically known, rather than claiming root's cache directory.
        """
        current: ImageSpec | None = self
        while current is not None:
            for layer in reversed(current.layers):
                if isinstance(layer, Env) and "HF_HOME" in layer.vars:
                    return layer.vars["HF_HOME"]
            parent = current._parent_stage()
            current = parent.spec if parent is not None else None
        home = build_render_context(self).known_home
        if home is None:
            return None
        return f"{home}/.cache/huggingface"

    def _resolve_uid(self) -> int | None:
        """Resolve uid from user/switch_user layers and inherited stages."""
        return build_render_context(self).uid

    def __repr__(self) -> str:
        return f"ImageSpec(base={self.base!r}, layers={len(self.layers)})"
