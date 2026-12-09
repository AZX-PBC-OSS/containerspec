"""ImageSpec — fluent, immutable image specification."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import tors

from containerspec._process import RedactedText, bind_output_redaction, redact_text
from containerspec._staging import (
    StagingHandoff,
    bind_staging_handoff,
    compile_glob_pattern,
    ensure_ignore_has_directory,
    hash_copy_sources,
    hash_staged_copy_sources,
    make_copytree_ignore,
    remove_tree,
    remove_tree_async,
    require_ignore_directory,
    staged_name,
    symlinked_source_error,
    validate_tree_symlinks,
)
from containerspec.backends import BuildError
from containerspec.distros import validate_distro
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
    uv_image_ref,
)
from containerspec.renderers import (
    RenderContext,
    build_render_context,
    copy_src_tokens,
    format_directive_value,
    render_layer,
)
from containerspec.rootfs import MissingToolError
from containerspec.validation import (
    escape_copy_literal,
    require_buildkit_for_uv_version,
    validate_copy_dest,
    validate_fs_path,
    validate_image_ref,
    validate_int,
    validate_name,
    validate_uv_pin,
)

if TYPE_CHECKING:
    from containerspec.targets import BuildTarget

logger = logging.getLogger("containerspec")

# Credential markers matched as ASCII case-insensitive substrings of an
# ``ENV``/``ARG`` name, so compound spellings such as ``PGPASSWORD``,
# ``SSL_CERTIFICATE``, and ``CREDS`` keep their short bare values redacted.
_SENSITIVE_KEY_MATCHER: Final[tors.CompiledKeyMatcher] = tors.CompiledKeyMatcher(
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
_BARE_REDACTION_MIN_LENGTH: Final[int] = 16

# Memoization key for staged content hashes: the (source, staged name) pairs plus
# the layer's ignore patterns. The same sources staged to several destinations
# hash once.
type _StagedHashKey = tuple[tuple[tuple[str, str], ...], tuple[str, ...]]


@dataclass(frozen=True)
class StageSpec:
    """A named build stage for multi-stage Dockerfiles."""

    name: str
    spec: ImageSpec


def _serialize_canonical_payload(payload: dict[str, Any]) -> str:
    """Serialize a canonical payload dict deterministically for hashing and metadata."""
    return json.dumps(payload, sort_keys=True)


def _hash_canonical_json(canonical_json: str) -> str:
    """Return the SHA-256 hex digest of a canonical JSON payload string."""
    return hashlib.sha256(canonical_json.encode()).hexdigest()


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


def _unpinned_image_ref(layer: Layer, *, buildkit: bool) -> str | None:
    """Return the tag-only image reference this layer wants pinned, if any.

    Drives both digest resolution and the ``pin_digest_skipped`` warning so the
    two never disagree about which layers need a registry lookup. uv images only
    exist when BuildKit rendering copies them from the registry.
    """
    if isinstance(layer, CopyFromImage):
        return None if "@" in layer.image else layer.image
    if isinstance(layer, AddPython) and buildkit:
        uv_version, uv_digest = validate_uv_pin(layer.uv_version, layer.uv_digest)
        if uv_version is not None and uv_digest is None:
            return uv_image_ref(uv_version)
    return None


def _save_failed_dockerfile(dockerfile: str, *, hash_16: str) -> tuple[str | None, OSError | None]:
    """Save the Dockerfile of a failed build so an operator can reproduce it.

    Returns ``(path, write_error)``. A partially written file is removed on a
    best-effort basis.
    """
    fd: int | None = None
    candidate_path: str | None = None
    try:
        fd, candidate_path = tempfile.mkstemp(
            suffix=".Dockerfile", prefix=f"containerspec-failed-{hash_16}-"
        )
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = None
            f.write(dockerfile)
        return candidate_path, None
    except OSError as err:
        if fd is not None:
            with contextlib.suppress(OSError):
                os.close(fd)
        if candidate_path is not None:
            with contextlib.suppress(OSError):
                Path(candidate_path).unlink(missing_ok=True)
        return None, err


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
        validated_distro = validate_distro(distro)
        return cls(
            base=base,
            pin_digest=pin_digest,
            layers=(),
            stages=(),
            distro=validated_distro,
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
        validated_distro = validate_distro(distro)
        effective_distro = validated_distro if validated_distro is not None else stage.spec.distro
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

    def add_python(
        self,
        version: str,
        *,
        uv_version: str | None = None,
        uv_digest: str | None = None,
    ) -> ImageSpec:
        """Install Python via uv and create a virtual environment.

        The environment is created at ``/opt/venv`` when running as root, or
        ``{home}/.venv`` when a non-root user is active.

        ``version`` must be a single selector like ``"3.12"`` or
        ``"pypy@3.10"``. uv's range-specifier syntax (``">=3.12,<3.13"``) is
        intentionally rejected: the version renders into a shell-form ``RUN``
        line, where ``<``/``>`` would be interpreted as redirections.

        By default, BuildKit rendering copies ``uv``/``uvx`` from a digest-pinned
        ``ghcr.io/astral-sh/uv`` image; portable rendering downloads a
        SHA-256-verified ``uv`` release tarball. BusyBox bases are rejected at
        render time in both modes: uv-managed Python needs a glibc or musl loader
        that BusyBox does not provide.

        ``uv_version`` selects a specific uv release instead of the built-in one (for
        example ``"0.14.0"``). With ``pin_digest=True`` (the default), build-time
        digest resolution pins its image manifest when a Docker client is
        available; ``to_dockerfile()`` stays tag-only and network-free. ``uv_digest``
        additionally pins that image's manifest digest, requires an explicit
        ``uv_version``, and always stays pinned even with ``pin_digest=False``.
        Both are validated here and rejected for portable rendering
        (``buildkit=False``), which can only verify the built-in tarball.
        """
        normalized_uv_version, normalized_uv_digest = validate_uv_pin(uv_version, uv_digest)
        return self._with(
            AddPython(
                version=version,
                uv_version=normalized_uv_version,
                uv_digest=normalized_uv_digest,
            )
        )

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

    def arg(
        self,
        name: str,
        default: str | None = None,
        *,
        expand: bool = False,
    ) -> ImageSpec:
        """Declare a build argument (ARG).

        By default (``expand=False``), ``$`` characters in ``default`` are
        escaped so literal values survive Docker build-time substitution intact.
        Pass ``expand=True`` to allow intentional build-time variable expansion
        such as ``arg("SUB", "$BASE/app", expand=True)``.
        """
        return self._with(Arg(name=name, default=default, expand=expand))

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
        canonical payload. The hash covers source content, kind, and the name
        each file contributes to the image, but never the host parent directory
        a source happens to live in — so identical inputs staged from a fresh
        scratch directory per run share a cache key, while distinct file
        basenames still produce distinct ones. Two modes:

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

        Optional ``ignore`` filters entries inside copied directories using
        segment-aware glob patterns (e.g.
        ``["__pycache__", "*.pyc", "node_modules/", "sub/*.tmp", "dist/**"]``).
        ``ignore`` applies only to directory sources and raises ``ValueError``
        when every source is a non-directory (at construction time when
        auto-hashing, or at build-context staging time when ``content_hash=`` is
        supplied). Multi-source copies that mix directories and regular files
        filter the directories and copy explicitly named files verbatim.
        Patterns without ``/`` match the entry basename at any depth; patterns
        containing ``/`` match the relative POSIX path from the copied directory
        root, with ``*`` and ``?`` restricted to a single path segment and ``**``
        matching across segments. Patterns ending with a trailing ``/`` (such as
        ``"build/"`` or ``"node_modules/"``) match directories only, leaving
        same-named regular files and symlinks untouched. Negation patterns
        starting with ``!`` and malformed patterns (for example an invalid
        character range like ``[z-a]``) raise ``ValueError`` at construction
        time. Ignored files and directories are excluded from both content
        hashing and the staged build context, and are never symlink-validated.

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
                compile_glob_pattern(pat)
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
        if ignore_patterns:
            ensure_ignore_has_directory(src_paths)
        try:
            source_hash = hash_copy_sources(src_paths, ignore=ignore_patterns)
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
                content_hash=source_hash.digest,
                chown=chown,
                ignore=ignore_patterns,
                auto_hashed=True,
                src_is_dir=source_hash.src_is_dir,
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
        self._with_stage(stage)._collect_stages()

        with_layer = self._with(
            CopyFromStage(
                stage_name=stage.name,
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

        Emits ``COPY --from=<image>`` in both ``buildkit=True`` and
        ``buildkit=False`` modes (or ``COPY --from=<image>@sha256:...`` at build
        time when ``pin_digest=True`` and a Docker client resolves the digest).
        This is supported by BuildKit and classic Docker (including
        ``DockerBackend``), but rejected by remote builders that disallow
        external-image ``COPY --from``.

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

        if (
            self.pin_digest
            and client is None
            and not warned_pin[0]
            and any(
                _unpinned_image_ref(layer, buildkit=buildkit) is not None for layer in self.layers
            )
        ):
            warned_pin[0] = True
            logger.warning(
                "containerspec.hash.pin_digest_skipped",
                extra={"reason": "no client available for daemonless target, using tag string"},
            )

        from_ref = self.base
        if self.pin_digest and self.base in resolved_digests:
            from_ref = f"{self.base}@{resolved_digests[self.base]}"

        layers = [
            layer_payload(
                layer,
                resolved_digests=resolved_digests,
                pin_digest=self.pin_digest,
            )
            for layer in self.layers
        ]
        rendered_lines = self._render_stage_body(
            from_ref=from_ref,
            buildkit=buildkit,
            include_header=True,
            stage_as=self.stage_name,
            resolved_digests=resolved_digests,
            # Copy sources render canonically so this identity survives a fresh
            # scratch parent per run; every other directive renders verbatim.
            canonical_copy_sources=True,
        )
        render_sha256 = hashlib.sha256(
            ("\n".join(rendered_lines) + "\n").encode("utf-8")
        ).hexdigest()

        payload: dict[str, Any] = {
            "base": base_entry,
            "pin_digest": self.pin_digest,
            "layers": layers,
            "render_sha256": render_sha256,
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
            stage_hash = _hash_canonical_json(_serialize_canonical_payload(payload))
            memo[spec_id] = (stage_hash, dep_entries)
            _add(stage, stage_hash)

        for stage in self.stages:
            _visit(stage)

        return tuple(ordered)

    def _collect_stages(
        self,
        *,
        _memo: dict[int, tuple[StageSpec, ...]] | None = None,
    ) -> tuple[StageSpec, ...]:
        """Collect all stages transitively in dependency order, deduplicating identical stages.

        Raises ``ValueError`` if two stages share a name with different specs.
        """
        memo = _memo if _memo is not None else {}
        ordered: list[StageSpec] = []
        seen_specs: dict[str, ImageSpec] = {}

        def _add(stage: StageSpec) -> None:
            existing = seen_specs.get(stage.name)
            if existing is not None:
                if existing is not stage.spec and existing != stage.spec:
                    raise ValueError(
                        f"Conflicting duplicate stage name {stage.name!r}: "
                        f"two stages share the name {stage.name!r} with different specs"
                    )
                return
            seen_specs[stage.name] = stage.spec
            ordered.append(stage)

        def _visit(stage: StageSpec) -> None:
            spec_id = id(stage.spec)
            deps = memo.get(spec_id)
            if deps is None:
                deps = stage.spec._collect_stages(_memo=memo)
                memo[spec_id] = deps
            for dep in deps:
                _add(dep)
            _add(stage)

        for stage in self.stages:
            _visit(stage)

        return tuple(ordered)

    def _resolve_all_digests(self, *, client: Any, buildkit: bool) -> dict[str, str]:
        """Resolve registry digests once for all unique pinned image refs across stages and self."""
        if client is None:
            return {}
        stages = self._collect_stages()
        specs = (*(s.spec for s in stages), self)
        if not buildkit:
            # A portable custom uv pin is known to be invalid. Reject it before
            # registry work so a registry failure cannot mask the actionable error.
            for spec in specs:
                for layer in spec.layers:
                    if isinstance(layer, AddPython):
                        uv_version, _ = validate_uv_pin(layer.uv_version, layer.uv_digest)
                        require_buildkit_for_uv_version(uv_version, buildkit=False)
        stage_names = {s.name for s in stages}
        resolved: dict[str, str] = {}

        def _resolve_ref(ref: str) -> None:
            if "@" not in ref and ref not in resolved:
                digest = client.images.get_registry_data(ref).id
                if digest is not None:
                    resolved[ref] = str(digest)

        for spec in specs:
            if not spec.pin_digest:
                continue
            if spec.base not in stage_names:
                _resolve_ref(spec.base)
            for layer in spec.layers:
                ref = _unpinned_image_ref(layer, buildkit=buildkit)
                if ref is not None:
                    _resolve_ref(ref)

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
            else self._resolve_all_digests(client=client, buildkit=buildkit)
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
        return _serialize_canonical_payload(
            self._canonical_payload(
                client=client, resolved_digests=resolved_digests, buildkit=buildkit
            )
        )

    def _content_hash(
        self,
        *,
        client: Any = None,
        resolved_digests: dict[str, str] | None = None,
        buildkit: bool = True,
    ) -> str:
        return _hash_canonical_json(
            self._canonical_json(
                client=client, resolved_digests=resolved_digests, buildkit=buildkit
            )
        )

    def content_hash(self, *, client: Any = None, buildkit: bool = True) -> str:
        """Return the SHA-256 content hash for this spec.

        Two inputs affect the computed hash and must match how ``build()`` runs
        if you precompute a hash ahead of time:

        1. ``client`` and base digest pinning: when ``pin_digest=True`` (the
           default), ``build()`` resolves registry manifest digests through
           ``client`` for Docker-client targets (such as ``DockerTarget``),
           whereas daemonless targets or calling ``content_hash()`` with
           ``client=None`` hash the raw image tag string without pinning.
        2. ``buildkit`` mode: ``build()`` derives ``buildkit`` from
           ``backend.supports_buildkit`` (``True`` for BuildKit and Buildah,
           ``False`` for ``DockerBackend``), while ``content_hash()`` defaults
           to ``buildkit=True``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise.

        To match a build's exact hash, pass the same ``client`` and ``buildkit``
        mode that ``build()`` will use, or consume the hash/tag on the artifact
        returned by ``build()`` (for example ``BuiltImage.tag``) directly.
        """
        return self._content_hash(client=client, buildkit=buildkit)

    def tag(self, name: str, *, client: Any = None, buildkit: bool = True) -> str:
        """Return the content-hashed tag ``{name}:sha-{hash[:16]}``.

        Two inputs affect the computed tag and must match how ``build()`` runs
        if you precompute a tag ahead of time:

        1. ``client`` and base digest pinning: when ``pin_digest=True`` (the
           default), ``build()`` resolves registry manifest digests through
           ``client`` for Docker-client targets (such as ``DockerTarget``),
           whereas daemonless targets or calling ``tag()`` with ``client=None``
           hash the raw image tag string without pinning.
        2. ``buildkit`` mode: ``build()`` derives ``buildkit`` from
           ``backend.supports_buildkit`` (``True`` for BuildKit and Buildah,
           ``False`` for ``DockerBackend``), while ``tag()`` defaults to
           ``buildkit=True``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise.

        To match a build's exact tag, pass the same ``client`` and ``buildkit``
        mode that ``build()`` will use, or consume ``BuiltImage.tag`` directly
        from the result of ``build()``.
        """
        return f"{name}:sha-{self.content_hash(client=client, buildkit=buildkit)[:16]}"

    def to_dockerfile(self, *, buildkit: bool = True) -> str:
        """Generate a Dockerfile from the layer sequence. Pure — no Docker needed.

        With ``buildkit=True`` (default), emits ``# syntax=docker/dockerfile:1.7``,
        BuildKit ``--mount=type=cache`` flags, and, for ``add_python()`` without a
        custom ``uv_version``, digest-pinned ``COPY --from=ghcr.io/astral-sh/uv:...``.

        With ``buildkit=False``, omits ``# syntax=docker/dockerfile:1.7``, omits
        ``--mount=type=cache`` flags, and switches ``add_python()`` to a
        SHA-256-verified tarball download (avoiding implicit BuildKit directives
        and implicit external-image ``COPY --from``). Explicit
        ``copy_from_image()`` layers still emit ``COPY --from=<image>``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise: portable rendering can only verify the
        built-in uv tarball against its baked-in checksums.
        """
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
            else self._resolve_all_digests(client=client, buildkit=buildkit)
        )
        from_ref = self.base
        if self.pin_digest and self.base in digests:
            from_ref = f"{self.base}@{digests[self.base]}"
        return self._render_dockerfile(
            from_ref=from_ref,
            buildkit=buildkit,
            resolved_digests=digests,
        )

    def _render_stage_body(
        self,
        *,
        from_ref: str,
        buildkit: bool,
        include_header: bool,
        stage_as: str | None,
        resolved_digests: Mapping[str, str],
        canonical_copy_sources: bool = False,
    ) -> list[str]:
        """Render the optional syntax header, ``FROM`` line, and layers for a single stage."""
        lines: list[str] = []
        if include_header and buildkit:
            lines.append("# syntax=docker/dockerfile:1.7")

        validated_from = validate_image_ref(from_ref, field="base image")
        if stage_as is not None:
            validated_as = validate_name(stage_as, field="stage name")
            lines.append(f"FROM {validated_from} AS {validated_as}")
        else:
            lines.append(f"FROM {validated_from}")

        ctx = build_render_context(self, up_to=0, buildkit=buildkit)
        for i, layer in enumerate(self.layers):
            lines.append("")
            lines.extend(
                render_layer(
                    self,
                    layer,
                    i,
                    ctx,
                    resolved_digests=resolved_digests,
                    canonical_copy_sources=canonical_copy_sources,
                )
            )
            ctx.update(layer)
        return lines

    def _render_dockerfile(
        self,
        *,
        from_ref: str,
        buildkit: bool = True,
        resolved_digests: dict[str, str] | None = None,
    ) -> str:
        digests = resolved_digests or {}
        collected_stages = self._collect_stages()
        if self.stage_name is not None:
            validated_as = validate_name(self.stage_name, field="stage name")
            if any(s.name == validated_as for s in collected_stages):
                raise ValueError(
                    f"Final stage name {validated_as!r} conflicts with an earlier stage of the same name"
                )

        if not collected_stages:
            lines = self._render_stage_body(
                from_ref=from_ref,
                buildkit=buildkit,
                include_header=True,
                stage_as=self.stage_name,
                resolved_digests=digests,
            )
            return "\n".join(lines) + "\n"

        lines: list[str] = []
        if buildkit:
            lines.append("# syntax=docker/dockerfile:1.7")

        for stage in collected_stages:
            stage_from = stage.spec.base
            if stage.spec.pin_digest and stage_from in digests:
                stage_from = f"{stage_from}@{digests[stage_from]}"
            lines.extend(
                stage.spec._render_stage_body(
                    from_ref=stage_from,
                    buildkit=buildkit,
                    include_header=False,
                    stage_as=stage.name,
                    resolved_digests=digests,
                )
            )
            lines.append("")

        lines.extend(
            self._render_stage_body(
                from_ref=from_ref,
                buildkit=buildkit,
                include_header=False,
                stage_as=self.stage_name,
                resolved_digests=digests,
            )
        )
        return "\n".join(lines) + "\n"

    def _collect_output_redactions(self) -> dict[str, str]:
        """Collect build-scoped output redaction rules from ``ENV`` and ``ARG`` directives."""
        replacements: dict[str, str] = {}

        def _should_redact_bare(key: str, raw: str) -> bool:
            if len(raw) >= _BARE_REDACTION_MIN_LENGTH:
                return True
            return len(raw) >= 4 and _SENSITIVE_KEY_MATCHER.is_sensitive(key)

        def _add_value(directive: str, key: str, raw: str, *, formatted: str) -> None:
            replacements[f"{directive} {key}={formatted}"] = f"{directive} {key}=<redacted>"
            if _should_redact_bare(key, raw):
                replacements[raw] = "<redacted>"
                if len(formatted) >= 2 and formatted.startswith('"') and formatted.endswith('"'):
                    unquoted_escaped = formatted[1:-1]
                    if unquoted_escaped != raw:
                        replacements[unquoted_escaped] = "<redacted>"

        for spec in (*(s.spec for s in self._collect_stages()), self):
            for layer in spec.layers:
                if isinstance(layer, Env):
                    for k, v in layer.vars.items():
                        if v:
                            formatted = format_directive_value(v, expand=layer.expand)
                            _add_value("ENV", k, v, formatted=formatted)
                elif isinstance(layer, Arg) and layer.default:
                    formatted = format_directive_value(
                        layer.default, expand=layer.expand, quote_empty=True
                    )
                    _add_value("ARG", layer.name, layer.default, formatted=formatted)
        return replacements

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

        started = time.monotonic()
        logger.debug(
            "containerspec.staging.start",
            extra={
                "layer_count": len(copy_layers_in_order),
                "source_count": sum(len(layer.src_paths) for layer in copy_layers_in_order),
            },
        )

        context_dir = tempfile.mkdtemp(prefix="containerspec-context-")
        staged: set[str] = set()
        layer_maps: list[dict[str, str]] = []
        staged_hashes: dict[_StagedHashKey, str] = {}

        try:
            for layer in copy_layers_in_order:
                src_stats: list[tuple[str, Path, os.stat_result]] = []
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
                        raise symlinked_source_error(src)
                    src_stats.append((src, src_path, st))

                if layer.ignore:
                    require_ignore_directory([st for _, _, st in src_stats])

                layer_map: dict[str, str] = {}
                for src, src_path, st in src_stats:
                    dest_name = staged_name(src, basename=src_path.name, ignore=layer.ignore)
                    layer_map[src] = dest_name
                    # The same (source, ignore) pair may be copied to several destinations;
                    # stage it once.
                    if dest_name not in staged:
                        staged.add(dest_name)
                        ctx_dest = Path(context_dir) / dest_name
                        ctx_dest.parent.mkdir(parents=True, exist_ok=True)
                        if stat.S_ISDIR(st.st_mode):
                            ignore_fn = (
                                make_copytree_ignore(src_path, layer.ignore)
                                if layer.ignore
                                else None
                            )
                            # Validate every copied tree before staging so a rejected link
                            # is reported by the path the caller wrote. ``copytree(symlinks=True)``
                            # preserves link targets verbatim; for auto-hashed copies, the
                            # staged re-hash below additionally re-checks containment.
                            validate_tree_symlinks(src_path, layer.ignore)
                            shutil.copytree(src_path, ctx_dest, symlinks=True, ignore=ignore_fn)
                        else:
                            shutil.copy2(src_path, ctx_dest)

                if layer.auto_hashed:
                    hash_key = (
                        tuple((src, layer_map[src]) for src in layer.src_paths),
                        layer.ignore,
                    )
                    staged_hash = staged_hashes.get(hash_key)
                    if staged_hash is None:
                        staged_pairs = [
                            (src, Path(context_dir) / layer_map[src]) for src in layer.src_paths
                        ]
                        staged_hash = hash_staged_copy_sources(staged_pairs, ignore=layer.ignore)
                        staged_hashes[hash_key] = staged_hash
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
                            expected_sources = copy_src_tokens(expected)
                            if tuple(sources) == expected_sources and dest == expected.dest:
                                layer_map = layer_maps[copy_idx]
                                copy_idx += 1
                                # Staged names are real files, so any glob character in
                                # them is literal and must be escaped for Docker.
                                new_sources = [
                                    escape_copy_literal(layer_map[src])
                                    for src in expected.src_paths
                                ]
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
            df_path.write_text(rewritten_dockerfile, encoding="utf-8")
        except BaseException:
            remove_tree(context_dir)
            raise

        logger.debug(
            "containerspec.staging.complete",
            extra={
                "layer_count": len(copy_layers_in_order),
                "staged_count": len(staged),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            },
        )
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

    def resolve_chown_uid_gid(
        self,
        chown: Chown,
        *,
        index: int,
        ctx: RenderContext | None = None,
    ) -> tuple[int, int]:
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
        active_ctx = ctx if ctx is not None else build_render_context(self, up_to=index)
        if not active_ctx.has_selected_user:
            raise ValueError(
                f'chown("{chown.path}"): no preceding .user() or .switch_user() layer. '
                f"Add .user() or .switch_user() before .chown(), or pass uid= and gid= "
                f"explicitly."
            )
        if active_ctx.uid is None or active_ctx.gid is None:
            if active_ctx.uid is None and active_ctx.gid is None:
                unknown = "uid and gid"
            elif active_ctx.uid is None:
                unknown = "uid"
            else:
                unknown = "gid"
            raise ValueError(
                f'chown("{chown.path}"): the active user {active_ctx.user_directive!r} has no '
                f"statically known numeric {unknown}. Pass uid= and gid= to .chown(), "
                f"or switch with a numeric uid:gid."
            )
        return (
            validate_int(active_ctx.uid, field="chown uid (from active user)"),
            validate_int(active_ctx.gid, field="chown gid (from active user)"),
        )

    async def build(
        self,
        target: str | BuildTarget,
        *,
        client: Any = None,
        backend: Any = None,
    ) -> Any:
        """Build an artifact for the given target.

        The build's content hash and tag depend on two runtime inputs:

        1. ``client`` and base digest pinning: when ``pin_digest=True``, targets
           with ``needs_client=True`` (such as ``DockerTarget``) resolve base and
           ``copy_from_image()`` registry digests via ``client`` and fold them
           into the hash, whereas daemonless targets (with ``client=None``) hash
           the raw image tag strings.
        2. ``buildkit`` mode: derived from ``backend.supports_buildkit`` (``True``
           for BuildKit and Buildah, ``False`` for ``DockerBackend``), whereas
           ``tag()`` and ``content_hash()`` default to ``buildkit=True``.

        A spec with an explicit ``add_python(uv_version=...)`` requires a
        BuildKit-capable backend and raises ``ValueError`` before staging or
        backend execution otherwise.

        Callers that need the exact built tag should consume ``BuiltImage.tag``
        (or pass the same ``client`` and ``buildkit`` mode to ``tag()`` /
        ``content_hash()``).

        Blocking Docker client, digest lookup, cache check, and build-context
        staging operations are offloaded to worker threads via
        ``asyncio.to_thread`` so concurrent builds do not block the event loop.
        Cancelling mid-build still removes a staged context: whichever of the caller
        and the staging worker finishes second owns that removal.
        """
        from containerspec.backends import auto_detect_backend
        from containerspec.targets import AtomicCacheTarget, DockerTarget, PreflightTarget

        if isinstance(target, str):
            target = DockerTarget(name=target)
        if client is None and target.needs_client:
            import docker

            client = await asyncio.to_thread(docker.from_env)
        if backend is None:
            backend = await asyncio.to_thread(auto_detect_backend, target=target, client=client)

        use_buildkit = bool(getattr(backend, "supports_buildkit", True))
        resolved_digests = await asyncio.to_thread(
            self._resolve_all_digests, client=client, buildkit=use_buildkit
        )
        canonical = self._canonical_json(
            client=client, resolved_digests=resolved_digests, buildkit=use_buildkit
        )
        hash_str = _hash_canonical_json(canonical)
        hash_16 = hash_str[:16]
        tag = f"{target.name}:sha-{hash_16}"
        target_name = type(target).__name__

        logger.info(
            "containerspec.build.start",
            extra={
                "target": target_name,
                "hash": hash_16,
                "base": self.base,
                "backend": type(backend).__name__,
                "buildkit": use_buildkit,
            },
        )

        failed_logged = False

        def _summarize_error(exc: Exception) -> str:
            """Return the one-line cause summary used in logs and the outer error."""
            raw_summary = (
                exc.reason
                if isinstance(exc, BuildError)
                else (f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__)
            )
            # Idempotent: an already-redacted summary is returned unchanged, while a
            # summary from a ``BuildError`` built outside the redaction context is
            # redacted exactly once here.
            return redact_text(raw_summary)

        def _emit_build_failed(
            exc: Exception,
            *,
            cause_summary: str | None = None,
            dockerfile_debug_path: str | None = None,
            stderr: str | None = None,
        ) -> None:
            """Emit ``containerspec.build.failed`` once per build."""
            nonlocal failed_logged
            if failed_logged:
                return
            summary = cause_summary if cause_summary is not None else _summarize_error(exc)
            cmd = exc.cmd if isinstance(exc, BuildError) else None
            returncode = exc.returncode if isinstance(exc, BuildError) else None
            if stderr is None and isinstance(exc, BuildError):
                stderr = exc.stderr
            error_extra: dict[str, Any] = {
                "hash": hash_16,
                "tag": tag,
                "target": target_name,
                "error": summary,
            }
            if dockerfile_debug_path is not None:
                error_extra["dockerfile"] = redact_text(dockerfile_debug_path)
            if cmd is not None:
                error_extra["cmd"] = cmd
            if returncode is not None:
                error_extra["rc"] = returncode
            if stderr is not None:
                error_extra["stderr"] = redact_text(stderr)
            logger.error("containerspec.build.failed", extra=error_extra)
            failed_logged = True

        def _build_error(
            exc: Exception,
            *,
            dockerfile_debug_path: str | None = None,
            dockerfile_write_error: OSError | None = None,
        ) -> BuildError:
            """Log a failed preflight or export and wrap its cause for the caller."""
            cause_summary = _summarize_error(exc)
            cmd = exc.cmd if isinstance(exc, BuildError) else None
            stderr = exc.stderr if isinstance(exc, BuildError) else None
            returncode = exc.returncode if isinstance(exc, BuildError) else None
            _emit_build_failed(
                exc,
                cause_summary=cause_summary,
                dockerfile_debug_path=dockerfile_debug_path,
                stderr=stderr,
            )
            # Redact each not-yet-safe dynamic part before marking the composition.
            # The summary is already marked, so redacting the whole message would
            # transform it twice; leaving these parts unprocessed could leak paths.
            safe_target_name = redact_text(target.name)
            message = f"Build failed for {safe_target_name}:sha-{hash_16}: {cause_summary}"
            if dockerfile_write_error is not None:
                safe_write_error = redact_text(str(dockerfile_write_error))
                message += f". Failed to save debug Dockerfile ({safe_write_error})"
            elif dockerfile_debug_path is not None:
                safe_debug_path = redact_text(dockerfile_debug_path)
                message += f". Failed Dockerfile saved to {safe_debug_path}"
            # Every dynamic part was sanitized above; mark the composed message to
            # keep BuildError from running a second pass over the cause summary.
            return BuildError(
                RedactedText(message),
                cmd=cmd,
                stderr=stderr,
                returncode=returncode,
                dockerfile_path=dockerfile_debug_path,
            )

        with bind_output_redaction(self._collect_output_redactions()):
            try:
                if isinstance(target, AtomicCacheTarget):
                    cached = await asyncio.to_thread(
                        target.lookup_cache, hash=hash_16, client=client
                    )
                    if cached is not None:
                        logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
                        return self._enrich_result(cached)
                elif await asyncio.to_thread(target.exists, hash=hash_16, client=client):
                    logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
                    cached = await asyncio.to_thread(
                        target.result_from_cache, hash=hash_16, client=client
                    )
                    return self._enrich_result(cached)

                logger.info("containerspec.build.cache_miss", extra={"hash": hash_16})

                if isinstance(target, PreflightTarget):
                    try:
                        target.preflight_export()
                    except MissingToolError as e:
                        _emit_build_failed(e)
                        raise
                    except Exception as e:
                        raise _build_error(e) from e

                dockerfile = self._to_build_dockerfile(
                    client=client,
                    buildkit=use_buildkit,
                    resolved_digests=resolved_digests,
                )
                pull = not self.pin_digest

                staging = StagingHandoff()
                try:
                    context_path, dockerfile = await asyncio.to_thread(
                        staging.stage, functools.partial(self._prepare_build_context, dockerfile)
                    )
                    try:
                        with bind_staging_handoff(staging):
                            result = await target.export(
                                dockerfile=dockerfile,
                                tag=tag,
                                canonical_json=canonical,
                                client=client,
                                backend=backend,
                                pull=pull,
                                context_path=context_path,
                            )
                    except MissingToolError as e:
                        _emit_build_failed(e)
                        raise
                    except Exception as e:
                        debug_path, write_err = _save_failed_dockerfile(dockerfile, hash_16=hash_16)
                        raise _build_error(
                            e,
                            dockerfile_debug_path=debug_path,
                            dockerfile_write_error=write_err,
                        ) from e
                finally:
                    # The staged context holds a full copy of the user's sources; it must
                    # not survive the build, success or failure. When a staging or export
                    # worker still holds a lease, that worker owns removal instead (see
                    # StagingHandoff). Removal runs off the event loop shielded against
                    # repeat cancellation so large trees neither stall nor leak.
                    staged_dir = staging.release()
                    if staged_dir is not None:
                        await remove_tree_async(staged_dir)
            except asyncio.CancelledError:
                if not failed_logged:
                    logger.info(
                        "containerspec.build.cancelled",
                        extra={"hash": hash_16, "tag": tag, "target": target_name},
                    )
                raise
            except Exception as e:
                _emit_build_failed(e)
                raise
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
