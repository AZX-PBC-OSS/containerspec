"""ImageSpec — fluent, immutable image specification."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import inspect
import json
import logging
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast, overload

import tors

from containerspec._process import RedactedText, bind_output_redaction, redact_cmd, redact_text
from containerspec._staging import (
    StagingHandoff,
    bind_staging_handoff,
    compile_glob_pattern,
    ensure_ignore_has_directory,
    hash_copy_sources,
    hash_staged_copy_sources,
    remove_tree,
    remove_tree_async,
    require_ignore_directory,
    run_with_lease,
    stage_directory_tree,
    staged_name,
    symlinked_source_error,
)
from containerspec.backends import BuildError
from containerspec.distros import DistroName, validate_distro
from containerspec.layers import (
    AddPython,
    AnyLayer,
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
    Label,
    NpmInstall,
    NvmInstall,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    RunCommands,
    RustInstall,
    SwitchUser,
    SystemUpdate,
    User,
    UvPipInstall,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    layer_payload,
    uv_image_ref,
)
from containerspec.renderers import (
    build_render_context,
    format_directive_value,
    render_layer,
    resolve_chown_uid_gid,
)
from containerspec.rootfs import MissingToolError
from containerspec.validation import (
    require_buildkit_for_uv_version,
    validate_bool,
    validate_env_mapping,
    validate_image_ref,
    validate_int,
    validate_oci_digest,
    validate_package,
    validate_repo_name,
    validate_stage_name,
    validate_str,
    validate_tuple,
    validate_volume_path,
)

if TYPE_CHECKING:
    from containerspec.backends import BuildBackend
    from containerspec.targets import (
        BuildTarget,
        BuiltImage,
        DockerTarget,
        FirecrackerRootfs,
        FirecrackerRootfsTarget,
        OciArtifact,
        OciTarget,
    )

logger = logging.getLogger("containerspec")

# Credential markers matched as ASCII case-insensitive substrings of an
# ``ENV``, ``ARG``, or ``LABEL`` name, so compound spellings such as
# ``PGPASSWORD``, ``SSL_CERTIFICATE``, and ``CREDS`` keep their short bare
# values redacted.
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
# Standard OCI metadata keys whose names happen to contain a credential marker
# (``org.opencontainers.image.authors`` contains ``auth``) and must never be
# scrubbed from build diagnostics.
_NON_SENSITIVE_LABEL_KEYS: Final[frozenset[str]] = frozenset({"org.opencontainers.image.authors"})

# BuildKit Dockerfile frontend directive emitted by ``to_dockerfile()`` unless
# the caller overrides it (or omits the directive entirely) via ``syntax=``.
# ``content_hash()``, ``tag()``, and ``build()`` always hash and build against
# this default so rendered-output hashes stay stable across ``syntax=`` overrides.
_DEFAULT_DOCKERFILE_SYNTAX: Final[str] = "docker/dockerfile:1.7"

# Memoization key for staged content hashes: the (source, staged name) pairs plus
# the layer's ignore patterns. The same sources staged to several destinations
# hash once.
type _StagedHashKey = tuple[tuple[tuple[str, str], ...], tuple[str, ...]]


def _require_image_spec(spec: object) -> None:
    """Reject a non-``ImageSpec`` stage body at the construction boundary."""
    if not isinstance(spec, ImageSpec):
        raise TypeError(f"stage spec must be an ImageSpec, got {type(spec).__name__}")


def _require_stage_spec(stage: object) -> StageSpec:
    """Reject a non-``StageSpec`` argument at the construction boundary."""
    if not isinstance(stage, StageSpec):
        raise TypeError(f"stage must be a StageSpec, got {type(stage).__name__}")
    return stage


def _reject_stage_shadowing_copy_from_images(spec: ImageSpec, stage_names: set[str]) -> None:
    """Reject ``copy_from_image()`` refs that are ambiguous with a defined build stage."""
    for layer in spec.layers:
        if isinstance(layer, CopyFromImage) and layer.image.lower() in stage_names:
            raise ValueError(
                f"copy_from_image({layer.image!r}) shadows a build stage of the same name; "
                "use copy_from_stage() to copy from a stage"
            )


@dataclass(frozen=True)
class StageSpec:
    """A named build stage for multi-stage Dockerfiles.

    ``name`` must be a valid stage name and ``spec`` an :class:`ImageSpec`; both
    are validated when the stage is constructed.
    """

    name: str
    spec: ImageSpec

    def __post_init__(self) -> None:
        validate_stage_name(self.name, field="stage name")
        _require_image_spec(self.spec)


def _serialize_canonical_payload(payload: dict[str, Any]) -> str:
    """Serialize a canonical payload dict deterministically for hashing and metadata."""
    return json.dumps(payload, sort_keys=True)


def _hash_canonical_json(canonical_json: str) -> str:
    """Return the SHA-256 hex digest of a canonical JSON payload string."""
    return hashlib.sha256(canonical_json.encode()).hexdigest()


def _normalize_copy_src(src: object) -> str | tuple[str, ...]:
    """Normalize a COPY source argument to a single str or multi-element tuple."""
    if isinstance(src, str):
        return src
    if not isinstance(src, Sequence):
        raise TypeError(f"copy() src must be a str or sequence of str, got {type(src).__name__}")
    # Elements are validated by the copy layer the caller constructs; this only
    # narrows the container shape so the collapse below is well typed.
    paths = tuple(cast(Sequence[object], src))
    if not paths:
        raise ValueError("copy source sequence cannot be empty")
    if len(paths) == 1 and isinstance(paths[0], str):
        return paths[0]
    # Keep an invalid sole element in its tuple so the layer reports a scalar
    # ValueError rather than misclassifying it as a wrong top-level container.
    return cast(tuple[str, ...], paths)


def _normalize_commands(commands: Sequence[str] | None, *, method: str) -> tuple[str, ...] | None:
    """Normalize a fluent command sequence, rejecting a bare ``str``/``bytes``."""
    if commands is None:
        return None
    if isinstance(commands, str | bytes):
        raise TypeError(
            f"{method}() expects a sequence of command arguments, not a bare "
            f"{type(commands).__name__}"
        )
    return tuple(commands)


def _unpinned_image_ref(layer: AnyLayer, *, buildkit: bool) -> str | None:
    """Return the tag-only image reference this layer wants pinned, if any.

    Drives both digest resolution and the ``pin_digest_skipped`` warning so the
    two never disagree about which layers need a registry lookup. uv images only
    exist when BuildKit rendering copies them from the registry.
    """
    if isinstance(layer, CopyFromImage):
        return None if "@" in layer.image else layer.image
    if (
        isinstance(layer, AddPython)
        and buildkit
        and layer.uv_version is not None
        and layer.uv_digest is None
    ):
        return uv_image_ref(layer.uv_version)
    return None


def _validate_resolved_provider_digest(ref: str, digest: object) -> str:
    """Validate a digest returned by a registry client or resolver, failing closed."""
    try:
        return validate_oci_digest(digest, field=f"resolved digest for {ref!r}")
    except ValueError as err:
        raise RuntimeError(f"Digest resolution failed for {ref!r}: {err}") from err


def _save_failed_dockerfile(dockerfile: str, *, hash_16: str) -> tuple[str | None, OSError | None]:
    """Save the Dockerfile of a failed build so an operator can reproduce it.

    Returns ``(path, write_error)``. A partially written file is removed on a
    best-effort basis.
    """
    candidate_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".Dockerfile",
            prefix=f"containerspec-failed-{hash_16}-",
            delete=False,
        ) as f:
            candidate_path = f.name
            f.write(dockerfile)
        return candidate_path, None
    except OSError as err:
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

    Every field is validated when the spec is constructed: an invalid base image
    reference, distro, stage name, or non-tuple layer/stage container fails
    eagerly with ``ValueError``/``TypeError`` instead of at render time.
    """

    base: str
    pin_digest: bool = True
    layers: tuple[AnyLayer, ...] = ()
    stages: tuple[StageSpec, ...] = ()
    distro: DistroName | None = None
    stage_name: str | None = None
    # Explicit provenance for a stage-derived ``FROM``: only ``from_stage()``
    # sets it, so a registry base can never be mistaken for a stage by name.
    _base_is_stage: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        validate_image_ref(self.base, field="base image")
        validate_bool(self.pin_digest, field="pin_digest")
        validate_bool(self._base_is_stage, field="base stage flag")
        validate_distro(self.distro)
        if self.stage_name is not None:
            validate_stage_name(self.stage_name, field="stage name")
        validate_tuple(self.layers, field="layers")
        validate_tuple(self.stages, field="stages")

    @classmethod
    def from_registry(
        cls,
        base: str,
        *,
        pin_digest: bool = True,
        distro: DistroName | None = None,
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

        Raises:
            ValueError: If ``base`` is not a ``str``, is empty/whitespace, or is not a
                valid image reference (including a malformed ``@<digest>`` payload);
                or if ``distro`` is not a known distro family name.
        """
        validated_base = validate_str(base, field="base image")
        if not validated_base.strip():
            raise ValueError("from_registry requires a non-empty base image reference")
        return cls(
            base=validated_base,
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
        distro: DistroName | None = None,
        pin_digest: bool | None = None,
    ) -> ImageSpec:
        """Create an ImageSpec whose base is an earlier named build stage.

        ``pin_digest`` inherits ``stage.spec.pin_digest`` when omitted, so a child
        of a digest-pinned stage stays pinned and a child of an unpinned stage
        still pulls. Pass an explicit boolean to override either way.
        """
        stage = _require_stage_spec(stage)
        if pin_digest is not None:
            validate_bool(pin_digest, field="pin_digest")
        effective_distro = distro if distro is not None else stage.spec.distro
        spec = cls(
            base=stage.name,
            pin_digest=stage.spec.pin_digest if pin_digest is None else pin_digest,
            layers=(),
            stages=(stage,),
            distro=effective_distro,
            stage_name=stage_name,
            _base_is_stage=True,
        )
        spec._collect_stages()
        return spec

    def _with(self, layer: AnyLayer) -> ImageSpec:
        return replace(self, layers=(*self.layers, layer))

    def _with_stage(self, stage: StageSpec) -> ImageSpec:
        return replace(self, stages=(*self.stages, stage))

    def _with_packages(
        self,
        layer_cls: Callable[[tuple[str, ...]], AnyLayer],
        packages: tuple[str, ...],
    ) -> ImageSpec:
        # Validate before sorting so a non-str package raises ValueError
        # instead of a sort TypeError; the layer then revalidates the frozen tuple.
        return self._with(layer_cls(tuple(sorted(packages, key=validate_package))))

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
        digest resolution (or :meth:`resolve_digests` passed into
        :meth:`to_dockerfile`, :meth:`content_hash`, or :meth:`tag`) pins its image
        manifest; without ``resolved_digests=``, :meth:`to_dockerfile` stays tag-only
        and network-free. ``uv_digest`` additionally pins that image's manifest digest,
        requires an explicit ``uv_version``, and always stays pinned even with
        ``pin_digest=False``. Both are validated here and rejected for portable
        rendering (``buildkit=False``), which can only verify the built-in tarball.
        """
        return self._with(
            AddPython(
                version=version,
                uv_version=uv_version,
                uv_digest=uv_digest,
            )
        )

    def apt_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(AptInstall, packages)

    def apt_update(self) -> ImageSpec:
        """Bring the base image's packages up to date with apt-get dist-upgrade."""
        return self._with(SystemUpdate(manager="apt"))

    def apk_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(ApkInstall, packages)

    def dnf_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(DnfInstall, packages)

    def dnf_update(self) -> ImageSpec:
        """Bring the base image's packages up to date with dnf upgrade."""
        return self._with(SystemUpdate(manager="dnf"))

    def pacman_install(self, *packages: str) -> ImageSpec:
        """Install packages from Arch Linux repositories via pacman. Sorted within layer."""
        return self._with_packages(PacmanInstall, packages)

    def pacman_update(self) -> ImageSpec:
        """Bring the Arch base's packages up to date with pacman -Syu."""
        return self._with(SystemUpdate(manager="pacman"))

    def aur_install(self, *packages: str) -> ImageSpec:
        """Install packages from the AUR (Arch User Repository).

        Uses yay as the AUR helper. Requires yay installed (via run_commands or base image).
        Sorted within layer for hash stability.
        """
        return self._with_packages(AurInstall, packages)

    def zypper_install(self, *packages: str) -> ImageSpec:
        """Install packages via zypper (openSUSE). Sorted within layer."""
        return self._with_packages(ZypperInstall, packages)

    def zypper_update(self) -> ImageSpec:
        """Bring the openSUSE base's packages up to date with zypper update."""
        return self._with(SystemUpdate(manager="zypper"))

    def yarn_install(self, *packages: str) -> ImageSpec:
        """Install npm packages globally via yarn. Requires nvm_install or base with node."""
        return self._with_packages(YarnInstall, packages)

    def gem_install(self, *packages: str) -> ImageSpec:
        """Install Ruby gems. Requires Ruby in base image or installed via run_commands."""
        return self._with_packages(GemInstall, packages)

    def go_install(self, *packages: str) -> ImageSpec:
        """Install Go packages. Requires Go in base image or installed via run_commands.

        Supports version pins (``pkg@v1.2.3``) and git URLs.
        """
        return self._with_packages(GoInstall, packages)

    def uv_pip_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(UvPipInstall, packages)

    def pip_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(PipInstall, packages)

    def env(self, vars: Mapping[str, str], *, expand: bool = False) -> ImageSpec:
        """Set environment variables (ENV).

        By default (``expand=False``), ``$`` characters are escaped so literal
        values survive Docker build-time substitution intact. Pass
        ``expand=True`` to allow intentional build-time variable expansion such
        as ``{"PATH": "/app/.venv/bin:$PATH"}``.
        """
        # Validate before sorting so a non-str key raises ValueError instead
        # of a sort TypeError; Env then freezes the validated, ordered mapping.
        validated = validate_env_mapping(vars)
        return self._with(
            Env(vars={key: validated[key] for key in sorted(validated)}, expand=expand)
        )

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

    def label(self, labels: Mapping[str, str]) -> ImageSpec:
        """Attach OCI image metadata labels (``LABEL``).

        Keys are validated against an OCI-compatible allowlist (alphanumeric
        segments separated by ``.``, ``_``, ``-``, or ``/``), rejected when in
        the reserved ``containerspec`` / ``containerspec.*`` namespace, and
        sorted deterministically for hash stability. Values are validated like
        other Dockerfile directives and rendered double-quoted with ``\\``,
        ``"``, and ``$`` escaped.

        Labels participate in ``content_hash()``. To embed a spec's hash as a
        version label without recursion, compute the hash on the unlabeled spec
        first::

            base = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("httpx")
            df = base.label({"org.opencontainers.image.version": f"sha-{base.content_hash()[:16]}"}).to_dockerfile()

        Do not use ``.label()`` as secret storage: label values are stored in
        plain text in image metadata and saved debug Dockerfiles.
        """
        return self._with(Label(labels=labels))

    def run_commands(self, *commands: str) -> ImageSpec:
        return self._with(RunCommands(commands=commands))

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
        layer = Chown(path=path, uid=uid, gid=gid)
        if uid is None and gid is None:
            # Fail at construction when no preceding user can own the path;
            # ``_render_chown`` keeps the same check for directly built layers.
            resolve_chown_uid_gid(layer, build_render_context(self))
        return self._with(layer)

    def user(
        self,
        *,
        uid: int,
        gid: int,
        name: str,
        alpine: bool = False,
        create_home: bool = True,
        home: str | None = None,
        shell: str | None = None,
    ) -> ImageSpec:
        """Create a non-root user.

        Args:
            uid: User ID.
            gid: Group ID.
            name: Username (also used for group name and default home directory).
            alpine: Set True for Alpine/BusyBox-based images (uses addgroup/adduser -D
                instead of groupadd/useradd). Inferred automatically if .apk_install()
                precedes this layer, but set explicitly if .user() comes before any
                package install on an Alpine base.
            create_home: Create the home directory (default True). Pass False for
                hardened accounts that must not own a home directory: ``home`` is
                still recorded in ``/etc/passwd`` (driving runtime ``$HOME``),
                while render-time optional cache mounts are omitted,
                ``uv_pip_install()`` renders ``--no-cache``, ``BuiltImage.hf_home``
                stays ``None`` (unless ``ENV HF_HOME`` has a statically known literal
                value), and installers that
                render the home path (``add_python()``, ``nvm_install()``,
                ``pnpm_install()``, ``uvx_install()``, ``rust_install()``,
                ``brew_install()``) fail fast. To opt back in after provisioning a
                writable directory outside ``.user()``, either record the matching
                ``home=`` on ``.user(..., create_home=False, home="/var/lib/app")``
                and call ``.chown("/var/lib/app").switch_user("app", home="/var/lib/app")``,
                or set ``.env({"HOME": "/var/lib/app"})`` before
                ``.switch_user("app", home="/var/lib/app")``.
            home: Absolute container path recorded as the account's home directory
                in ``/etc/passwd`` (driving runtime ``$HOME``). Defaults to
                ``/home/<name>``. When ``create_home=False``, render-time caches
                and home-dependent installers ignore this path until it is
                provisioned and opted into via ``switch_user(..., home=...)``.
            shell: Absolute container path to the account's login shell, for example
                ``/usr/sbin/nologin``. Defaults to the distro's choice.

        ``home`` and ``shell`` are validated as absolute container paths; they are
        never required to exist on the build host.
        """
        return self._with(
            User(
                uid=uid,
                gid=gid,
                name=name,
                alpine=alpine,
                create_home=create_home,
                home=home,
                shell=shell,
            )
        )

    def switch_user(self, user: str, *, home: str | None = None) -> ImageSpec:
        """Emit a bare ``USER <user>`` directive without creating an account.

        Pass an absolute ``home`` when switching to a numeric UID, an existing
        base-image account whose home directory differs from ``/home/<user>``, or
        a ``create_home=False`` account whose directory was provisioned outside
        ``.user()`` and subsequent layers need the home path for caches or tool
        installs. Because bare ``USER`` does not emit ``ENV HOME`` or alter
        ``/etc/passwd``, rendering raises ``ValueError`` if ``home`` conflicts
        with an active ``ENV HOME`` (including ``expand=True``) or with the
        ``/etc/passwd`` home recorded by an earlier ``.user()`` layer.

        Raises:
            ValueError: If ``user`` is not a valid ``USER`` value or ``home`` is not
                an absolute container path.
        """
        return self._with(SwitchUser(user=user, home=home))

    def entrypoint(self, commands: Sequence[str] | None) -> ImageSpec:
        return self._with(Entrypoint(commands=_normalize_commands(commands, method="entrypoint")))

    def expose(self, *ports: int) -> ImageSpec:
        validated = tuple(
            sorted(
                validate_int(p, field="expose port", min_value=1, max_value=65535) for p in ports
            )
        )
        return self._with(Expose(ports=validated))

    def cmd(self, commands: Sequence[str] | None) -> ImageSpec:
        return self._with(Cmd(commands=_normalize_commands(commands, method="cmd")))

    def volume(self, *paths: str) -> ImageSpec:
        validated = tuple(sorted(validate_volume_path(path, field="volume path") for path in paths))
        return self._with(Volume(paths=validated))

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
        normalized_cmd: str | tuple[str, ...] | None = (
            cmd if cmd is None or isinstance(cmd, str) else tuple(cmd)
        )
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
        same-named regular files and symlinks untouched. A leading ``!`` negates a
        pattern, and rules apply in the order given with the last match winning,
        so ``("*", "!app/")`` excludes everything except the ``app`` tree. An
        ignore list containing any ``!`` rule keeps the caller's exact order and
        duplicates; a purely positive list stays order-independent. Malformed
        patterns (for example an invalid character range like ``[z-a]`` or an
        empty negation ``"!"``) raise ``ValueError`` at construction time.
        Ignored files and directories are excluded from both content hashing and
        the staged build context. A directory excluded by an earlier rule but
        containing a re-included descendant is staged together with only those
        descendants, keeping its original mode bits; an excluded directory with
        no included descendant is never staged. When no later negation can match
        below an excluded directory, it is not entered to be hashed or
        symlink-validated.

        Symlinks inside a copied directory must use a relative target that stays
        inside that directory tree (``link -> target.txt``,
        ``sub/link -> ../shared.txt``) and are staged verbatim. Absolute targets,
        targets that escape the tree, and symlinked copy sources raise
        ``ValueError``, because the build context would otherwise link outside
        itself. Pass the resolved target path (or its parent directory) instead of
        a symlink source.

        Invalid arguments fail before any disk access: a non-``str``
        ``content_hash``, an invalid ``src``/``dest``/``chown``, or a malformed
        ``ignore`` pattern raises ``ValueError`` (a wrong container shape raises
        ``TypeError``) even for sources that do not exist yet. ``content_hash``
        itself stays opaque — it is never parsed as an OCI digest.

        If a file doesn't exist AND no ``content_hash`` is provided, raises
        ``FileNotFoundError`` with a clear message.
        """
        ignore_patterns: tuple[str, ...] = ()
        if ignore is not None:
            if isinstance(ignore, str):
                raise ValueError("copy() ignore must be a sequence of patterns, not a bare str")
            cleaned: list[str] = []
            for pattern in ignore:
                compile_glob_pattern(validate_str(pattern, field="copy ignore pattern"))
                cleaned.append(pattern)
            # A positive list is a commutative set, so canonicalising it keeps
            # existing hashes and staged names stable. ``!`` makes last-match-wins
            # order semantic, so those lists stay exactly as the caller wrote them.
            if any(pattern.startswith("!") for pattern in cleaned):
                ignore_patterns = tuple(cleaned)
            else:
                ignore_patterns = tuple(sorted(set(cleaned)))

        normalized_src = _normalize_copy_src(src)
        auto_hashed = content_hash is None
        # Construct and validate the layer before any stat/hash so an invalid
        # source, destination, chown, ignore pattern, or content_hash fails fast
        # without touching the filesystem.
        layer = Copy(
            src=normalized_src,
            dest=dest,
            content_hash="" if content_hash is None else content_hash,
            chown=chown,
            ignore=ignore_patterns,
            auto_hashed=auto_hashed,
        )
        if not auto_hashed:
            return self._with(layer)
        if ignore_patterns:
            ensure_ignore_has_directory(layer.src_paths)
        try:
            source_hash = hash_copy_sources(layer.src_paths, ignore=ignore_patterns)
        except FileNotFoundError as exc:
            missing = exc.args[0] if exc.args else f"copy() source '{src}' does not exist."
            raise FileNotFoundError(
                f"{missing} "
                f"Either provide a local path that exists, or pass content_hash= "
                f"explicitly: copy({src!r}, {dest!r}, content_hash='sha256:...')"
            ) from None
        return self._with(
            replace(
                layer,
                content_hash=source_hash.digest,
                src_is_dir=source_hash.src_is_dir,
                src_hashes=source_hash.src_hashes,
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
        The stage name and copy fields are validated when the layer is
        constructed, before the stage graph is collected.

        The stage's content hash is included in the canonical payload, so changes
        to the stage's spec bust the cache. Identical duplicate stages are
        deduplicated; reusing a stage name with a different spec raises
        ``ValueError``.
        """
        normalized_src = _normalize_copy_src(src)
        layer = CopyFromStage(
            stage_name=stage.name,
            src=normalized_src,
            dest=dest,
            chown=chown,
        )
        with_layer = self._with(layer)
        updated = with_layer._with_stage(stage)
        # Validate the full candidate graph including the new layer and stage before
        # deciding whether the stage is already registered, so duplicate-name conflicts
        # and layer-level shadowing still fail eagerly.
        updated._collect_stages()
        if any(s.name.lower() == stage.name.lower() for s in with_layer.stages):
            return with_layer
        return updated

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
        ``buildkit=False`` modes (or ``COPY --from=<image>@<digest>`` when
        ``pin_digest=True`` and digests are resolved via ``build()`` or passed to
        ``to_dockerfile(resolved_digests=...)``).
        This is supported by BuildKit and classic Docker (including
        ``DockerBackend``), but rejected by remote builders that disallow
        external-image ``COPY --from``.

        A multi-source copy requires ``dest`` to end in ``/`` — ``docker build``
        treats any other destination as a single file name and rejects the copy.
        The image reference and copy fields are validated when the layer is
        constructed, so an invalid reference or destination fails immediately.
        An ``image`` matching a defined stage name is rejected to prevent
        stage/registry ambiguity; use ``copy_from_stage()``.
        """
        normalized_src = _normalize_copy_src(src)
        updated = self._with(CopyFromImage(image=image, src=normalized_src, dest=dest, chown=chown))
        # A bare copy_from_image() image that matches a stage name is ambiguous,
        # so reject it as soon as the graph is known.
        updated._collect_stages()
        return updated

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
        return self._with_packages(NpmInstall, packages)

    def pnpm_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(PnpmInstall, packages)

    def brew_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(BrewInstall, packages)

    def rust_install(self) -> ImageSpec:
        """Install Rust via rustup. Sets PATH for cargo/rustc."""
        return self._with(RustInstall())

    def cargo_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(CargoInstall, packages)

    def uvx_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(UvxInstall, packages)

    def _validate_final_stage_name(self, stage_names: set[str]) -> None:
        if self.stage_name is None:
            return
        if self.stage_name.lower() in {name.lower() for name in stage_names}:
            raise ValueError(
                f"Final stage name {self.stage_name!r} conflicts with an earlier stage of the same name"
            )

    def _pinned_from_ref(self, resolved_digests: Mapping[str, str]) -> str:
        if (
            self.pin_digest
            and not self._base_is_stage
            and "@" not in self.base
            and self.base in resolved_digests
        ):
            return f"{self.base}@{resolved_digests[self.base]}"
        return self.base

    def _build_canonical_payload(
        self,
        *,
        client: Any,
        resolved_digests: Mapping[str, str],
        buildkit: bool,
        stages_with_hashes: tuple[tuple[StageSpec, str], ...],
        warned_pin: list[bool],
        include_stage_name: bool = True,
    ) -> dict[str, Any]:
        # ``_hash_collected_stages`` renders a stage under its ``StageSpec.name``,
        # never its own ``stage_name``, so that alias is invisible in the emitted
        # Dockerfile and must not reach validation, rendering, or the payload.
        effective_stage_name = self.stage_name if include_stage_name else None
        stage_names = {s.name for s, _ in stages_with_hashes}
        if include_stage_name:
            self._validate_final_stage_name(stage_names)

        base_is_unpinned = self.pin_digest and not self._base_is_stage and "@" not in self.base
        if base_is_unpinned and self.base in resolved_digests:
            base_entry: dict[str, Any] = {"ref": self.base, "digest": resolved_digests[self.base]}
        else:
            if base_is_unpinned and client is None and not warned_pin[0]:
                warned_pin[0] = True
                logger.warning(
                    "containerspec.hash.pin_digest_skipped",
                    extra={"reason": "no client available for daemonless target, using tag string"},
                )
            base_entry = {"ref": self.base}

        if (
            self.pin_digest
            and client is None
            and not warned_pin[0]
            and any(
                (ref := _unpinned_image_ref(layer, buildkit=buildkit)) is not None
                and ref not in resolved_digests
                for layer in self.layers
            )
        ):
            warned_pin[0] = True
            logger.warning(
                "containerspec.hash.pin_digest_skipped",
                extra={"reason": "no client available for daemonless target, using tag string"},
            )

        from_ref = self._pinned_from_ref(resolved_digests)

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
            stage_as=effective_stage_name,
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
        if effective_stage_name:
            payload["stage_name"] = effective_stage_name
        if stages_with_hashes:
            payload["stages"] = [
                {"name": s.name, "hash": stage_hash} for s, stage_hash in stages_with_hashes
            ]
        return payload

    def _collect_stages(self) -> tuple[StageSpec, ...]:
        """Collect transitive stages in dependency order and validate the stage graph."""
        stages = self._collect_stages_unvalidated()
        self._validate_stage_graph(stages)
        return stages

    def _collect_stages_unvalidated(
        self,
        *,
        _memo: dict[int, tuple[StageSpec, ...]] | None = None,
    ) -> tuple[StageSpec, ...]:
        """Collect all stages transitively in dependency order, deduplicating identical stages.

        Raises ``ValueError`` when two stages share a name (case-insensitively) with
        different specs, or when identical specs are spelled with different casing.
        """
        memo = _memo if _memo is not None else {}
        ordered: list[StageSpec] = []
        seen: dict[str, tuple[str, ImageSpec]] = {}

        def _add(stage: StageSpec) -> None:
            key = stage.name.lower()
            existing = seen.get(key)
            if existing is not None:
                existing_name, existing_spec = existing
                if existing_name != stage.name:
                    raise ValueError(
                        f"Conflicting stage names {existing_name!r} and {stage.name!r} "
                        "differ only in case; BuildKit stage names are case-insensitive"
                    )
                if existing_spec is not stage.spec and existing_spec != stage.spec:
                    raise ValueError(
                        f"Conflicting duplicate stage name {stage.name!r}: "
                        f"two stages share the name {stage.name!r} with different specs"
                    )
                return
            seen[key] = (stage.name, stage.spec)
            ordered.append(stage)

        def _visit(stage: StageSpec) -> None:
            spec_id = id(stage.spec)
            deps = memo.get(spec_id)
            if deps is None:
                deps = stage.spec._collect_stages_unvalidated(_memo=memo)
                memo[spec_id] = deps
            for dep in deps:
                _add(dep)
            _add(stage)

        for stage in self.stages:
            _visit(stage)

        return tuple(ordered)

    def _validate_stage_graph(self, stages: tuple[StageSpec, ...]) -> None:
        """Reject ambiguous stage references before any network or staging I/O."""
        self._validate_final_stage_name({s.name for s in stages})
        defined_names = {s.name.lower() for s in stages}
        if self.stage_name is not None:
            defined_names.add(self.stage_name.lower())

        prior_names: set[str] = set()
        for stage in stages:
            spec = stage.spec
            if not spec._base_is_stage and spec.base.lower() in prior_names:
                raise ValueError(
                    f"Stage {stage.name!r} has FROM {spec.base!r}, which shadows an earlier "
                    "build stage of the same name; use ImageSpec.from_stage() to build on a stage"
                )
            _reject_stage_shadowing_copy_from_images(spec, defined_names)
            prior_names.add(stage.name.lower())

        if not self._base_is_stage and self.base.lower() in prior_names:
            raise ValueError(
                f"FROM {self.base!r} shadows an earlier build stage of the same name; "
                "use ImageSpec.from_stage() to build on a stage"
            )
        _reject_stage_shadowing_copy_from_images(self, defined_names)

    def _hash_collected_stages(
        self,
        *,
        client: Any,
        resolved_digests: Mapping[str, str],
        buildkit: bool,
        warned_pin: list[bool],
    ) -> tuple[tuple[StageSpec, str], ...]:
        """Collect transitive stages in topological order and hash each stage once."""
        stage_memo: dict[int, tuple[StageSpec, ...]] = {}
        ordered_stages = self._collect_stages_unvalidated(_memo=stage_memo)
        self._validate_stage_graph(ordered_stages)
        if not ordered_stages:
            return ()

        hashes_by_name: dict[str, str] = {}
        result: list[tuple[StageSpec, str]] = []
        for stage in ordered_stages:
            dep_entries = tuple(
                (dep, hashes_by_name[dep.name]) for dep in stage_memo[id(stage.spec)]
            )
            payload = stage.spec._build_canonical_payload(
                client=client,
                resolved_digests=resolved_digests,
                buildkit=buildkit,
                stages_with_hashes=dep_entries,
                warned_pin=warned_pin,
                include_stage_name=False,
            )
            stage_hash = _hash_canonical_json(_serialize_canonical_payload(payload))
            hashes_by_name[stage.name] = stage_hash
            result.append((stage, stage_hash))
        return tuple(result)

    def _has_unpinned_external_refs(
        self,
        *,
        resolved_digests: Mapping[str, str] | None,
        buildkit: bool,
    ) -> bool:
        """Whether the rendered Dockerfile carries a tag-only external image reference.

        Derived from the references rendering actually emits rather than from the
        caller's ``pin_digest`` intent, so it never diverges from the Dockerfile:
        a daemonless build resolves no digests, leaving a floating tag tag-only,
        while an already-pinned parent stage leaves nothing to refresh.
        """
        digests = resolved_digests or {}
        for spec in (*(stage.spec for stage in self._collect_stages()), self):
            if not spec._base_is_stage and "@" not in spec._pinned_from_ref(digests):
                return True
            for layer in spec.layers:
                ref = _unpinned_image_ref(layer, buildkit=buildkit)
                if ref is not None and not (spec.pin_digest and ref in digests):
                    return True
        return False

    def _collect_unpinned_refs(self, *, buildkit: bool) -> tuple[str, ...]:
        """Collect deduplicated unpinned image refs eligible for digest pinning.

        Validates ``buildkit=False`` compatibility for custom ``add_python(uv_version=...)``
        layers across all collected stages and ``self`` before returning.
        """
        stages = self._collect_stages()
        specs = (*(s.spec for s in stages), self)
        if not buildkit:
            # A portable custom uv pin is known to be invalid. Reject it before
            # registry work so a registry failure cannot mask the actionable error.
            for spec in specs:
                for layer in spec.layers:
                    if isinstance(layer, AddPython):
                        require_buildkit_for_uv_version(layer.uv_version, buildkit=False)

        seen: set[str] = set()
        ordered: list[str] = []

        def _add(ref: str, *, eligible: bool) -> None:
            if eligible and "@" not in ref and ref not in seen:
                seen.add(ref)
                ordered.append(ref)

        def _collect_from_spec(spec: ImageSpec) -> None:
            if not spec._base_is_stage:
                _add(spec.base, eligible=spec.pin_digest)
            for layer in spec.layers:
                ref = _unpinned_image_ref(layer, buildkit=buildkit)
                if ref is not None:
                    _add(ref, eligible=spec.pin_digest)

        for stage in stages:
            _collect_from_spec(stage.spec)
        _collect_from_spec(self)

        return tuple(ordered)

    def _validate_resolved_digests(
        self,
        resolved_digests: object,
        *,
        buildkit: bool,
    ) -> dict[str, str]:
        """Validate caller-supplied ``resolved_digests`` and verify completeness."""
        if not isinstance(resolved_digests, Mapping):
            raise ValueError(
                "resolved_digests must be a mapping of image ref to digest, "
                f"got {type(resolved_digests).__name__}"
            )
        mapping = cast(Mapping[object, object], resolved_digests)
        validated: dict[str, str] = {}
        for ref, digest in mapping.items():
            if not isinstance(ref, str):
                raise ValueError(
                    f"resolved_digests keys must be str, got {type(ref).__name__}: {ref!r}"
                )
            validated_ref = validate_image_ref(ref, field="resolved_digests image ref")
            validated_digest = validate_oci_digest(
                digest, field=f"resolved_digests digest for {validated_ref!r}"
            )
            validated[validated_ref] = validated_digest

        required_refs = self._collect_unpinned_refs(buildkit=buildkit)
        missing = [ref for ref in required_refs if ref not in validated]
        if missing:
            missing_str = ", ".join(repr(ref) for ref in missing)
            raise ValueError(
                f"resolved_digests is missing digest(s) for unpinned image reference(s): "
                f"{missing_str}"
            )
        return validated

    async def resolve_digests(
        self,
        *,
        client: Any = None,
        resolver: Callable[[str], str | Awaitable[str]] | None = None,
        buildkit: bool = True,
    ) -> dict[str, str]:
        """Resolve manifest digests for all eligible unpinned image references.

        Collects every unique unpinned image reference across all transitive build
        stages and this spec (base images, ``copy_from_image()`` references, and
        custom ``add_python(uv_version=...)`` images when ``buildkit=True`` for specs
        with ``pin_digest=True``) and resolves each unique reference once.

        Pass the returned mapping into :meth:`to_dockerfile`, :meth:`content_hash`,
        or :meth:`tag` via ``resolved_digests=`` to render digest-pinned Dockerfiles
        and compute matching content hashes for external builders without coupling
        rendering to network I/O.

        Args:
            client: A Docker SDK client exposing ``client.images.get_registry_data(ref)``.
                Blocking lookups are offloaded via ``asyncio.to_thread``. Mutually
                exclusive with ``resolver``.
            resolver: A sync or async callable accepting an image reference ``str``
                and returning an OCI digest string (e.g. ``"sha256:..."``). Sync
                callables are offloaded via ``asyncio.to_thread``. Mutually exclusive
                with ``client``.
            buildkit: Whether to resolve for BuildKit rendering (``True``) or portable
                rendering (``False``). Custom ``add_python(uv_version=...)`` layers
                require ``buildkit=True`` and raise ``ValueError`` before any I/O.

        Returns:
            A fresh ``dict[str, str]`` mapping each resolved image reference to its
            validated OCI digest.

        Raises:
            ValueError: If neither or both of ``client`` and ``resolver`` are given,
                or if ``buildkit=False`` is incompatible with custom ``uv_version``.
            TypeError: If ``resolver`` is not callable.
            RuntimeError: If the client or resolver returns ``None``, an empty string,
                a non-string, or a malformed OCI digest (``sha256``, ``sha512``, and
                ``blake3`` must carry their exact lowercase hex payload). Provider
                exceptions propagate unchanged.
        """
        if (client is None) == (resolver is None):
            raise ValueError("resolve_digests() requires exactly one of 'client' or 'resolver'")
        if resolver is not None and not callable(resolver):
            raise TypeError(
                f"resolve_digests() resolver must be callable, got {type(resolver).__name__}"
            )

        refs = self._collect_unpinned_refs(buildkit=buildkit)
        if not refs:
            return {}

        resolved: dict[str, str] = {}
        if resolver is not None:
            is_async = inspect.iscoroutinefunction(resolver)
            for ref in refs:
                raw: object
                if is_async:
                    raw = resolver(ref)
                else:
                    raw = await asyncio.to_thread(resolver, ref)
                if inspect.isawaitable(raw):
                    raw = await raw
                resolved[ref] = _validate_resolved_provider_digest(ref, raw)
        else:
            for ref in refs:
                registry_data = await asyncio.to_thread(client.images.get_registry_data, ref)
                raw_digest: object = getattr(registry_data, "id", None)
                resolved[ref] = _validate_resolved_provider_digest(ref, raw_digest)

        return resolved

    def _resolve_all_digests(self, *, client: Any, buildkit: bool) -> dict[str, str]:
        """Resolve registry digests once for all unique pinned image refs across stages and self."""
        if client is None:
            return {}
        refs = self._collect_unpinned_refs(buildkit=buildkit)
        resolved: dict[str, str] = {}
        for ref in refs:
            registry_data = client.images.get_registry_data(ref)
            raw_digest: object = getattr(registry_data, "id", None)
            resolved[ref] = _validate_resolved_provider_digest(ref, raw_digest)
        return resolved

    def _canonical_payload(
        self,
        *,
        client: Any,
        resolved_digests: Mapping[str, str] | None = None,
        buildkit: bool = True,
    ) -> dict[str, Any]:
        digests: Mapping[str, str] = (
            resolved_digests
            if resolved_digests is not None
            else self._resolve_all_digests(client=client, buildkit=buildkit)
        )
        warned_pin = [False]
        stages_with_hashes = self._hash_collected_stages(
            client=client,
            resolved_digests=digests,
            buildkit=buildkit,
            warned_pin=warned_pin,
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
        resolved_digests: Mapping[str, str] | None = None,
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
        resolved_digests: Mapping[str, str] | None = None,
        buildkit: bool = True,
    ) -> str:
        return _hash_canonical_json(
            self._canonical_json(
                client=client, resolved_digests=resolved_digests, buildkit=buildkit
            )
        )

    def content_hash(
        self,
        *,
        client: Any = None,
        buildkit: bool = True,
        resolved_digests: Mapping[str, str] | None = None,
    ) -> str:
        """Return the SHA-256 content hash for this spec.

        Two inputs affect the computed hash and must match how ``build()`` runs
        if you precompute a hash ahead of time:

        1. ``client`` / ``resolved_digests`` and base digest pinning: when
           ``pin_digest=True`` (the default), ``build()`` resolves registry
           manifest digests through ``client`` for Docker-client targets (such as
           ``DockerTarget``), whereas daemonless targets or calling
           ``content_hash()`` with neither ``client`` nor ``resolved_digests``
           hash the raw image tag string without pinning. Passing
           ``resolved_digests=`` (for example from :meth:`resolve_digests`)
           validates and uses those digests directly without network I/O,
           producing the exact same hash as passing a ``client`` returning those
           digests. Passing both ``client`` and ``resolved_digests`` raises
           ``ValueError``.
        2. ``buildkit`` mode: ``build()`` derives ``buildkit`` from
           ``backend.supports_buildkit`` (``True`` for BuildKit and Buildah,
           ``False`` for ``DockerBackend``), while ``content_hash()`` defaults
           to ``buildkit=True``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise.

        To match a build's exact hash, pass the same ``client`` (or
        ``resolved_digests``) and ``buildkit`` mode that ``build()`` will use, or
        consume the hash/tag on the artifact returned by ``build()`` (for example
        ``BuiltImage.tag``) directly.
        """
        if client is not None and resolved_digests is not None:
            raise ValueError(
                "content_hash() accepts either 'client' or 'resolved_digests', not both"
            )
        digests = (
            self._validate_resolved_digests(resolved_digests, buildkit=buildkit)
            if resolved_digests is not None
            else None
        )
        return self._content_hash(client=client, resolved_digests=digests, buildkit=buildkit)

    def tag(
        self,
        name: str,
        *,
        client: Any = None,
        buildkit: bool = True,
        resolved_digests: Mapping[str, str] | None = None,
    ) -> str:
        """Return the content-hashed tag ``{name}:sha-{hash[:16]}``.

        Two inputs affect the computed tag and must match how ``build()`` runs
        if you precompute a tag ahead of time:

        1. ``client`` / ``resolved_digests`` and base digest pinning: when
           ``pin_digest=True`` (the default), ``build()`` resolves registry
           manifest digests through ``client`` for Docker-client targets (such as
           ``DockerTarget``), whereas daemonless targets or calling ``tag()``
           with neither ``client`` nor ``resolved_digests`` hash the raw image
           tag string without pinning. Passing ``resolved_digests=`` (for example
           from :meth:`resolve_digests`) validates and uses those digests directly
           without network I/O, producing the exact same tag as passing a
           ``client`` returning those digests. Passing both ``client`` and
           ``resolved_digests`` raises ``ValueError``.
        2. ``buildkit`` mode: ``build()`` derives ``buildkit`` from
           ``backend.supports_buildkit`` (``True`` for BuildKit and Buildah,
           ``False`` for ``DockerBackend``), while ``tag()`` defaults to
           ``buildkit=True``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise. ``name`` must be an untagged repository
        name (``distribution/reference`` grammar), so a tag or digest suffix
        raises ``ValueError``.

        To match a build's exact tag, pass the same ``client`` (or
        ``resolved_digests``) and ``buildkit`` mode that ``build()`` will use, or
        consume ``BuiltImage.tag`` directly from the result of ``build()``.
        """
        if client is not None and resolved_digests is not None:
            raise ValueError("tag() accepts either 'client' or 'resolved_digests', not both")
        validated_name = validate_repo_name(name, field="tag name")
        return (
            f"{validated_name}:sha-"
            f"{self.content_hash(client=client, buildkit=buildkit, resolved_digests=resolved_digests)[:16]}"
        )

    def to_dockerfile(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
    ) -> str:
        """Generate a Dockerfile from the layer sequence. Pure — no Docker or network I/O.

        With ``buildkit=True`` (default), emits ``# syntax=docker/dockerfile:1.7``
        (overridable via ``syntax=``), BuildKit ``--mount=type=cache`` flags, and,
        for ``add_python()`` without a custom ``uv_version``, digest-pinned
        ``COPY --from=ghcr.io/astral-sh/uv:...``.

        The ``syntax=`` argument controls the ``# syntax=`` header for callers that
        pin a custom or digest-pinned frontend image (for example
        ``syntax="docker/dockerfile:1.10"`` or
        ``syntax="docker/dockerfile:1.7@sha256:..."``) and accepts ``None`` to omit
        the directive entirely (for air-gapped environments where BuildKit's
        built-in frontend already supports the emitted features). Non-``None``
        values are validated as image references in both ``buildkit`` modes and
        reject injection or malformed digests with ``ValueError``. The directive is
        emitted only when ``buildkit=True`` and ``syntax`` is not ``None``, so
        ``buildkit=False`` stays the master portable switch regardless of
        ``syntax``. ``content_hash()``, ``tag()``, and ``build()`` are unaffected:
        they use the default BuildKit syntax directive in BuildKit mode (and omit
        it in portable mode).

        With ``buildkit=False``, omits the ``# syntax=`` directive, omits
        ``--mount=type=cache`` flags, and switches ``add_python()`` to a
        SHA-256-verified tarball download (avoiding implicit BuildKit directives
        and implicit external-image ``COPY --from``). Explicit
        ``copy_from_image()`` layers still emit ``COPY --from=<image>``.

        When ``resolved_digests`` is ``None`` (default), unpinned image references
        render tag-only. Pass a validated mapping (for example from
        :meth:`resolve_digests`) via ``resolved_digests=`` to emit digest-pinned
        ``FROM`` and ``COPY --from`` references across all stages and layers where
        ``pin_digest=True``. Every entry is validated as a valid image reference
        and OCI digest (``sha256``, ``sha512``, and ``blake3`` require their exact
        lowercase hex payload), and every eligible unpinned reference in the spec
        must be present (extra valid entries are allowed); malformed or incomplete
        mappings raise ``ValueError``.

        An explicit ``add_python(uv_version=...)`` requires ``buildkit=True`` and
        raises ``ValueError`` otherwise: portable rendering can only verify the
        built-in uv tarball against its baked-in checksums.
        """
        if syntax is not None:
            validate_image_ref(syntax, field="syntax")
        digests = (
            self._validate_resolved_digests(resolved_digests, buildkit=buildkit)
            if resolved_digests is not None
            else None
        )
        return self._render_dockerfile(buildkit=buildkit, syntax=syntax, resolved_digests=digests)

    def _render_stage_body(
        self,
        *,
        from_ref: str,
        buildkit: bool,
        include_header: bool,
        stage_as: str | None,
        resolved_digests: Mapping[str, str],
        syntax: str | None = _DEFAULT_DOCKERFILE_SYNTAX,
        canonical_copy_sources: bool = False,
        staged_copy_sources: Mapping[int, Sequence[str]] | None = None,
    ) -> list[str]:
        """Render the optional syntax header, ``FROM`` line, and layers for a single stage."""
        lines: list[str] = []
        if include_header and buildkit and syntax is not None:
            lines.append(f"# syntax={syntax}")

        validated_from = validate_image_ref(from_ref, field="base image")
        if stage_as is not None:
            lines.append(f"FROM {validated_from} AS {stage_as}")
        else:
            lines.append(f"FROM {validated_from}")

        ctx = build_render_context(self, up_to=0, buildkit=buildkit)
        for i, layer in enumerate(self.layers):
            lines.append("")
            lines.extend(
                render_layer(
                    self,
                    layer,
                    ctx,
                    resolved_digests=resolved_digests,
                    canonical_copy_sources=canonical_copy_sources,
                    staged_copy_sources=(
                        staged_copy_sources.get(i) if staged_copy_sources is not None else None
                    ),
                )
            )
            ctx.update(layer)
        return lines

    def _render_dockerfile(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        staged_copy_sources: Sequence[Mapping[int, Sequence[str]]] | None = None,
    ) -> str:
        digests: Mapping[str, str] = resolved_digests or {}
        collected_stages = self._collect_stages()
        from_ref = self._pinned_from_ref(digests)

        if not collected_stages:
            final_staged = staged_copy_sources[0] if staged_copy_sources is not None else None
            lines = self._render_stage_body(
                from_ref=from_ref,
                buildkit=buildkit,
                include_header=True,
                stage_as=self.stage_name,
                resolved_digests=digests,
                syntax=syntax,
                staged_copy_sources=final_staged,
            )
            return "\n".join(lines) + "\n"

        lines: list[str] = []
        for stage_idx, stage in enumerate(collected_stages):
            stage_from = stage.spec._pinned_from_ref(digests)
            stage_staged = (
                staged_copy_sources[stage_idx] if staged_copy_sources is not None else None
            )
            lines.extend(
                stage.spec._render_stage_body(
                    from_ref=stage_from,
                    buildkit=buildkit,
                    # The first stage carries the (single) syntax header so the
                    # directive is emitted through the same path as single-stage specs.
                    include_header=stage_idx == 0,
                    stage_as=stage.name,
                    resolved_digests=digests,
                    syntax=syntax,
                    staged_copy_sources=stage_staged,
                )
            )
            lines.append("")

        final_staged = (
            staged_copy_sources[len(collected_stages)] if staged_copy_sources is not None else None
        )
        lines.extend(
            self._render_stage_body(
                from_ref=from_ref,
                buildkit=buildkit,
                include_header=False,
                stage_as=self.stage_name,
                resolved_digests=digests,
                syntax=syntax,
                staged_copy_sources=final_staged,
            )
        )
        return "\n".join(lines) + "\n"

    def _collect_output_redactions(self) -> dict[str, str]:
        """Collect build-scoped output redaction rules from ``ENV``, ``ARG``, and sensitive ``LABEL`` directives."""
        replacements: dict[str, str] = {}

        def _should_redact_bare(key: str, raw: str) -> bool:
            if len(raw) >= _BARE_REDACTION_MIN_LENGTH:
                return True
            return len(raw) >= 4 and _SENSITIVE_KEY_MATCHER.is_sensitive(key)

        def _add_bare_value(raw: str, *, formatted: str) -> None:
            replacements[raw] = "<redacted>"
            if len(formatted) >= 2 and formatted.startswith('"') and formatted.endswith('"'):
                unquoted_escaped = formatted[1:-1]
                if unquoted_escaped != raw:
                    replacements[unquoted_escaped] = "<redacted>"

        def _add_value(directive: str, key: str, raw: str, *, formatted: str) -> None:
            replacements[f"{directive} {key}={formatted}"] = f"{directive} {key}=<redacted>"
            if _should_redact_bare(key, raw):
                _add_bare_value(raw, formatted=formatted)

        def _add_json_pair(key: str, raw: str) -> None:
            key_json = json.dumps(key)
            replacements[f"{key_json}: {json.dumps(raw)}"] = f'{key_json}: "<redacted>"'

        for spec in (*(s.spec for s in self._collect_stages()), self):
            for layer in spec.layers:
                if isinstance(layer, Env):
                    for k, v in layer.vars.items():
                        if v:
                            formatted = format_directive_value(v, expand=layer.expand)
                            _add_value("ENV", k, v, formatted=formatted)
                            if _SENSITIVE_KEY_MATCHER.is_sensitive(k) or _should_redact_bare(k, v):
                                _add_json_pair(k, v)
                elif isinstance(layer, Arg) and layer.default:
                    formatted = format_directive_value(
                        layer.default, expand=layer.expand, quote_empty=True
                    )
                    _add_value("ARG", layer.name, layer.default, formatted=formatted)
                    if _SENSITIVE_KEY_MATCHER.is_sensitive(layer.name) or _should_redact_bare(
                        layer.name, layer.default
                    ):
                        replacements[f'# arg("{layer.name}", {json.dumps(layer.default)})'] = (
                            f'# arg("{layer.name}", "<redacted>")'
                        )
                        _add_json_pair("default", layer.default)
                elif isinstance(layer, Label):
                    for k, v in layer.labels.items():
                        if (
                            v
                            and k.lower() not in _NON_SENSITIVE_LABEL_KEYS
                            and _SENSITIVE_KEY_MATCHER.is_sensitive(k)
                        ):
                            formatted = format_directive_value(v, expand=False, always_quote=True)
                            replacements[f"LABEL {k}={formatted}"] = f"LABEL {k}=<redacted>"
                            _add_json_pair(k, v)
                            if len(v) >= 4:
                                _add_bare_value(v, formatted=formatted)
        return replacements

    def _prepare_build_context(
        self,
        *,
        buildkit: bool = True,
        resolved_digests: Mapping[str, str] | None = None,
    ) -> tuple[str, str]:
        """Stage local ``Copy`` sources into a temp context and render the build Dockerfile.

        Collects ``Copy`` layers from all transitive stage specs and the main
        spec, copies their local sources into a temp context directory
        (preserving intra-tree symlinks so staged bytes match what was hashed),
        verifies auto-hashed sources have not changed since spec construction,
        and renders the build Dockerfile directly from the domain model with
        those staged context-relative source paths.

        A build context can only be staged from real local paths, so every source
        must exist on disk — an explicit ``content_hash=`` skips construction-time
        hashing, never build-time staging.

        A spec with no ``Copy`` layers still receives an isolated empty temporary
        context directory: the host working directory may hold unrelated files and
        must never be sent to the builder.

        Returns ``(context_path, effective_dockerfile)``.
        """
        collected_stages = self._collect_stages()
        all_specs = (*(stage.spec for stage in collected_stages), self)
        copy_entries: list[tuple[int, int, Copy]] = [
            (spec_idx, layer_idx, layer)
            for spec_idx, spec in enumerate(all_specs)
            for layer_idx, layer in enumerate(spec.layers)
            if isinstance(layer, Copy)
        ]

        if not copy_entries:
            # Zero-Copy builds still hand the builders an isolated context: the
            # host working directory may contain unrelated and sensitive files,
            # and ``.`` would expose all of them to BuildKit/Buildah.
            dockerfile = self._render_dockerfile(
                buildkit=buildkit,
                resolved_digests=resolved_digests,
            )
            return tempfile.mkdtemp(prefix="containerspec-context-"), dockerfile

        started = time.monotonic()
        logger.debug(
            "containerspec.staging.start",
            extra={
                "layer_count": len(copy_entries),
                "source_count": sum(len(layer.src_paths) for _, _, layer in copy_entries),
            },
        )

        context_dir = tempfile.mkdtemp(prefix="containerspec-context-")
        staged: dict[str, tuple[str, bool, tuple[str, ...]]] = {}
        staged_names: dict[tuple[str, bool, tuple[str, ...]], str] = {}
        staged_by_spec: list[dict[int, tuple[str, ...]]] = [{} for _ in all_specs]
        staged_hashes: dict[_StagedHashKey, str] = {}

        try:
            for spec_idx, layer_idx, layer in copy_entries:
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

                layer_staged: list[str] = []
                for source_idx, (src, src_path, st) in enumerate(src_stats):
                    is_dir = stat.S_ISDIR(st.st_mode)
                    if not is_dir and not stat.S_ISREG(st.st_mode):
                        raise ValueError(f"Unsupported file type for copy() staging: {src_path}")
                    source_key = (src, is_dir, layer.ignore)
                    dest_name = staged_names.get(source_key)
                    if dest_name is None:
                        src_hash = (
                            layer.src_hashes[source_idx]
                            if layer.auto_hashed and source_idx < len(layer.src_hashes)
                            else None
                        )
                        for duplicate_index in range(len(staged) + 1):
                            candidate = staged_name(
                                src,
                                basename=src_path.name,
                                is_dir=is_dir,
                                src_hash=src_hash,
                                content_hash=layer.content_hash,
                                ignore=layer.ignore,
                                duplicate_index=duplicate_index,
                            )
                            if candidate not in staged:
                                dest_name = candidate
                                break
                        if dest_name is None:  # pragma: no cover - pigeonhole bound guarantees slot
                            raise RuntimeError(f"Failed to allocate staged path for {src!r}")
                        # The same source copied to several destinations (even across
                        # auto-hashed and explicit-hash layers) stages once; distinct
                        # host sources with equal keys get distinct slots so each keeps
                        # its own metadata and mutation re-hash.
                        staged[dest_name] = source_key
                        staged_names[source_key] = dest_name
                        ctx_dest = Path(context_dir) / dest_name
                        ctx_dest.parent.mkdir(parents=True, exist_ok=True)
                        if is_dir:
                            # Staging and hashing share one ordered selection, so a
                            # denied-by-default tree stages exactly what it hashed.
                            stage_directory_tree(src_path, ctx_dest, layer.ignore)
                        else:
                            shutil.copy2(src_path, ctx_dest)
                    layer_staged.append(dest_name)

                if layer.auto_hashed:
                    hash_key = (
                        tuple(zip(layer.src_paths, layer_staged, strict=True)),
                        layer.ignore,
                    )
                    staged_hash = staged_hashes.get(hash_key)
                    if staged_hash is None:
                        staged_pairs = [
                            (src, Path(context_dir) / dest_name)
                            for src, dest_name in zip(layer.src_paths, layer_staged, strict=True)
                        ]
                        # Hash every staged byte without re-filtering so any over-staged excluded file fails verification.
                        staged_hash = hash_staged_copy_sources(staged_pairs)
                        staged_hashes[hash_key] = staged_hash
                    if staged_hash != layer.content_hash:
                        raise ValueError(
                            f"copy() source {layer.src!r} changed after spec construction "
                            f"(expected {layer.content_hash[:16]}, got {staged_hash[:16]}). "
                            "Reconstruct the ImageSpec to include the updated files."
                        )

                staged_by_spec[spec_idx][layer_idx] = tuple(layer_staged)

            dockerfile = self._render_dockerfile(
                buildkit=buildkit,
                resolved_digests=resolved_digests,
                staged_copy_sources=staged_by_spec,
            )
            df_path = Path(context_dir) / "Dockerfile"
            df_path.write_text(dockerfile, encoding="utf-8")
        except BaseException:
            remove_tree(context_dir)
            raise

        logger.debug(
            "containerspec.staging.complete",
            extra={
                "layer_count": len(copy_entries),
                "staged_count": len(staged),
                "elapsed_seconds": round(time.monotonic() - started, 3),
            },
        )
        return context_dir, dockerfile

    def _enrich_result[T](self, result: T) -> T:
        from containerspec.targets import BuiltImage

        if isinstance(result, BuiltImage):
            return cast(
                T,
                replace(
                    result,
                    hf_home=self._resolve_hf_home(),
                    uid=self._resolve_uid(),
                ),
            )
        return result

    def parent_stage(self) -> StageSpec | None:
        """Return the registered build stage this spec builds FROM, when it is stage-derived."""
        if not self._base_is_stage:
            return None
        base_lower = self.base.lower()
        for stage in self.stages:
            if stage.name.lower() == base_lower:
                return stage
        return None

    @overload
    async def build(
        self,
        target: str | DockerTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
    ) -> BuiltImage: ...

    @overload
    async def build(
        self,
        target: FirecrackerRootfsTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
    ) -> FirecrackerRootfs: ...

    @overload
    async def build(
        self,
        target: OciTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
    ) -> OciArtifact: ...

    @overload
    async def build(
        self,
        target: BuildTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
    ) -> object: ...

    async def build(
        self,
        target: str | BuildTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
    ) -> object:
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
        staging operations are offloaded to leased worker threads so concurrent
        builds do not block the event loop, and a worker that fails after the
        caller stopped waiting still logs its failure instead of dropping it.
        Cancelling mid-build still removes a staged context: whichever of the caller
        and the staging worker finishes second owns that removal.

        When no ``client`` is supplied, the client ``build()`` creates for a
        client-requiring target is closed on every exit path, after any in-flight
        Docker worker still leasing it has finished. A
        ``DockerBackend(client=...)`` is reused instead of opening a second daemon
        connection, and a conflicting ``client`` plus ``DockerBackend(client=...)``
        raises ``ValueError``.
        """
        from containerspec.backends import (
            BuildahBackend,
            DockerBackend,
            DockerClientOwner,
            auto_detect_backend,
            bind_docker_client_owner,
            close_docker_client,
            ensure_compatible_docker_clients,
            open_docker_client,
        )
        from containerspec.targets import AtomicCacheTarget, DockerTarget, PreflightTarget

        resolved_target: BuildTarget = (
            DockerTarget(name=target) if isinstance(target, str) else target
        )

        # Redaction must be active before the Docker client is created so teardown
        # diagnostics are scrubbed like every other build message.
        with bind_output_redaction(self._collect_output_redactions()):
            client_owner: DockerClientOwner | None = None
            primary_failed = False
            try:
                if client is None and resolved_target.needs_client:
                    if isinstance(backend, DockerBackend) and backend.client is not None:
                        # Reuse the backend's daemon connection rather than opening a second one.
                        client = backend.client
                    else:
                        client = await open_docker_client()
                        client_owner = DockerClientOwner(client)
                if backend is None:
                    backend = await run_with_lease(
                        None,
                        functools.partial(
                            auto_detect_backend, target=resolved_target, client=client
                        ),
                        abandoned_extra={"operation": "detect_backend"},
                    )
                if isinstance(backend, DockerBackend):
                    ensure_compatible_docker_clients(backend.client, client)

                use_buildkit = bool(getattr(backend, "supports_buildkit", True))
                resolved_digests: dict[str, str] | None = (
                    await run_with_lease(
                        client_owner,
                        functools.partial(
                            self._resolve_all_digests, client=client, buildkit=use_buildkit
                        ),
                        abandoned_extra={"operation": "resolve_digests"},
                    )
                    if client is not None
                    else None
                )
                canonical = self._canonical_json(
                    client=client, resolved_digests=resolved_digests, buildkit=use_buildkit
                )
                hash_str = _hash_canonical_json(canonical)
                hash_16 = hash_str[:16]
                tag = f"{resolved_target.name}:sha-{hash_16}"
                target_name = type(resolved_target).__name__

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
                        "tag": redact_text(tag),
                        "target": target_name,
                        "error": summary,
                    }
                    if dockerfile_debug_path is not None:
                        error_extra["dockerfile"] = redact_text(dockerfile_debug_path)
                    if cmd is not None:
                        error_extra["cmd"] = redact_cmd(cmd)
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
                    safe_target_name = redact_text(resolved_target.name)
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

                try:
                    if isinstance(resolved_target, AtomicCacheTarget):
                        cached: object = await run_with_lease(
                            client_owner,
                            functools.partial(
                                resolved_target.lookup_cache, hash=hash_16, client=client
                            ),
                            abandoned_extra={"operation": "lookup_cache"},
                        )
                        if cached is not None:
                            logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
                            return self._enrich_result(cached)
                    elif await run_with_lease(
                        client_owner,
                        functools.partial(resolved_target.exists, hash=hash_16, client=client),
                        abandoned_extra={"operation": "check_cache"},
                    ):
                        logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
                        cached = await run_with_lease(
                            client_owner,
                            functools.partial(
                                resolved_target.result_from_cache, hash=hash_16, client=client
                            ),
                            abandoned_extra={"operation": "read_cache"},
                        )
                        return self._enrich_result(cached)

                    logger.info("containerspec.build.cache_miss", extra={"hash": hash_16})

                    if isinstance(resolved_target, PreflightTarget):
                        try:
                            resolved_target.preflight_export()
                        except MissingToolError as e:
                            _emit_build_failed(e)
                            raise
                        except Exception as e:
                            raise _build_error(e) from e

                    if isinstance(backend, BuildahBackend):
                        try:
                            backend.preflight()
                        except MissingToolError as e:
                            _emit_build_failed(e)
                            raise

                    pull = self._has_unpinned_external_refs(
                        resolved_digests=resolved_digests, buildkit=use_buildkit
                    )

                    staging = StagingHandoff()
                    try:
                        context_path, dockerfile = await run_with_lease(
                            None,
                            functools.partial(
                                staging.stage,
                                functools.partial(
                                    self._prepare_build_context,
                                    buildkit=use_buildkit,
                                    resolved_digests=resolved_digests,
                                ),
                            ),
                            abandoned_extra={"operation": "stage_build_context"},
                        )
                        try:
                            with (
                                bind_staging_handoff(staging),
                                bind_docker_client_owner(client_owner),
                            ):
                                result: object = await resolved_target.export(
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
                            debug_path, write_err = await asyncio.to_thread(
                                _save_failed_dockerfile, dockerfile, hash_16=hash_16
                            )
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
                            extra={
                                "hash": hash_16,
                                "tag": redact_text(tag),
                                "target": target_name,
                            },
                        )
                    raise
                except Exception as e:
                    _emit_build_failed(e)
                    raise
            except BaseException:
                primary_failed = True
                raise
            finally:
                if client_owner is not None:
                    deferred_client = client_owner.release_owner()
                    if deferred_client is not None:
                        await close_docker_client(deferred_client, primary_failed=primary_failed)

        logger.info("containerspec.build.complete", extra={"hash": hash_16, "tag": tag})
        return self._enrich_result(result)

    def _resolve_hf_home(self) -> str | None:
        """Resolve HF_HOME from env layers (last one wins) or the active user's home.

        Returns ``None`` when the winning ``HF_HOME`` uses variable expansion, or
        when a non-root user's home directory is not statically known, rather than
        claiming an unresolved or root-owned cache directory.
        """
        current: ImageSpec | None = self
        while current is not None:
            for layer in reversed(current.layers):
                if isinstance(layer, Env) and "HF_HOME" in layer.vars:
                    raw_hf_home = layer.vars["HF_HOME"]
                    if layer.expand and "$" in raw_hf_home:
                        # The winning HF_HOME expands at build time, so the host
                        # cannot report a static cache path (mirrors ENV HOME).
                        return None
                    return raw_hf_home
            parent = current.parent_stage()
            current = parent.spec if parent is not None else None
        home = build_render_context(self).known_home
        if home is None:
            return None
        return f"{home.rstrip('/')}/.cache/huggingface"

    def _resolve_uid(self) -> int | None:
        """Resolve uid from user/switch_user layers and inherited stages."""
        return build_render_context(self).uid

    def __repr__(self) -> str:
        return f"ImageSpec(base={self.base!r}, layers={len(self.layers)})"
