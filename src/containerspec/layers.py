"""Frozen layer dataclasses, typed BuildKit mounts, and canonical payload serialization.

The closed ``AnyLayer`` union collects every layer kind. ``CacheMount``,
``SecretMount``, and ``BindMount`` are not layers; they attach to a run layer
that runs a command, and ``layer_mounts`` is the single seam that reports which
mounts a layer carries. They are kept here so payload serialization and
rendering share one definition.

``uv_image_ref`` is re-exported from ``containerspec._uv_pins``, which owns the
registry reference format, so existing ``containerspec.layers.uv_image_ref``
callers keep working.
"""

from __future__ import annotations

import posixpath
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, assert_never, cast, get_args

if TYPE_CHECKING:
    from containerspec.spec import StageSpec

from containerspec._staging import (
    canonical_copy_src,
    compile_glob_pattern,
    normalize_ignore_patterns,
)
from containerspec._uv_pins import uv_image_ref as uv_image_ref
from containerspec.validation import (
    MAX_UID_GID,
    SpecValidationError,
    frozen_mapping,
    is_root_user_part,
    require_buildkit_for_uv_version,
    validate_abs_fs_path,
    validate_bind_mount_source,
    validate_bind_mount_target,
    validate_bool,
    validate_cache_mount_id,
    validate_container_file_path,
    validate_context_copy_src,
    validate_context_dir,
    validate_copy_dest,
    validate_directive_value,
    validate_duration,
    validate_env_key,
    validate_env_mapping,
    validate_expandable_path,
    validate_fs_path,
    validate_image_ref,
    validate_int,
    validate_label_mapping,
    validate_mount_target,
    validate_name,
    validate_npm_version,
    validate_octal_mode,
    validate_package,
    validate_parents_copy_src,
    validate_path,
    validate_python_find_links,
    validate_python_index_url,
    validate_python_names,
    validate_python_requirement,
    validate_run_script_shell,
    validate_script,
    validate_secret_mount_id,
    validate_shell_commands,
    validate_stage_name,
    validate_stopsignal,
    validate_str,
    validate_tuple,
    validate_user_spec,
    validate_uv_pin,
    validate_version,
    validate_volume_path,
)


@dataclass(frozen=True)
class Layer:
    """Base type for all image layers."""


# Native package managers that can both install packages into and update a base image.
type PackageManager = Literal["apt", "dnf", "pacman", "zypper"]
PACKAGE_MANAGERS: Final[tuple[PackageManager, ...]] = ("apt", "dnf", "pacman", "zypper")


@dataclass(frozen=True)
class _PackageInstall(Layer):
    """Base for package-install layers: validates the package tuple eagerly."""

    packages: tuple[str, ...]
    _LABEL: ClassVar[str] = "package install"

    def __post_init__(self) -> None:
        validate_tuple(self.packages, field=f"{self._LABEL} packages")
        if not self.packages:
            raise SpecValidationError(f"{self._LABEL} requires at least one package")
        for package in cast(tuple[object, ...], self.packages):
            validate_package(package)


@dataclass(frozen=True)
class _PythonPackageInstall(Layer):
    """Base for pip-family installs: Python requirements plus index and install options.

    Requirements render as exec-form argv, so pip and uv stay the semantic PEP 508
    parser; construction only enforces the trust-boundary rules. ``extra_index_url``
    and ``find_links`` keep the caller's order and duplicates because uv resolves
    indexes by priority.
    """

    packages: tuple[str, ...]
    _LABEL: ClassVar[str] = "package install"
    _: KW_ONLY
    index_url: str | None = None
    extra_index_url: tuple[str, ...] = ()
    find_links: tuple[str, ...] = ()
    no_deps: bool = False
    no_build_isolation: bool = False
    pre: bool = False

    def __post_init__(self) -> None:
        validate_tuple(self.packages, field=f"{self._LABEL} packages")
        if not self.packages:
            raise SpecValidationError(f"{self._LABEL} requires at least one package")
        for package in cast(tuple[object, ...], self.packages):
            validate_python_requirement(package, field=f"{self._LABEL} package")
        if self.index_url is not None:
            validate_python_index_url(self.index_url, field=f"{self._LABEL} index_url")
        validate_tuple(self.extra_index_url, field=f"{self._LABEL} extra_index_url")
        for url in cast(tuple[object, ...], self.extra_index_url):
            validate_python_index_url(url, field=f"{self._LABEL} extra_index_url")
        validate_tuple(self.find_links, field=f"{self._LABEL} find_links")
        for entry in cast(tuple[object, ...], self.find_links):
            validate_python_find_links(entry, field=f"{self._LABEL} find_links")
        validate_bool(self.no_deps, field=f"{self._LABEL} no_deps")
        validate_bool(self.no_build_isolation, field=f"{self._LABEL} no_build_isolation")
        validate_bool(self.pre, field=f"{self._LABEL} pre")


def _validate_command_sequence(commands: object, *, field: str) -> None:
    """Require a tuple of strings; a bare ``str`` is not a command sequence."""
    validate_tuple(commands, field=field)
    for index, command in enumerate(cast(tuple[object, ...], commands)):
        if not isinstance(command, str):
            raise SpecValidationError(
                f"{field}[{index}] must be a str, got {type(command).__name__}"
            )


def _copy_src_paths(src: object, *, prefix: str, expand: bool = False) -> tuple[str, ...]:
    """Validate a copy layer's ``src`` container shape and return its source paths.

    ``expand=True`` widens the plain ``COPY`` path allowlist to allow strict
    ``$NAME`` / ``${NAME}`` variable references; the default keeps literal paths.
    """
    raw_paths: tuple[object, ...]
    if isinstance(src, str):
        raw_paths = (src,)
    elif isinstance(src, tuple):
        if not src:
            raise SpecValidationError(f"{prefix} src requires at least one source")
        raw_paths = cast(tuple[object, ...], src)
    else:
        raise TypeError(f"{prefix} src must be a str or tuple of str, got {type(src).__name__}")
    validate_source = validate_expandable_path if expand else validate_path
    return tuple(validate_source(path, field=f"{prefix} src") for path in raw_paths)


def _validate_copy_fields(
    layer: Copy | CopyFromStage | CopyFromImage,
    *,
    prefix: str,
    context_dir: str | None = None,
    parents: bool = False,
    expand: bool = False,
) -> str | None:
    """Validate the fields shared by every copy layer; return the canonical ``chmod``.

    ``context_dir`` is the host root a :class:`Copy` source resolves against; with
    one set every source must stay inside it. Stage and image copies read build
    state instead of the host, so they never pass one. ``parents`` marks a
    ``COPY --parents`` layer, whose sources must name a relative path below the
    context root and whose destination must be a directory. ``expand`` allows
    strict build-time variable references in ``src`` for the layers that opt in.
    """
    src_paths = _copy_src_paths(layer.src, prefix=prefix, expand=expand)
    validate_copy_dest(
        layer.dest, field=f"{prefix} dest", source_count=len(src_paths), parents=parents
    )
    if context_dir is not None:
        for src in src_paths:
            validate_context_copy_src(src, field=f"{prefix} src")
    if parents:
        for src in src_paths:
            validate_parents_copy_src(src, field=f"{prefix} src")
    if layer.chown is not None:
        validate_user_spec(layer.chown, field=f"{prefix} chown")
    if layer.chmod is None:
        return None
    return validate_octal_mode(layer.chmod, field=f"{prefix} chmod")


@dataclass(frozen=True)
class AddPython(Layer):
    version: str
    uv_version: str | None = None
    uv_digest: str | None = None

    def __post_init__(self) -> None:
        validate_version(self.version, field="add_python version")
        uv_version, uv_digest = validate_uv_pin(self.uv_version, self.uv_digest)
        object.__setattr__(self, "uv_version", uv_version)
        object.__setattr__(self, "uv_digest", uv_digest)


@dataclass(frozen=True)
class AptInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "apt_install"


@dataclass(frozen=True)
class ApkInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "apk_install"


@dataclass(frozen=True)
class DnfInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "dnf_install"


@dataclass(frozen=True)
class PacmanInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "pacman_install"


@dataclass(frozen=True)
class ZypperInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "zypper_install"


@dataclass(frozen=True)
class AurInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "aur_install"


@dataclass(frozen=True)
class SystemUpdate(Layer):
    """Update installed packages with the base image's native package manager.

    A typed layer rather than raw ``run_commands`` so rendering owns the
    per-manager update command and cache mounts, and ``RenderContext`` can infer
    the base image's distro family from the manager.

    ``no_cache=True`` drops the BuildKit cache mounts and the cache-enabling
    preludes, so the update runs as a self-cleaning unmounted layer that keeps
    the base image's own cache-cleanup hooks. This is not retroactive when an
    earlier layer already removed a hook, and offline rendering cannot inspect an
    external base image's package-manager configuration.
    ``cache_bust_arg`` names an ``ARG`` already declared in the current stage:
    Docker and BuildKit include active in-stage ``ARG`` values in subsequent
    ``RUN`` cache keys, and the rendered ``RUN`` leads with a ``: "${NAME}"``
    no-op to make that dependency explicit. A new builder value re-runs the
    update (and subsequent ``RUN`` steps in the stage) while every layer
    rendered before the declaration stays cached, so declare the ``ARG``
    directly above the update. Active ``ENV`` variables from explicit ``.env()``
    layers or earlier renderers are rejected because ``ENV`` shadows ``ARG``
    inside ``RUN``; offline rendering cannot inspect an external base image's
    ``Config.Env``, so choose a dedicated token name not set by the base image.
    """

    manager: PackageManager
    _: KW_ONLY
    no_cache: bool = False
    cache_bust_arg: str | None = None

    def __post_init__(self) -> None:
        if self.manager not in PACKAGE_MANAGERS:
            valid = ", ".join(repr(name) for name in PACKAGE_MANAGERS)
            raise SpecValidationError(
                f"system_update manager must be one of {valid} — got {self.manager!r}"
            )
        validate_bool(self.no_cache, field="system_update no_cache")
        if self.cache_bust_arg is not None:
            validate_env_key(self.cache_bust_arg, field="system_update cache_bust_arg")


@dataclass(frozen=True)
class UvPipInstall(_PythonPackageInstall):
    _LABEL: ClassVar[str] = "uv_pip_install"


@dataclass(frozen=True)
class PipInstall(_PythonPackageInstall):
    _LABEL: ClassVar[str] = "pip_install"


@dataclass(frozen=True)
class Env(Layer):
    vars: Mapping[str, str]
    expand: bool = False

    def __post_init__(self) -> None:
        validate_bool(self.expand, field="env expand")
        object.__setattr__(self, "vars", frozen_mapping(validate_env_mapping(self.vars)))


@dataclass(frozen=True)
class Arg(Layer):
    name: str
    default: str | None = None
    expand: bool = False

    def __post_init__(self) -> None:
        validate_env_key(self.name, field="arg name")
        validate_bool(self.expand, field="arg expand")
        if self.default is not None:
            object.__setattr__(
                self,
                "default",
                validate_directive_value(self.default, field=f"arg default for {self.name!r}"),
            )


@dataclass(frozen=True)
class Label(Layer):
    """Attach OCI image metadata labels (``LABEL``).

    With ``expand=False`` (the default) ``$`` characters in values are escaped
    so values survive build-time substitution as literals. ``expand=True``
    leaves ``$VAR`` / ``${VAR}`` references intact for ``ARG``-backed metadata
    such as ``GIT_SHA`` or ``BUILD_VERSION``; ``\\`` and ``"`` are still
    escaped and the value stays double-quoted either way. Those references
    resolve from an ``ARG`` default, a preceding ``ENV``, a value passed to
    ``build(build_args=...)``, or ``--build-arg`` passed to an external builder
    via ``to_dockerfile()``.
    """

    labels: Mapping[str, str]
    expand: bool = False

    def __post_init__(self) -> None:
        sorted_labels = validate_label_mapping(self.labels)
        object.__setattr__(self, "labels", frozen_mapping(sorted_labels))
        validate_bool(self.expand, field="label expand")


# BuildKit cache sharing modes; ``locked`` serialises concurrent builds writing
# the same cache and is the safe default.
type CacheSharing = Literal["shared", "private", "locked"]
_CACHE_SHARING_MODES: Final[tuple[str, ...]] = get_args(CacheSharing.__value__)


def _validate_mount_ownership(uid: object, gid: object, *, kind: str) -> None:
    """Validate a mount's optional numeric ownership, each field independently."""
    if uid is not None:
        validate_int(uid, field=f"{kind} uid", min_value=0, max_value=MAX_UID_GID)
    if gid is not None:
        validate_int(gid, field=f"{kind} gid", min_value=0, max_value=MAX_UID_GID)


@dataclass(frozen=True, slots=True)
class CacheMount:
    """A BuildKit ``--mount=type=cache`` attached to a ``RUN`` layer.

    ``target`` is the absolute container directory the persistent cache mounts
    at. ``sharing`` sets BuildKit's cache sharing mode, and ``id`` selects the
    persistent volume when several mounts should share one cache. ``uid``,
    ``gid``, and ``mode`` override the mount's ownership and permissions; by
    default it is owned by the active non-root build user when that user's
    numeric identity is known, matching the built-in package-manager caches.

    Cache mounts are a BuildKit feature, so they are omitted from portable
    (``buildkit=False``) output instead of failing the render.
    """

    target: str
    _: KW_ONLY
    sharing: CacheSharing = "locked"
    id: str | None = None
    uid: int | None = None
    gid: int | None = None
    mode: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "target", validate_mount_target(self.target, field="cache mount target")
        )
        if self.sharing not in _CACHE_SHARING_MODES:
            valid = ", ".join(repr(option) for option in _CACHE_SHARING_MODES)
            raise SpecValidationError(
                f"cache mount sharing must be one of {valid} — got {self.sharing!r}"
            )
        if self.id is not None:
            validate_cache_mount_id(self.id, field="cache mount id")
        _validate_mount_ownership(self.uid, self.gid, kind="cache mount")
        if self.mode is not None:
            object.__setattr__(
                self, "mode", validate_octal_mode(self.mode, field="cache mount mode")
            )


@dataclass(frozen=True, slots=True)
class SecretMount:
    """A BuildKit ``--mount=type=secret`` attached to a ``RUN`` layer.

    ``id`` names the secret the caller passes to the builder with ``docker
    buildx build --secret id=<id>,src=<file>`` (or ``buildah build --secret
    ...``); it is mounted at ``/run/secrets/<id>`` unless ``target`` overrides
    the path. ``required`` fails the build when the secret is not supplied, and
    ``mode``/``uid``/``gid`` override the mount's permissions and ownership.

    Secret mounts are BuildKit-only: rendering portable (``buildkit=False``)
    output raises ``ValueError`` because that build has no way to pass the
    secret. ``ImageSpec.build()`` also raises ``ValueError`` because it does not
    forward build secrets; render with ``to_dockerfile()`` and build externally
    with ``--secret``.
    """

    id: str
    _: KW_ONLY
    target: str | None = None
    required: bool = False
    mode: str | None = None
    uid: int | None = None
    gid: int | None = None

    def __post_init__(self) -> None:
        validate_secret_mount_id(self.id, field="secret mount id")
        if self.target is not None:
            object.__setattr__(
                self, "target", validate_mount_target(self.target, field="secret mount target")
            )
        validate_bool(self.required, field="secret mount required")
        _validate_mount_ownership(self.uid, self.gid, kind="secret mount")
        if self.mode is not None:
            object.__setattr__(
                self, "mode", validate_octal_mode(self.mode, field="secret mount mode")
            )


class _StageHandle:
    """Nominal base for a build-stage reference, subclassed by ``StageSpec``.

    ``layers`` owns bind mount validation but must not import ``spec`` at
    runtime, so a mount checks this base and the model supplies the concrete
    stage type that carries the stage body.
    """

    name: str


@dataclass(frozen=True, slots=True)
class BindMount:
    """Expose files to one ``RUN`` with ``--mount=type=bind``.

    A bind mount makes files available to a single command without baking them
    into an image layer. Host sources are hashed when attached through
    :meth:`ImageSpec.run_commands`, :meth:`ImageSpec.run_script`,
    :meth:`ImageSpec.uv_sync`, or :meth:`ImageSpec.pnpm_install_lockfile`, and
    :meth:`ImageSpec.build` stages them into an isolated build context. A spec
    built with ``hash_copies=False`` records an empty host digest instead.

    Args:
        target: Container path where the files appear. Absolute paths and paths
            relative to the active ``WORKDIR`` are accepted, but ``/`` and paths
            containing a ``..`` segment are rejected.
        source: Required host path for a host bind. For ``from_stage`` or
            ``from_image``, an optional path inside that source: ``None``, ``.``,
            and ``/`` select its root, while every other path is canonicalized to
            an absolute path. A host source may be relative to ``context_dir`` or
            the process working directory; host ``/`` is rejected.
        from_stage: Earlier build stage to mount. Attaching the mount registers
            the stage and its transitive dependencies in the image graph.
        from_image: External image to mount. The image participates in digest
            resolution and is pinned when the owning spec enables pinning and a
            resolved digest is available.
        rw: Whether the mounted files are writable during the ``RUN``.
        content_hash: Optional pre-computed host content digest. Supplying it
            skips construction-time hashing but not build-time staging. A host
            bind on a directly constructed run layer must record a hash before
            rendering, canonical hashing, or staging.
        ignore: Glob patterns that filter entries inside a host directory source.
            Positive patterns are sorted and deduplicated; a sequence containing
            any ``!`` negation keeps its exact order because the last match wins.
        context_dir: Optional host root for a relative ``source``. The fluent run
            methods inherit the owning spec's root when this is ``None``. This is
            valid only for a host source.
        auto_hashed: Internal marker that construction hashed the host source and
            build staging must verify it again.
        src_is_dir: Internal record of whether the host source is a directory.
        src_hash: Internal per-source digest used for content-addressed staging.

    Raises:
        SpecValidationError: If source modes or host-only options are combined
            incorrectly, a path or field is invalid, or a host source has no hash
            when required. Portable (``buildkit=False``) rendering also raises
            because silently dropping a bind would change what the command reads.
        TypeError: If ``from_stage`` is not a :class:`StageSpec`, ``context_dir``
            is not a text path, or ``ignore`` has the wrong container shape.
    """

    target: str
    _: KW_ONLY
    source: str | None = None
    from_stage: StageSpec | None = None
    from_image: str | None = None
    rw: bool = False
    content_hash: str | None = None
    ignore: Sequence[str] = ()
    # Host root a relative ``source`` resolves against, normalized to an absolute
    # path. Equality keeps stage conflict detection conservative, while the
    # payload, rendered flag, staged name, and content hash never see it.
    context_dir: str | None = field(default=None, repr=False, compare=True)
    # Internal staging metadata, parallel to ``Copy``. ``auto_hashed`` marks a
    # host source whose bytes were hashed at construction time, so build staging
    # re-verifies the staged copy. ``src_is_dir`` and ``src_hash`` are recorded
    # from the same hash pass and feed canonical identity and staged naming.
    auto_hashed: bool = field(default=False, repr=False)
    src_is_dir: bool = field(default=False, repr=False)
    src_hash: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", validate_bind_mount_target(self.target))
        validate_bool(self.rw, field="bind mount rw")
        from_stage = self.from_stage
        if from_stage is not None and not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime type boundary
            from_stage, _StageHandle
        ):
            raise TypeError(
                f"bind mount from_stage must be a StageSpec, got {type(from_stage).__name__}"
            )
        if from_stage is not None and self.from_image is not None:
            raise SpecValidationError(
                "bind mount cannot set both from_stage and from_image; pick one source"
            )
        if self.from_image is not None:
            validate_image_ref(self.from_image, field="bind mount from_image")
        context_dir = validate_context_dir(self.context_dir, field="bind mount context_dir")
        object.__setattr__(self, "context_dir", context_dir)
        validate_bool(self.auto_hashed, field="bind mount auto_hashed")
        validate_bool(self.src_is_dir, field="bind mount src_is_dir")
        if self.src_hash is not None:
            validate_str(self.src_hash, field="bind mount src_hash")
        if self.content_hash is not None:
            validate_str(self.content_hash, field="bind mount content_hash")
        if self.auto_hashed and self.content_hash is None:
            raise SpecValidationError("bind mount auto_hashed requires a recorded content_hash")

        if from_stage is not None or self.from_image is not None:
            if from_stage is not None:
                validate_stage_name(from_stage.name, field="bind mount from_stage name")
            normalized_ignore = normalize_ignore_patterns(
                self.ignore, label="bind mount", field="bind mount"
            )
            self._reject_host_only_options(context_dir)
            object.__setattr__(self, "ignore", normalized_ignore)
            source = self.source
            object.__setattr__(
                self,
                "source",
                None if source is None else self._canonical_stage_source(source),
            )
            return

        source = self.source
        if source is None:
            raise SpecValidationError(
                f"BindMount({self.target!r}) requires an explicit source for a host bind "
                'mount. Pass source="<path>" (use source="." to mount the whole build '
                "context), from_stage=..., or from_image=..."
            )
        normalized_source = validate_bind_mount_source(source)
        if normalized_source == "/":
            raise SpecValidationError(
                f"Invalid bind mount source: {source!r}. Must name a path below '/'"
            )
        if context_dir is not None:
            validate_context_copy_src(
                normalized_source, field="bind mount source", context_label="bind mount"
            )
        object.__setattr__(self, "source", normalized_source)
        object.__setattr__(
            self,
            "ignore",
            normalize_ignore_patterns(self.ignore, label="bind mount", field="bind mount"),
        )

    @staticmethod
    def _canonical_stage_source(source: str) -> str | None:
        """Canonicalize a stage or image source to ``None`` or an absolute path."""
        normalized = validate_bind_mount_source(source)
        if normalized in ("/", "."):
            return None
        return f"/{normalized.lstrip('/')}"

    def _reject_host_only_options(self, context_dir: str | None) -> None:
        """Reject options that describe host content on a stage or image source."""
        if self.content_hash is not None:
            raise SpecValidationError(
                "bind mount content_hash is only valid for a host source; a from_stage or "
                "from_image mount reads content the builder already has"
            )
        if self.ignore:
            raise SpecValidationError(
                "bind mount ignore is only valid for a host source; a from_stage or "
                "from_image mount reads content the builder already has"
            )
        if context_dir is not None:
            raise SpecValidationError(
                "bind mount context_dir is only valid for a host source; a from_stage or "
                "from_image mount resolves inside the builder"
            )
        if self.auto_hashed or self.src_is_dir or self.src_hash is not None:
            raise SpecValidationError("bind mount staging metadata is only valid for a host source")

    @property
    def canonical_source(self) -> str | None:
        """Source with host parents removed, for hashing and canonical rendering.

        An auto-hashed host directory canonicalizes to ``.`` and a host file
        keeps its basename. An explicit ``content_hash=`` host source is never
        statted, so it canonicalises as a file (reducing to its basename). Stage
        and image sources are already relative to their own root and stay as
        recorded.
        """
        if self.from_stage is not None or self.from_image is not None:
            return self.source
        if self.source is None:
            return None
        return canonical_copy_src(self.source, is_dir=self.src_is_dir, is_glob=False)

    def require_content_hash(self) -> str:
        """Return the recorded host content hash, failing closed when absent or non-host."""
        if self.from_stage is not None or self.from_image is not None:
            raise SpecValidationError(
                f"BindMount({self.target!r}) with from_stage or from_image has no host content "
                "hash."
            )
        if self.content_hash is None:
            raise SpecValidationError(
                f"BindMount({self.target!r}) with a host source has no recorded content "
                "hash. Attach it with ImageSpec.run_commands(mounts=[...]), "
                "ImageSpec.run_script(mounts=[...]), ImageSpec.uv_sync(mounts=[...]), "
                "or ImageSpec.pnpm_install_lockfile(mounts=[...]) so the owning spec "
                "records its content hash, or pass content_hash= explicitly."
            )
        return self.content_hash


type RunMount = CacheMount | SecretMount | BindMount


def _validate_run_mounts(mounts: object, *, field: str) -> None:
    """Require the mount tuple shape every ``RUN`` layer shares."""
    validate_tuple(mounts, field=field)
    for index, mount in enumerate(cast(tuple[object, ...], mounts)):
        if not isinstance(mount, CacheMount | SecretMount | BindMount):
            raise TypeError(
                f"{field}[{index}] must be a CacheMount, SecretMount, or BindMount, "
                f"got {type(mount).__name__}"
            )


def _leading_run_option_tokens(command: str) -> Iterator[str]:
    """Yield the Dockerfile ``RUN`` option tokens at the start of ``command``.

    A Dockerfile renders ``RUN --flag[=value] ... <shell command>``, so the
    builder reads whitespace-separated ``--`` tokens until the first token that
    is not an option. Parsing stops there, which keeps an ordinary command's
    ``--mount`` argument (``echo --mount=foo``) as command data rather than an
    option.
    """
    for token in command.split():
        if not token.startswith("--"):
            return
        yield token


def _reject_raw_run_mount_flags(commands: tuple[str, ...]) -> None:
    """Reject ``--mount`` flags written into a ``RUN`` layer's option prefix.

    A raw flag reaches the builder without typed mount validation, digest
    pinning, inherited user ownership, and host build-context staging, so the
    only supported spelling is the typed ``mounts=`` argument.
    """
    for index, command in enumerate(commands):
        for option in _leading_run_option_tokens(command):
            if option == "--mount" or option.startswith("--mount="):
                raise SpecValidationError(
                    f"run_commands command {index} passes the raw Dockerfile flag "
                    f"{option!r}. Pass mounts=[CacheMount(...), SecretMount(...), "
                    "BindMount(...)] instead: a raw flag skips mount validation, user "
                    "ownership, digest pinning, and host build-context staging."
                )


@dataclass(frozen=True)
class RunCommands(Layer):
    """Chain commands into one ``RUN``, optionally with BuildKit mounts.

    Args:
        commands: Non-empty tuple of command strings, chained with ``&&`` in
            caller order. A command may not carry a raw ``--mount`` or
            ``--mount=...`` option in its leading Dockerfile ``RUN`` option
            region; pass mounts through ``mounts=`` so they are validated and
            staged, with host sources hashed by default.
        mounts: Tuple of :class:`CacheMount`, :class:`SecretMount`, or
            :class:`BindMount` values. Caller order is preserved because builders
            parse mount flags from left to right and overlapping targets are
            order-sensitive.

    Raises:
        SpecValidationError: If a command is not a non-blank string, a command
            carries a raw ``--mount`` option, or a mount contains an invalid
            field.
        TypeError: If ``commands`` or ``mounts`` is not a tuple, or a mount is not
            one of the supported mount types.
    """

    commands: tuple[str, ...]
    mounts: tuple[RunMount, ...] = ()

    def __post_init__(self) -> None:
        validate_tuple(self.commands, field="run_commands commands")
        if not self.commands:
            raise SpecValidationError("run_commands requires at least one command")
        validated: list[str] = []
        for index, raw_command in enumerate(cast(tuple[object, ...], self.commands)):
            command = validate_directive_value(raw_command, field=f"run_commands command {index}")
            if not command.strip():
                raise SpecValidationError(f"run_commands command {index} cannot be blank")
            validated.append(command)
        object.__setattr__(self, "commands", tuple(validated))
        _reject_raw_run_mount_flags(self.commands)
        _validate_run_mounts(self.mounts, field="run_commands mounts")


@dataclass(frozen=True)
class RunScript(Layer):
    """Run a multiline script as one ``RUN`` layer, optionally with BuildKit mounts.

    Args:
        script: Script body, stored verbatim except for an ensured trailing
            newline. BuildKit renders it as a heredoc; portable rendering passes
            it to the active shell.
        shell: Optional interpreter argv that reads the script from stdin. ``None``
            uses the active ``SHELL``.
        mounts: Tuple of :class:`CacheMount`, :class:`SecretMount`, or
            :class:`BindMount` values, rendered in caller order as in
            :class:`RunCommands`.

    Raises:
        SpecValidationError: If the script is blank or unsafe to render, the shell
            argv is invalid, or a mount contains an invalid field.
        TypeError: If ``mounts`` is not a tuple, a mount is not one of the
            supported mount types, or ``shell`` has an unsupported container shape.
    """

    script: str
    shell: tuple[str, ...] | None = None
    mounts: tuple[RunMount, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "script", validate_script(self.script))
        object.__setattr__(self, "shell", validate_run_script_shell(self.shell))
        _validate_run_mounts(self.mounts, field="run_script mounts")


@dataclass(frozen=True)
class UvSync(Layer):
    """Install the project's locked dependencies with ``uv sync``.

    ``uv sync`` reads ``pyproject.toml`` and ``uv.lock`` from the active
    ``WORKDIR``, so copy them into the image first and run this layer from that
    directory. The command renders as one exec-form ``RUN``, so an active
    ``SHELL`` layer cannot change how its argv is interpreted.

    ``uv`` itself is never bootstrapped here. Take it from the base image,
    ``add_python()``, ``copy_from_image("ghcr.io/astral-sh/uv:...", "/uv", "/bin/uv")``,
    or ``BindMount(..., from_image="ghcr.io/astral-sh/uv:...")``. Official
    ``python:*-slim`` images ship no ``uv`` binary and let uv download its own
    interpreter, so pair this layer with ``.env({"UV_PYTHON_DOWNLOADS": "never"})``
    when the build must resolve nothing but the lockfile.

    With BuildKit and a statically known home directory, the layer mounts
    ``$HOME/.cache/uv`` as a cache and syncs with ``--link-mode=copy`` and an
    explicit ``--cache-dir`` pointing at that mount, so image-level
    ``UV_CACHE_DIR`` or ``XDG_CACHE_HOME`` settings cannot redirect uv into an
    image layer. Without a place to cache (portable rendering, an unknown
    non-root user, or ``create_home=False``), it passes ``--no-cache`` instead.

    ``no_cache=True`` opts out of that cache even when a mount is available.
    In a two-stage non-editable build (``no_editable=True``), uv keys cached
    wheels for a local directory package on manifest and cache-key inputs
    rather than every source file (for example, a flat-layout package whose
    ``pyproject.toml`` did not change), so a cached second sync can reinstall a
    stale wheel instead of rebuilding from newly copied source. Bypassing the
    cache forces a fresh build from the copied source. It is not a general
    ``--reinstall``: dependencies already installed in the target ``.venv`` are
    kept, while every build step for the local package runs again instead of
    reusing cached artifacts. That includes build-backend setup: unless uv
    bundles the backend, each build may need to download it again. Unlike
    ``ImageSpec.build(no_cache=True)``, this option changes the layer's content
    hash and tag (even when portable or unknown-home rendering already emits
    ``--no-cache``) without invalidating Docker's layer cache.

    In a uv workspace, ``uv sync`` installs the root project by default, and a
    virtual workspace root (one with no project of its own) installs every
    member. ``package`` narrows that install set to the named members
    (``--package``) and ``all_packages`` requests every workspace package
    explicitly (``--all-packages``). Both are independent of
    ``no_install_workspace`` and ``no_install_project``, so a two-stage
    non-editable workspace build can install the selected members' dependencies
    first and then their wheels.

    Args:
        locked: Require ``uv.lock`` to be up to date (``--locked``). ``None``
            (the default) keeps that check whenever ``frozen`` is off, matching
            the fail-closed CI default; ``False`` passes ``--no-locked`` and
            ``--no-frozen`` so uv can update the lockfile even when the image
            sets ``UV_LOCKED`` or ``UV_FROZEN``.
        frozen: Install the lockfile exactly as written (``--frozen``) without
            checking whether it is up to date. This implies ``locked=False`` and
            conflicts with ``locked=True``.
        no_dev: Skip the project's development dependency group (``--no-dev``).
        no_install_project: Install dependencies without the project itself
            (``--no-install-project``).
        no_install_workspace: Skip workspace members (``--no-install-workspace``).
        no_editable: Install workspace packages without editable installs
            (``--no-editable``).
        no_cache: Bypass uv's persistent cache for this sync (``--no-cache``)
            and omit the derived ``$HOME/.cache/uv`` cache mount, so a
            non-editable local package whose source changed is rebuilt instead
            of reinstalled from a stale cached wheel. Keeps dependencies already
            present in the target ``.venv``; it is not a ``--reinstall``.
            Conflicts with a ``CacheMount`` on the active user's uv cache
            directory (``$HOME/.cache/uv``).
        compile_bytecode: Compile Python files to bytecode while syncing
            (``--compile-bytecode``).
        active: Sync into the active virtual environment (``--active``) instead
            of ``.venv``, for example ``add_python()``'s ``/opt/venv``. Never
            implied: without it uv manages the project's own ``.venv``.
        group: Dependency groups to install in addition to the default groups
            (``--group``). Order and duplicates never change the argv or hash.
        only_group: Install only these dependency groups (``--only-group``).
            Conflicts with ``group``.
        no_group: Dependency groups to leave out (``--no-group``).
        extra: Extras of the project to install (``--extra``).
        all_extras: Install every extra the project declares (``--all-extras``).
            Conflicts with ``extra``.
        package: Workspace members to sync for (``--package``), given by each
            member's declared ``[project] name`` (not its directory path). Exact
            name spellings are preserved without PEP 503 folding and remain
            hash-significant, then sorted and deduplicated so order and
            duplicates never change the argv or hash. Conflicts with
            ``all_packages``.
        all_packages: Sync every package in the workspace (``--all-packages``).
            Conflicts with a non-empty ``package``; an empty ``package`` stays
            valid alongside it.
        mounts: Tuple of :class:`CacheMount`, :class:`SecretMount`, or
            :class:`BindMount` values, rendered in caller order. Host bind
            sources are hashed when attached unless the owning spec sets
            ``hash_copies=False``, and staged into the build context by
            :meth:`ImageSpec.build`.

    Raises:
        SpecValidationError: If a flag is not a bool, a group, extra, or
            workspace package name is invalid, a uv conflict is requested
            (``locked`` with ``frozen``, ``group`` with ``only_group``,
            ``extra`` with ``all_extras``, or ``package`` with
            ``all_packages``), or a mount field is invalid.
            Portable (``buildkit=False``) rendering also raises for a bind or
            secret mount because it cannot express one, and rendering raises
            when ``no_cache=True`` meets a ``CacheMount`` on the active user's
            uv cache directory.
        TypeError: If a group, extra, workspace package, or ``mounts`` value
            has the wrong container shape, or a mount is not one of the
            supported types.
    """

    _: KW_ONLY
    locked: bool | None = None
    frozen: bool = False
    no_dev: bool = False
    no_install_project: bool = False
    no_install_workspace: bool = False
    no_editable: bool = False
    no_cache: bool = False
    compile_bytecode: bool = False
    active: bool = False
    # Stored as sorted, deduplicated tuples: uv treats groups, extras, and
    # workspace package selections as sets, so equivalent inputs share an argv and hash.
    group: tuple[str, ...] = ()
    only_group: tuple[str, ...] = ()
    no_group: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    all_extras: bool = False
    package: tuple[str, ...] = ()
    all_packages: bool = False
    mounts: tuple[RunMount, ...] = ()

    def __post_init__(self) -> None:
        if self.locked is not None:
            validate_bool(self.locked, field="uv_sync locked")
        validate_bool(self.frozen, field="uv_sync frozen")
        validate_bool(self.no_dev, field="uv_sync no_dev")
        validate_bool(self.no_install_project, field="uv_sync no_install_project")
        validate_bool(self.no_install_workspace, field="uv_sync no_install_workspace")
        validate_bool(self.no_editable, field="uv_sync no_editable")
        validate_bool(self.no_cache, field="uv_sync no_cache")
        validate_bool(self.compile_bytecode, field="uv_sync compile_bytecode")
        validate_bool(self.active, field="uv_sync active")
        validate_bool(self.all_extras, field="uv_sync all_extras")
        validate_bool(self.all_packages, field="uv_sync all_packages")
        if self.locked is True and self.frozen:
            raise SpecValidationError(
                "uv_sync(locked=True, frozen=True) is a uv conflict: --locked requires an "
                "up-to-date uv.lock while --frozen uses the lockfile as written without "
                "checking it. Pass only one of locked= or frozen=."
            )
        # Canonicalize once here so the layer's state never carries the tri-state
        # input, and frozen=True derives the same locked value a caller would.
        object.__setattr__(
            self, "locked", (not self.frozen) if self.locked is None else self.locked
        )
        object.__setattr__(self, "group", validate_python_names(self.group, field="uv_sync group"))
        object.__setattr__(
            self, "only_group", validate_python_names(self.only_group, field="uv_sync only_group")
        )
        object.__setattr__(
            self, "no_group", validate_python_names(self.no_group, field="uv_sync no_group")
        )
        object.__setattr__(self, "extra", validate_python_names(self.extra, field="uv_sync extra"))
        object.__setattr__(
            self, "package", validate_python_names(self.package, field="uv_sync package")
        )
        if self.group and self.only_group:
            raise SpecValidationError(
                "uv_sync(group=..., only_group=...) is a uv conflict: --only-group installs "
                "only the named groups, so it cannot be combined with additional --group "
                "values. Pass one of group= or only_group=."
            )
        if self.extra and self.all_extras:
            raise SpecValidationError(
                "uv_sync(extra=..., all_extras=True) is a uv conflict: --all-extras already "
                "selects every extra. Pass one of extra= or all_extras=."
            )
        if self.package and self.all_packages:
            raise SpecValidationError(
                "uv_sync(package=..., all_packages=True) is a uv conflict: "
                "--all-packages already selects every workspace package. Pass one of "
                "package= or all_packages=."
            )
        _validate_run_mounts(self.mounts, field="uv_sync mounts")


@dataclass(frozen=True)
class PnpmInstallLockfile(Layer):
    """Install a project's locked dependencies with ``pnpm install``.

    ``pnpm install`` reads ``package.json`` and ``pnpm-lock.yaml`` from the active
    ``WORKDIR``, so copy both into the image first and set the workdir to that
    directory. The command renders as one exec-form ``RUN``, so an active
    ``SHELL`` layer cannot change how its argv is interpreted. Run
    :class:`PnpmSetup` first when the image does not already provide ``pnpm``.

    With BuildKit and a statically known home directory, the layer mounts
    ``$HOME/.local/share/pnpm/store`` as a cache and names it with an explicit
    ``--store-dir`` alongside ``--config.enable-global-virtual-store=false``: a
    preceding ``ENV PNPM_HOME`` (``/opt/pnpm`` as root) would otherwise move the
    store back into an image layer, and a workspace
    ``enableGlobalVirtualStore: true`` setting on pnpm >= 11 would otherwise
    leave ``node_modules`` symlinks pointing into the unmounted cache mount.
    Without a usable cache mount (portable rendering, an unknown non-root user,
    or ``create_home=False`` without a home) pnpm keeps its own default store
    location. A caller ``CacheMount`` on that same directory replaces the
    derived mount, so its ``id``, ``sharing``, and ownership win without a
    duplicate target. An absolute caller bind or secret mount on either cache
    directory likewise suppresses the derived cache mount.

    pnpm's registry metadata cache is mounted beside the store so cold metadata
    lookups stay out of the image layer and are reused across builds. It lives
    at ``$XDG_CACHE_HOME/pnpm`` when a preceding ``ENV XDG_CACHE_HOME`` declared
    in the spec or an ancestor stage is a literal absolute path, and at
    ``$HOME/.cache/pnpm`` otherwise; ``PNPM_HOME`` never moves it. An expanded
    or otherwise unsafe ``XDG_CACHE_HOME`` omits the metadata mount instead of
    guessing. A caller mount already occupying that directory, or a store
    mounted on it, suppresses the derived mount. A non-root install prepares
    every mounted cache's parent inside its home with one deduplicated
    ``mkdir -p``. A base-image ``ENV XDG_CACHE_HOME``, as well as a custom
    ``cacheDir`` from ``.npmrc`` or ``PNPM_CONFIG_CACHE_DIR`` resolved by pnpm
    at runtime, stays outside what the layer can mount statically (pass
    ``mounts=[CacheMount(...)]`` or declare ``.env({"XDG_CACHE_HOME": ...})``).

    ``store_dir`` names the store explicitly instead of deriving it from the
    active user's home. It becomes both the cache mount target and the
    ``--store-dir`` argument, so a later
    ``run_commands("pnpm --store-dir=...", mounts=[CacheMount(...)])`` layer
    shares one store without ``ERR_PNPM_UNEXPECTED_STORE``. The cache mount is
    still rendered when the home is unknown but the user's numeric identity is
    known (``create_home=False``, numeric ``switch_user("1000:1000")``), an
    unknown-uid non-root user keeps only the argument, and the argument is
    always passed so the store stays in sync with
    ``node_modules/.modules.yaml``. Whenever the store is mounted,
    ``--config.enable-global-virtual-store=false`` is passed too. A caller
    ``CacheMount`` on the same target replaces the derived mount.

    Args:
        frozen_lockfile: Install the lockfile exactly as written
            (``--frozen-lockfile``). When ``False`` the layer passes an explicit
            ``--no-frozen-lockfile``, so an image that sets ``CI=true`` cannot
            silently turn the install back into a frozen one.
        prod: Skip devDependencies (``--prod``).
        offline: Install only from the store and the local cache (``--offline``).
        ignore_scripts: Do not run package lifecycle scripts
            (``--ignore-scripts``).
        store_dir: Absolute container path for the pnpm store, such as
            ``"/pnpm/store"``. ``None`` keeps the home-derived store. The path
            is canonicalized, and a non-root install creates the parent
            directories of the cache mounts it renders, when those parents lie
            inside the active user's home, in one deduplicated ``mkdir -p``.
        mounts: Tuple of :class:`CacheMount`, :class:`SecretMount`, or
            :class:`BindMount` values, rendered in caller order. Host bind
            sources are hashed when attached unless the owning spec sets
            ``hash_copies=False``, and staged into the build context by
            :meth:`ImageSpec.build`.

    Raises:
        SpecValidationError: If a flag is not a bool, ``store_dir`` is not an
            absolute path below ``/`` without ``..`` segments, or a mount field
            is invalid. Portable (``buildkit=False``) rendering also raises for
            a bind or secret mount because it cannot express one.
        TypeError: If ``mounts`` is not a tuple, or a mount is not one of the
            supported mount types.
    """

    _: KW_ONLY
    frozen_lockfile: bool = True
    prod: bool = False
    offline: bool = False
    ignore_scripts: bool = False
    store_dir: str | None = None
    mounts: tuple[RunMount, ...] = ()

    def __post_init__(self) -> None:
        validate_bool(self.frozen_lockfile, field="pnpm_install_lockfile frozen_lockfile")
        validate_bool(self.prod, field="pnpm_install_lockfile prod")
        validate_bool(self.offline, field="pnpm_install_lockfile offline")
        validate_bool(self.ignore_scripts, field="pnpm_install_lockfile ignore_scripts")
        if self.store_dir is not None:
            object.__setattr__(
                self,
                "store_dir",
                validate_mount_target(self.store_dir, field="pnpm_install_lockfile store_dir"),
            )
        _validate_run_mounts(self.mounts, field="pnpm_install_lockfile mounts")


@dataclass(frozen=True)
class Workdir(Layer):
    path: str

    def __post_init__(self) -> None:
        validate_fs_path(self.path, field="workdir path")


@dataclass(frozen=True)
class Chown(Layer):
    path: str
    uid: int | None = None
    gid: int | None = None

    def __post_init__(self) -> None:
        validate_fs_path(self.path, field="chown path")
        if (self.uid is None) != (self.gid is None):
            raise SpecValidationError(
                f'chown("{self.path}"): uid and gid must both be specified or both omitted'
            )
        if self.uid is not None:
            validate_int(self.uid, field="chown uid", min_value=0, max_value=MAX_UID_GID)
        if self.gid is not None:
            validate_int(self.gid, field="chown gid", min_value=0, max_value=MAX_UID_GID)


# How ``.user()`` reacts when the base image already occupies the requested
# uid/gid. ``error`` keeps the fail-closed default; ``reuse`` opts into the
# pure-POSIX preflight that reuses (or completes) the existing account.
type UserConflictPolicy = Literal["error", "reuse"]
_USER_CONFLICT_POLICIES: Final[tuple[str, ...]] = get_args(UserConflictPolicy.__value__)

# How ``.user()`` spells the emitted ``USER`` directive: the numeric ``uid:gid``
# by default, an explicit ``"numeric"`` spelling of that default, or the named
# account with ``"name"``.
type UserSwitch = bool | Literal["numeric", "name"]


@dataclass(frozen=True)
class User(Layer):
    """Create a non-root account and switch to it (or defer with ``switch=False``).

    ``create_home``, ``home``, and ``shell`` express hardened runtime accounts:
    no home directory, a service directory (``/var/lib/app``), or a login shell
    that cannot start an interactive session. The default ``create_home=True,
    home=None, shell=None`` keeps the distro's conventional account creation.
    With ``switch=False`` the account is registered for later ``switch_user()``
    lookups (by numeric ``uid:gid`` for reuse) while the previous user stays active.
    ``system=True`` creates a system account (``useradd -r``/``adduser -S``) with
    the caller's numeric ids used verbatim. ``on_conflict="reuse"`` accepts a
    uid/gid the base image already occupies and reuses that account instead of
    failing closed.

    ``switch`` selects the ``USER`` spelling: ``True`` (and the canonical
    ``"numeric"`` alias) emits ``USER <uid>:<gid>``, ``"name"`` emits
    ``USER <name>``, and ``False`` emits no directive. The numeric uid and gid
    still drive mount ownership, home resolution, and ``BuiltImage`` metadata in
    every mode.
    """

    uid: int
    gid: int
    name: str
    alpine: bool = False
    create_home: bool = True
    home: str | None = None
    shell: str | None = None
    switch: UserSwitch = True
    _: KW_ONLY
    system: bool = False
    on_conflict: UserConflictPolicy = "error"

    def __post_init__(self) -> None:
        validate_int(self.uid, field="user uid", min_value=0, max_value=MAX_UID_GID)
        validate_int(self.gid, field="user gid", min_value=0, max_value=MAX_UID_GID)
        validate_name(self.name, field="user name")
        validate_bool(self.alpine, field="user alpine")
        validate_bool(self.create_home, field="user create_home")
        # ``"numeric"`` is an alias for the default; canonicalizing it here means
        # equality, comments, rendering, and content hashes cannot tell the two
        # apart. Matching ``bool()`` first keeps integers such as ``1`` from being
        # accepted through ``1 == True``, and the default arm is the runtime type
        # boundary for values the annotation does not cover.
        match self.switch:
            case bool():
                pass
            case "numeric":
                object.__setattr__(self, "switch", True)
            case "name":
                pass
            case _:
                raise SpecValidationError(
                    "user switch must be a bool, 'numeric', or 'name', got "
                    f"{type(self.switch).__name__}: {self.switch!r}"
                )
        validate_bool(self.system, field="user system")
        if self.on_conflict not in _USER_CONFLICT_POLICIES:
            valid = ", ".join(repr(policy) for policy in _USER_CONFLICT_POLICIES)
            raise SpecValidationError(
                f"user on_conflict must be one of {valid} — got {self.on_conflict!r}"
            )
        if self.switch == "name":
            if self.on_conflict == "reuse":
                raise SpecValidationError(
                    'user(..., switch="name") cannot be combined with on_conflict="reuse": '
                    "the reused account may carry a different name, so USER would not match "
                    'it. Create the account with switch="name", or activate the reused '
                    'account by numeric id with .switch_user("uid:gid").'
                )
            if self.name.isdigit():
                raise SpecValidationError(
                    f"user name {self.name!r} is all digits, which Docker parses as a uid in a "
                    'USER directive rather than a username. Pass switch="numeric" (or the '
                    "default True) to emit USER uid:gid, or choose a name that is not all digits."
                )
        if self.home is not None:
            validate_abs_fs_path(self.home, field="user home")
            if self.create_home and posixpath.normpath(self.home).lstrip("/") == "":
                raise SpecValidationError(
                    f"Invalid user home: {self.home!r} cannot be used with create_home=True. "
                    "Pass create_home=False or a subdirectory path such as '/var/lib/app'."
                )
        if self.shell is not None:
            validate_abs_fs_path(self.shell, field="user shell")

    @property
    def effective_home(self) -> str:
        """The home used for account creation and direct-reuse ``ENV HOME``."""
        return self.home if self.home is not None else f"/home/{self.name}"

    @property
    def user_directive(self) -> str | None:
        """The argument after ``USER`` for this account, or ``None`` when deferred.

        Single source of truth for the three user renderers and for restoring the
        active user after a ``.chown()`` root sandwich (including across stages).
        """
        if self.switch is False:
            return None
        if self.switch == "name":
            return self.name
        return f"{self.uid}:{self.gid}"


@dataclass(frozen=True)
class SwitchUser(Layer):
    user: str
    home: str | None = None

    def __post_init__(self) -> None:
        validate_user_spec(self.user, field="switch_user user")
        if self.home is not None:
            validate_abs_fs_path(self.home, field="switch_user home")
            if is_root_user_part(self.user):
                raise SpecValidationError(
                    f"switch_user({self.user!r}, home={self.home!r}): a home directory is "
                    "meaningless for root, whose runtime $HOME is /root"
                )


@dataclass(frozen=True)
class Entrypoint(Layer):
    commands: tuple[str, ...] | None

    def __post_init__(self) -> None:
        if self.commands is not None:
            _validate_command_sequence(self.commands, field="entrypoint commands")


@dataclass(frozen=True)
class Expose(Layer):
    ports: tuple[int, ...]

    def __post_init__(self) -> None:
        validate_tuple(self.ports, field="expose ports")
        if not self.ports:
            raise SpecValidationError("expose requires at least one port")
        for port in cast(tuple[object, ...], self.ports):
            validate_int(port, field="expose port", min_value=1, max_value=65535)


@dataclass(frozen=True)
class Cmd(Layer):
    commands: tuple[str, ...] | None

    def __post_init__(self) -> None:
        if self.commands is not None:
            _validate_command_sequence(self.commands, field="cmd commands")


@dataclass(frozen=True)
class Volume(Layer):
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        validate_tuple(self.paths, field="volume paths")
        if not self.paths:
            raise SpecValidationError("volume requires at least one path")
        for path in cast(tuple[object, ...], self.paths):
            validate_volume_path(path, field="volume path")


@dataclass(frozen=True)
class Stopsignal(Layer):
    """Set the signal the runtime sends to stop the container (``STOPSIGNAL``).

    ``signal`` is stored in canonical form: a numeric signal (``"9"``) or a
    ``SIG``-prefixed Linux signal name (``"SIGTERM"``). Construction rejects a
    boolean, an out-of-range number, an unknown name, and any value that would
    break out of the directive.
    """

    signal: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "signal", validate_stopsignal(self.signal))


@dataclass(frozen=True)
class Shell(Layer):
    """Override the shell for later shell-form instructions (``SHELL``).

    ``commands`` is the interpreter argv, rendered as a JSON exec-form array. It
    applies to every later shell-form ``RUN``, ``CMD``, and ``ENTRYPOINT``; the
    built-in POSIX layers insulate themselves by running under ``/bin/sh``.
    """

    commands: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "commands", validate_shell_commands(self.commands))


@dataclass(frozen=True)
class Healthcheck(Layer):
    cmd: str | tuple[str, ...] | None
    interval: str | None = None
    timeout: str | None = None
    start_period: str | None = None
    start_interval: str | None = None
    retries: int | None = None

    def __post_init__(self) -> None:
        if self.cmd is None:
            if any(
                opt is not None
                for opt in (
                    self.interval,
                    self.timeout,
                    self.start_period,
                    self.start_interval,
                    self.retries,
                )
            ):
                raise SpecValidationError("healthcheck(None) does not accept timing/retry options")
            return
        if isinstance(self.cmd, str):
            if not self.cmd.strip():
                raise SpecValidationError("healthcheck command cannot be empty")
            object.__setattr__(
                self, "cmd", validate_directive_value(self.cmd, field="healthcheck cmd")
            )
        else:
            _validate_command_sequence(self.cmd, field="healthcheck command")
            if not self.cmd:
                raise SpecValidationError("healthcheck command sequence cannot be empty")
        for kw_name, duration in (
            ("interval", self.interval),
            ("timeout", self.timeout),
            ("start_period", self.start_period),
            ("start_interval", self.start_interval),
        ):
            if duration is not None:
                validate_duration(duration, field=f"healthcheck {kw_name}")
        if self.retries is not None:
            validate_int(self.retries, field="healthcheck retries", min_value=1)


@dataclass(frozen=True)
class Copy(Layer):
    """Copy local sources into the image.

    :meth:`ImageSpec.copy` hashes sources unless ``content_hash`` is supplied or
    the owning spec sets ``hash_copies=False``.

    Every field is validated at construction, so an invalid source, destination,
    chown, chmod, ignore pattern, context directory, or boolean flag raises before
    any filesystem access. ``chmod`` is canonicalized to four octal digits.
    ``content_hash`` stays opaque to this layer: any ``str`` (including ``""``)
    is accepted because a caller-supplied digest need not be an OCI digest.

    ``parents=True`` renders ``COPY --parents`` so each source keeps its relative
    parent directories under ``dest``, which therefore must end in ``/`` even for
    one source. Every source must name something below the context root under one
    literal relative spelling: an absolute path, a ``..`` segment, an internal or
    trailing ``.`` segment, and the context root itself are rejected. A leading
    ``./`` stays valid. The flag requires BuildKit: an omitted ``syntax=``
    argument promotes the directive to ``docker/dockerfile:1.20``, while
    ``buildkit=False`` rejects the layer.

    :meth:`ImageSpec.copy` expands auto-hashed ``parents=True`` glob sources into
    ``src`` before constructing this layer and, when at least one source expands,
    records the original source tuple in ``source_patterns``. That tuple is
    revalidation provenance rather than identity: it is excluded from the canonical
    payload while equality keeps it.
    """

    src: str | tuple[str, ...]
    dest: str
    content_hash: str = ""
    chown: str | None = None
    ignore: tuple[str, ...] = ()
    # ``auto_hashed`` and ``src_is_dir`` affect ``canonical_src``, so they must
    # participate in equality (stage deduplication uses spec equality to detect
    # name conflicts). ``src_hashes`` is staging-only per-source digest metadata.
    auto_hashed: bool = field(default=False, repr=False)
    # Directory kind per source, recorded by construction-time hashing. Empty for
    # sources given an explicit ``content_hash=``, which are never statted.
    src_is_dir: tuple[bool, ...] = field(default=(), repr=False)
    # Per-source sha256 hex digests, recorded by construction-time hashing so
    # staging addresses each source by content without extra I/O. Empty for
    # explicit-hash layers.
    src_hashes: tuple[str, ...] = field(default=(), repr=False)
    chmod: str | None = None
    # Host root every ``src`` resolves against, normalized to an absolute path.
    # Equality keeps stage-conflict detection conservative (two stages copying the
    # same relative source from different roots are a real conflict), while the
    # payload, Dockerfile, staged name, and content hash never see it, so identical
    # trees relocated to another root stay relocation-invariant.
    context_dir: str | None = field(default=None, repr=False, compare=True)
    # ``COPY --parents`` keeps each source's relative parent directories, so the
    # relative path joins image identity, rendering, and build-context staging.
    parents: bool = field(default=False, kw_only=True)
    # Original source spellings for a layer where at least one glob expanded into
    # ``src``, kept verbatim so a later build can prove the matched set is unchanged.
    # This is provenance rather than identity: it never reaches the canonical
    # payload, while equality keeps it so two stages cannot compare equal with
    # different provenance.
    source_patterns: tuple[str, ...] = field(default=(), repr=False, kw_only=True)

    def __post_init__(self) -> None:
        context_dir = validate_context_dir(self.context_dir, field="copy context_dir")
        object.__setattr__(self, "context_dir", context_dir)
        # Before field validation: every later rule branches on this flag.
        validate_bool(self.parents, field="copy parents")
        object.__setattr__(
            self,
            "chmod",
            _validate_copy_fields(
                self, prefix="copy", context_dir=context_dir, parents=self.parents
            ),
        )
        validate_str(self.content_hash, field="copy content_hash")
        validate_tuple(self.ignore, field="copy ignore")
        for index, pattern in enumerate(self.ignore):
            compile_glob_pattern(validate_str(pattern, field=f"copy ignore[{index}]"))
        validate_bool(self.auto_hashed, field="copy auto_hashed")
        validate_tuple(self.src_is_dir, field="copy src_is_dir")
        for index, is_dir in enumerate(self.src_is_dir):
            validate_bool(is_dir, field=f"copy src_is_dir[{index}]")
        if self.src_is_dir and len(self.src_is_dir) != len(self.src_paths):
            raise SpecValidationError(
                f"copy src_is_dir must be empty or carry one entry per source "
                f"({len(self.src_paths)}), got {len(self.src_is_dir)}"
            )
        validate_tuple(self.src_hashes, field="copy src_hashes")
        for index, src_hash in enumerate(self.src_hashes):
            validate_str(src_hash, field=f"copy src_hashes[{index}]")
        validate_tuple(self.source_patterns, field="copy source_patterns")
        for index, pattern in enumerate(self.source_patterns):
            field = f"copy source_patterns[{index}]"
            validate_parents_copy_src(validate_path(pattern, field=field), field=field)
        if self.source_patterns and not (self.auto_hashed and self.parents):
            raise SpecValidationError(
                f"copy source_patterns must be empty unless the layer is auto-hashed with "
                f"parents=True, got {len(self.source_patterns)} pattern(s)"
            )

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src

    @property
    def canonical_src(self) -> str | tuple[str, ...]:
        """Sources with host parent directories removed, for hashing and rendering.

        An explicit ``content_hash=`` source is never statted, so it canonicalises
        as a file: glob patterns stay verbatim and literal paths reduce to their
        basename. A ``parents=True`` source keeps its relative path instead,
        because ``COPY --parents`` copies that path into the image.
        """
        is_dir_flags = self.src_is_dir or (False,) * len(self.src_paths)
        names = tuple(
            canonical_copy_src(
                path, is_dir=is_dir, is_glob=not self.auto_hashed, parents=self.parents
            )
            for path, is_dir in zip(self.src_paths, is_dir_flags, strict=True)
        )
        return names[0] if isinstance(self.src, str) else names


@dataclass(frozen=True)
class NvmInstall(Layer):
    version: str

    def __post_init__(self) -> None:
        validate_version(self.version, field="nvm version")


@dataclass(frozen=True)
class NpmInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "npm_install"


@dataclass(frozen=True)
class PnpmInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "pnpm_install"
    _: KW_ONLY
    pnpm_version: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.pnpm_version is not None:
            validate_npm_version(self.pnpm_version, field=f"{self._LABEL} pnpm_version")


@dataclass(frozen=True)
class PnpmSetup(Layer):
    """Install the pnpm CLI by itself, without installing a global package.

    Use this on an image that already provides Node and npm, such as an official
    ``node:*-slim`` image or one built with :class:`NvmInstall`, when a later
    layer only needs ``pnpm`` itself, for example
    :class:`PnpmInstallLockfile`. Unlike :class:`PnpmInstall`, it does not
    require at least one package, so bootstrapping stays separate from
    installing tools. A subsequent :class:`PnpmInstall` runs its own
    ``npm install -g`` pnpm bootstrap, which replaces an earlier
    manifest-derived release unless ``pnpm_version=`` is passed to it; prefer
    :class:`PnpmInstallLockfile` for project dependencies or pass
    ``pnpm_version=`` to :class:`PnpmInstall`.

    The rendered install depends on the active user. As root, pnpm lands in the
    image's npm global prefix and ``PNPM_HOME`` points at ``/opt/pnpm``, which a
    later non-root ``USER`` can still traverse. As a non-root user, pnpm installs
    under ``{home}/.local`` through an explicit ``--prefix``, because a non-root
    account cannot write the image's root-owned global prefix. A non-root account
    whose home cannot be resolved at render time fails closed.

    The layer takes no caller ``mounts`` parameter. When BuildKit is enabled and
    the active user's home and numeric ownership are statically known, the
    ``npm install -g`` bootstrap mounts ``$HOME/.npm`` as a cache, so npm's
    ``_cacache`` stays out of the image layer and shares the same cache as
    :class:`NpmInstall`, :class:`PnpmInstall`, and :class:`YarnInstall`
    bootstraps. Portable rendering and a non-root owner whose numeric ``uid`` is
    not statically known omit the mount.

    The bootstrap always passes ``--no-fund --no-audit`` so the install produces
    no funding or audit report and makes no audit request.

    Args:
        pnpm_version: Exact SemVer 2.0.0 release of pnpm to install, such as
            ``"9.12.0"``. ``None`` installs the latest release.
        package_json: Path of a ``package.json`` already inside the image whose
            ``packageManager`` field names the exact pnpm release to install,
            such as ``"/app/package.json"``. The path is resolved against the
            image's active ``WORKDIR`` when it is relative, and is never read
            from the build host. Use this to keep the version pinned in the
            manifest instead of repeating it in the spec. Mutually exclusive
            with ``pnpm_version``.

    Raises:
        SpecValidationError: If ``pnpm_version`` is not an exact SemVer 2.0.0
            release, if ``package_json`` is not a container file path, if both
            are given, or, at render time, when a non-root user's home cannot be
            resolved. A build also fails when the named ``package.json`` is
            unreadable, malformed, or declares a ``packageManager`` that is not
            an exact ``pnpm@<semver>`` release.
    """

    pnpm_version: str | None = None
    _: KW_ONLY
    package_json: str | None = None

    def __post_init__(self) -> None:
        if self.pnpm_version is not None and self.package_json is not None:
            raise SpecValidationError(
                "pnpm_setup takes either pnpm_version or package_json, not both"
            )
        if self.pnpm_version is not None:
            validate_npm_version(self.pnpm_version, field="pnpm_setup pnpm_version")
        if self.package_json is not None:
            object.__setattr__(
                self,
                "package_json",
                validate_container_file_path(self.package_json, field="pnpm_setup package_json"),
            )


@dataclass(frozen=True)
class BrewInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "brew_install"


@dataclass(frozen=True)
class RustInstall(Layer):
    pass


@dataclass(frozen=True)
class CargoInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "cargo_install"


@dataclass(frozen=True)
class UvxInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "uvx_install"


@dataclass(frozen=True)
class YarnInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "yarn_install"
    _: KW_ONLY
    yarn_version: str | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.yarn_version is not None:
            validate_npm_version(self.yarn_version, field=f"{self._LABEL} yarn_version")
            if not self.yarn_version.startswith("1."):
                raise SpecValidationError(
                    f"Invalid {self._LABEL} yarn_version: {self.yarn_version!r}. "
                    "yarn_install() renders 'yarn global add', which only Yarn Classic 1.x "
                    "supports (Yarn 2+ removed 'yarn global')."
                )


@dataclass(frozen=True)
class GemInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "gem_install"


@dataclass(frozen=True)
class GoInstall(_PackageInstall):
    _LABEL: ClassVar[str] = "go_install"


@dataclass(frozen=True)
class CopyFromStage(Layer):
    """Copy from a named build stage (``COPY --from=<stage>``).

    The stage name and the shared copy fields are validated at construction.
    ``expand=True`` opts ``src`` into strict ``$NAME`` / ``${NAME}`` build-time
    variable expansion; the stage name and ``dest`` stay literal. Declare each
    referenced variable in the stage with ``arg()`` (omitting it keeps
    ``--build-arg`` out of stage scope): BuildKit substitutes an empty string
    for an unset variable and collapses adjacent separators, so a mid-path
    reference (``/app/$APP/dist`` -> ``/app/dist``) can fail the build when the
    shortened path does not exist, whereas a trailing reference
    (``/out/$APP`` -> ``/out/``) widens the copy to the entire parent directory.
    """

    stage_name: str
    src: str | tuple[str, ...]
    dest: str
    chown: str | None = None
    chmod: str | None = None
    expand: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        validate_stage_name(self.stage_name, field="copy_from_stage stage name")
        validate_bool(self.expand, field="copy_from_stage expand")
        object.__setattr__(
            self,
            "chmod",
            _validate_copy_fields(self, prefix="copy_from_stage", expand=self.expand),
        )

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src


@dataclass(frozen=True)
class CopyFromImage(Layer):
    """Copy from an external image (``COPY --from=<image>``).

    The image reference and the shared copy fields are validated at construction.
    ``expand=True`` opts ``src`` into strict ``$NAME`` / ``${NAME}`` build-time
    variable expansion; the image reference and ``dest`` stay literal. Declare
    each referenced variable in the stage with ``arg()`` (omitting it keeps
    ``--build-arg`` out of stage scope): BuildKit substitutes an empty string
    for an unset variable and collapses adjacent separators, so a mid-path
    reference (``/app/$APP/dist`` -> ``/app/dist``) can fail the build when the
    shortened path does not exist, whereas a trailing reference
    (``/out/$APP`` -> ``/out/``) widens the copy to the entire parent directory.
    """

    image: str
    src: str | tuple[str, ...]
    dest: str
    chown: str | None = None
    chmod: str | None = None
    expand: bool = field(default=False, kw_only=True)

    def __post_init__(self) -> None:
        validate_image_ref(self.image, field="copy_from_image image")
        validate_bool(self.expand, field="copy_from_image expand")
        object.__setattr__(
            self,
            "chmod",
            _validate_copy_fields(self, prefix="copy_from_image", expand=self.expand),
        )

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src


type AnyLayer = (
    AddPython
    | AptInstall
    | ApkInstall
    | DnfInstall
    | PacmanInstall
    | ZypperInstall
    | SystemUpdate
    | AurInstall
    | UvPipInstall
    | PipInstall
    | Env
    | Arg
    | Label
    | RunCommands
    | RunScript
    | UvSync
    | PnpmInstallLockfile
    | Workdir
    | Chown
    | User
    | SwitchUser
    | Entrypoint
    | Expose
    | Cmd
    | Volume
    | Stopsignal
    | Shell
    | Healthcheck
    | Copy
    | NvmInstall
    | NpmInstall
    | PnpmInstall
    | PnpmSetup
    | BrewInstall
    | RustInstall
    | CargoInstall
    | UvxInstall
    | YarnInstall
    | GemInstall
    | GoInstall
    | CopyFromStage
    | CopyFromImage
)


def layer_mounts(layer: AnyLayer) -> tuple[RunMount, ...]:
    """Return the BuildKit mounts a layer attaches to its ``RUN``, if any.

    One seam answers "which mounts does this layer carry?" for canonical payload
    serialization, stage-graph discovery and shadowing checks, unpinned image
    digest collection, build-time secret rejection, and host bind staging, so a
    new mount-bearing layer extends this function instead of each traversal
    site. Portable-render enforcement keeps its own case per run layer because
    its error message names the fluent method that was called.
    """
    match layer:
        case RunCommands() | RunScript() | UvSync() | PnpmInstallLockfile():
            return layer.mounts
        case _:
            return ()


def replace_layer_mounts(layer: AnyLayer, mounts: tuple[RunMount, ...]) -> AnyLayer:
    """Return ``layer`` with its BuildKit ``mounts`` replaced."""
    match layer:
        case RunCommands() | RunScript() | UvSync() | PnpmInstallLockfile():
            return replace(layer, mounts=mounts)
        case _:
            return layer


def _require_buildkit_for_secret_mounts(method: str, mounts: tuple[RunMount, ...]) -> None:
    """Reject a portable render that cannot pass a secret, naming the fluent method."""
    if not any(isinstance(mount, SecretMount) for mount in mounts):
        return
    raise SpecValidationError(
        f"{method}(mounts=[SecretMount(...)]) requires BuildKit: portable "
        "(buildkit=False) rendering has no way to pass the secret. Render with "
        "buildkit=True and build externally with docker buildx build --secret or "
        "buildah build --secret, or omit the secret mount."
    )


def _require_buildkit_for_run_mounts(method: str, mounts: tuple[RunMount, ...]) -> None:
    """Reject a portable render that cannot express a bind or secret mount."""
    if any(isinstance(mount, BindMount) for mount in mounts):
        raise SpecValidationError(
            f"{method}(mounts=[BindMount(...)]) requires BuildKit: portable "
            "(buildkit=False) rendering omits BuildKit mounts, and silently dropping a "
            "bind mount would change what the command reads. Build with a "
            "BuildKit-capable backend (BuildKit or Buildah), or remove the bind mount."
        )
    _require_buildkit_for_secret_mounts(method, mounts)


def require_buildkit_for_layer(layer: AnyLayer, *, buildkit: bool) -> None:
    """Reject a layer that portable rendering cannot express.

    Portable (``buildkit=False``) rendering has no BuildKit frontend, so a
    custom uv pin, a secret or bind mount, an implicit-interpreter shebang script,
    ``COPY --chmod``, or ``COPY --parents`` would silently change meaning or fail
    deep inside the builder. Both Dockerfile rendering and
    unpinned-reference collection call this, so a digest lookup or staging step
    can never run for a spec that cannot be built.
    """
    if buildkit:
        return
    match layer:
        case AddPython():
            require_buildkit_for_uv_version(layer.uv_version, buildkit=False)
        case RunCommands():
            _require_buildkit_for_run_mounts("run_commands", layer.mounts)
        case UvSync():
            _require_buildkit_for_run_mounts("uv_sync", layer.mounts)
        case PnpmInstallLockfile():
            _require_buildkit_for_run_mounts("pnpm_install_lockfile", layer.mounts)
        case RunScript():
            _require_buildkit_for_run_mounts("run_script", layer.mounts)
            if layer.shell is None and layer.script.startswith("#!"):
                raise SpecValidationError(
                    "run_script() with a leading '#!' shebang requires BuildKit: portable "
                    "(buildkit=False) rendering hands the script to the active shell, which "
                    "treats the shebang as a comment and never starts the interpreter it "
                    "names. Pass an explicit shell=... argv, or build with BuildKit."
                )
        case Copy() | CopyFromStage() | CopyFromImage():
            if layer.chmod is not None:
                raise SpecValidationError(
                    f"COPY chmod={layer.chmod!r} requires BuildKit: portable (buildkit=False) "
                    "rendering uses the classic builder, which does not support COPY --chmod. "
                    "Build with a BuildKit-capable backend (BuildKit or Buildah), or omit chmod=."
                )
            if isinstance(layer, Copy) and layer.parents:
                raise SpecValidationError(
                    "COPY --parents requires BuildKit: portable (buildkit=False) rendering "
                    "uses the classic builder, which does not support COPY --parents. Build "
                    "with BuildKitBackend, or omit parents=True."
                )
        case _:
            # Every other layer has a portable rendering, possibly omitting optional caches.
            return


def _pinned_image_digest(
    image: str,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
) -> str | None:
    """Return the resolved digest that pins ``image``, when pinning applies."""
    if (
        pin_digest
        and "@" not in image
        and resolved_digests is not None
        and image in resolved_digests
    ):
        return resolved_digests[image]
    return None


def _run_mount_payload(
    mount: RunMount,
    *,
    resolved_digests: Mapping[str, str] | None,
    pin_digest: bool,
) -> dict[str, Any]:
    """Serialize a run layer's mount for the canonical hashing payload."""
    payload: dict[str, Any]
    match mount:
        case CacheMount():
            payload = {"type": "cache", "target": mount.target, "sharing": mount.sharing}
            if mount.id is not None:
                payload["id"] = mount.id
        case SecretMount():
            payload = {"type": "secret", "id": mount.id, "required": mount.required}
            if mount.target is not None:
                payload["target"] = mount.target
        case BindMount():
            if mount.from_stage is not None:
                payload = {
                    "type": "bind",
                    "target": mount.target,
                    "from_stage": mount.from_stage.name,
                }
            elif mount.from_image is not None:
                payload = {
                    "type": "bind",
                    "target": mount.target,
                    "from_image": mount.from_image,
                }
            else:
                content_hash = mount.require_content_hash()
                payload = {
                    "type": "bind",
                    "target": mount.target,
                    "source": mount.canonical_source,
                    "content_hash": content_hash,
                }
                if mount.ignore:
                    payload["ignore"] = list(mount.ignore)
            if mount.source is not None and (
                mount.from_stage is not None or mount.from_image is not None
            ):
                payload["source"] = mount.source
            if (
                mount.from_image is not None
                and (
                    image_digest := _pinned_image_digest(
                        mount.from_image,
                        pin_digest=pin_digest,
                        resolved_digests=resolved_digests,
                    )
                )
                is not None
            ):
                payload["image_digest"] = image_digest
            if mount.rw:
                payload["rw"] = True
            return payload
        case _:
            assert_never(mount)
    if mount.uid is not None:
        payload["uid"] = mount.uid
    if mount.gid is not None:
        payload["gid"] = mount.gid
    if mount.mode is not None:
        payload["mode"] = mount.mode
    return payload


def _python_install_payload(layer_type: str, layer: _PythonPackageInstall) -> dict[str, Any]:
    """Serialize a pip-family install, omitting default options to keep hashes stable."""
    payload: dict[str, Any] = {"type": layer_type, "packages": list(layer.packages)}
    if layer.index_url is not None:
        payload["index_url"] = layer.index_url
    if layer.extra_index_url:
        payload["extra_index_url"] = list(layer.extra_index_url)
    if layer.find_links:
        payload["find_links"] = list(layer.find_links)
    if layer.no_deps:
        payload["no_deps"] = True
    if layer.no_build_isolation:
        payload["no_build_isolation"] = True
    if layer.pre:
        payload["pre"] = True
    return payload


def _layer_base_payload(
    layer: AnyLayer,
    *,
    resolved_digests: Mapping[str, str] | None,
    pin_digest: bool,
) -> dict[str, Any]:
    """Serialize a layer's non-mount fields to its canonical dict for hashing."""
    match layer:
        case AddPython():
            add_python_payload: dict[str, Any] = {"type": "add_python", "version": layer.version}
            if layer.uv_version is not None:
                add_python_payload["uv_version"] = layer.uv_version
                uv_digest = layer.uv_digest
                if uv_digest is None and pin_digest and resolved_digests is not None:
                    uv_digest = resolved_digests.get(uv_image_ref(layer.uv_version))
                if uv_digest is not None:
                    # One key for either digest source: an explicit pin and its
                    # registry-resolved equivalent render the same image reference,
                    # so they must share a cache key.
                    add_python_payload["uv_digest"] = uv_digest
            return add_python_payload
        case AptInstall():
            return {"type": "apt_install", "packages": list(layer.packages)}
        case ApkInstall():
            return {"type": "apk_install", "packages": list(layer.packages)}
        case DnfInstall():
            return {"type": "dnf_install", "packages": list(layer.packages)}
        case PacmanInstall():
            return {"type": "pacman_install", "packages": list(layer.packages)}
        case ZypperInstall():
            return {"type": "zypper_install", "packages": list(layer.packages)}
        case SystemUpdate():
            system_update_payload: dict[str, Any] = {
                "type": "system_update",
                "manager": layer.manager,
            }
            # Omit defaults so every pre-existing spec keeps its canonical hash.
            if layer.no_cache:
                system_update_payload["no_cache"] = True
            if layer.cache_bust_arg is not None:
                system_update_payload["cache_bust_arg"] = layer.cache_bust_arg
            return system_update_payload
        case AurInstall():
            return {"type": "aur_install", "packages": list(layer.packages)}
        case UvPipInstall():
            return _python_install_payload("uv_pip_install", layer)
        case PipInstall():
            return _python_install_payload("pip_install", layer)
        case Env():
            payload: dict[str, Any] = {"type": "env", "vars": dict(layer.vars)}
            if layer.expand:
                payload["expand"] = True
            elif any("$" in v for v in layer.vars.values()):
                payload["expand"] = False
            return payload
        case Arg():
            arg_payload: dict[str, Any] = {"type": "arg", "name": layer.name}
            if layer.default is not None:
                arg_payload["default"] = layer.default
                if layer.expand:
                    arg_payload["expand"] = True
                elif "$" in layer.default:
                    arg_payload["expand"] = False
            return arg_payload
        case Label():
            label_payload: dict[str, Any] = {"type": "label", "labels": dict(layer.labels)}
            if layer.expand:
                label_payload["expand"] = True
            return label_payload
        case RunCommands():
            return {"type": "run_commands", "commands": list(layer.commands)}
        case RunScript():
            script_payload: dict[str, Any] = {"type": "run_script", "script": layer.script}
            if layer.shell is not None:
                script_payload["shell"] = list(layer.shell)
            return script_payload
        case UvSync():
            uv_sync_payload: dict[str, Any] = {"type": "uv_sync"}
            # ``frozen`` already implies ``locked`` is off, so omit redundant
            # ``locked``; record non-default spec options (including ``no_cache``
            # even when portable or unknown-home rendering already emits
            # ``--no-cache``).
            if layer.frozen:
                uv_sync_payload["frozen"] = True
            elif not layer.locked:
                uv_sync_payload["locked"] = False
            if layer.no_dev:
                uv_sync_payload["no_dev"] = True
            if layer.no_install_project:
                uv_sync_payload["no_install_project"] = True
            if layer.no_install_workspace:
                uv_sync_payload["no_install_workspace"] = True
            if layer.no_editable:
                uv_sync_payload["no_editable"] = True
            if layer.no_cache:
                uv_sync_payload["no_cache"] = True
            if layer.compile_bytecode:
                uv_sync_payload["compile_bytecode"] = True
            if layer.active:
                uv_sync_payload["active"] = True
            if layer.group:
                uv_sync_payload["group"] = list(layer.group)
            if layer.only_group:
                uv_sync_payload["only_group"] = list(layer.only_group)
            if layer.no_group:
                uv_sync_payload["no_group"] = list(layer.no_group)
            if layer.extra:
                uv_sync_payload["extra"] = list(layer.extra)
            if layer.all_extras:
                uv_sync_payload["all_extras"] = True
            if layer.package:
                uv_sync_payload["package"] = list(layer.package)
            if layer.all_packages:
                uv_sync_payload["all_packages"] = True
            return uv_sync_payload
        case PnpmInstallLockfile():
            lockfile_payload: dict[str, Any] = {"type": "pnpm_install_lockfile"}
            if not layer.frozen_lockfile:
                lockfile_payload["frozen_lockfile"] = False
            if layer.prod:
                lockfile_payload["prod"] = True
            if layer.offline:
                lockfile_payload["offline"] = True
            if layer.ignore_scripts:
                lockfile_payload["ignore_scripts"] = True
            if layer.store_dir is not None:
                lockfile_payload["store_dir"] = layer.store_dir
            return lockfile_payload
        case Workdir():
            return {"type": "workdir", "path": layer.path}
        case Chown():
            return {"type": "chown", "path": layer.path, "uid": layer.uid, "gid": layer.gid}
        case User():
            user_payload: dict[str, Any] = {
                "type": "user",
                "uid": layer.uid,
                "gid": layer.gid,
                "name": layer.name,
                "alpine": layer.alpine,
            }
            # Omit defaults so every pre-existing spec keeps its canonical hash.
            if not layer.create_home:
                user_payload["create_home"] = False
            if layer.home is not None:
                user_payload["home"] = layer.home
            if layer.shell is not None:
                user_payload["shell"] = layer.shell
            # ``switch="numeric"`` canonicalizes to ``True`` at construction, so
            # only a deferred or named switch is a non-default payload value.
            if layer.switch is not True:
                user_payload["switch"] = layer.switch
            if layer.system:
                user_payload["system"] = True
            if layer.on_conflict != "error":
                user_payload["on_conflict"] = layer.on_conflict
            return user_payload
        case SwitchUser():
            switch_payload: dict[str, Any] = {"type": "switch_user", "user": layer.user}
            if layer.home is not None:
                switch_payload["home"] = layer.home
            return switch_payload
        case Entrypoint():
            return {
                "type": "entrypoint",
                "commands": list(layer.commands) if layer.commands is not None else None,
            }
        case Expose():
            return {"type": "expose", "ports": list(layer.ports)}
        case Cmd():
            return {
                "type": "cmd",
                "commands": list(layer.commands) if layer.commands is not None else None,
            }
        case Volume():
            return {"type": "volume", "paths": list(layer.paths)}
        case Stopsignal():
            return {"type": "stopsignal", "signal": layer.signal}
        case Shell():
            return {"type": "shell", "commands": list(layer.commands)}
        case Healthcheck():
            hc_payload: dict[str, Any] = {
                "type": "healthcheck",
                "cmd": list(layer.cmd) if isinstance(layer.cmd, tuple) else layer.cmd,
            }
            if layer.interval is not None:
                hc_payload["interval"] = layer.interval
            if layer.timeout is not None:
                hc_payload["timeout"] = layer.timeout
            if layer.start_period is not None:
                hc_payload["start_period"] = layer.start_period
            if layer.start_interval is not None:
                hc_payload["start_interval"] = layer.start_interval
            if layer.retries is not None:
                hc_payload["retries"] = layer.retries
            return hc_payload
        case Copy():
            canonical_src = layer.canonical_src
            copy_payload: dict[str, Any] = {
                "type": "copy",
                "src": canonical_src if isinstance(canonical_src, str) else list(canonical_src),
                "dest": layer.dest,
                "content_hash": layer.content_hash,
            }
            if layer.chown is not None:
                copy_payload["chown"] = layer.chown
            if layer.chmod is not None:
                copy_payload["chmod"] = layer.chmod
            if layer.parents:
                copy_payload["parents"] = True
            if layer.ignore:
                copy_payload["ignore"] = list(layer.ignore)
            return copy_payload
        case NvmInstall():
            return {"type": "nvm_install", "version": layer.version}
        case NpmInstall():
            return {"type": "npm_install", "packages": list(layer.packages)}
        case PnpmInstall():
            pnpm_payload: dict[str, Any] = {
                "type": "pnpm_install",
                "packages": list(layer.packages),
            }
            if layer.pnpm_version is not None:
                pnpm_payload["pnpm_version"] = layer.pnpm_version
            return pnpm_payload
        case PnpmSetup():
            setup_payload: dict[str, Any] = {"type": "pnpm_setup"}
            if layer.pnpm_version is not None:
                setup_payload["pnpm_version"] = layer.pnpm_version
            if layer.package_json is not None:
                setup_payload["package_json"] = layer.package_json
            return setup_payload
        case BrewInstall():
            return {"type": "brew_install", "packages": list(layer.packages)}
        case RustInstall():
            return {"type": "rust_install"}
        case CargoInstall():
            return {"type": "cargo_install", "packages": list(layer.packages)}
        case UvxInstall():
            return {"type": "uvx_install", "packages": list(layer.packages)}
        case YarnInstall():
            yarn_payload: dict[str, Any] = {
                "type": "yarn_install",
                "packages": list(layer.packages),
            }
            if layer.yarn_version is not None:
                yarn_payload["yarn_version"] = layer.yarn_version
            return yarn_payload
        case GemInstall():
            return {"type": "gem_install", "packages": list(layer.packages)}
        case GoInstall():
            return {"type": "go_install", "packages": list(layer.packages)}
        case CopyFromStage():
            stage_copy_payload: dict[str, Any] = {
                "type": "copy_from_stage",
                "stage_name": layer.stage_name,
                "src": layer.src if isinstance(layer.src, str) else list(layer.src),
                "dest": layer.dest,
            }
            if layer.chown is not None:
                stage_copy_payload["chown"] = layer.chown
            if layer.chmod is not None:
                stage_copy_payload["chmod"] = layer.chmod
            if layer.expand:
                stage_copy_payload["expand"] = True
            return stage_copy_payload
        case CopyFromImage():
            image_copy_payload: dict[str, Any] = {
                "type": "copy_from_image",
                "image": layer.image,
                "src": layer.src if isinstance(layer.src, str) else list(layer.src),
                "dest": layer.dest,
            }
            image_digest = _pinned_image_digest(
                layer.image,
                pin_digest=pin_digest,
                resolved_digests=resolved_digests,
            )
            if image_digest is not None:
                image_copy_payload["image_digest"] = image_digest
            if layer.chown is not None:
                image_copy_payload["chown"] = layer.chown
            if layer.chmod is not None:
                image_copy_payload["chmod"] = layer.chmod
            if layer.expand:
                image_copy_payload["expand"] = True
            return image_copy_payload
        case _:
            assert_never(layer)


def layer_payload(
    layer: AnyLayer,
    *,
    resolved_digests: Mapping[str, str] | None = None,
    pin_digest: bool = False,
) -> dict[str, Any]:
    """Serialize a layer to its semantic canonical dict for hashing.

    Renderer-derived output (constants, distro profiles, cache mounts, and
    expanded directives) is captured systematically by the top-level
    ``render_sha256`` field of the canonical payload.
    """
    payload = _layer_base_payload(layer, resolved_digests=resolved_digests, pin_digest=pin_digest)
    if mounts := layer_mounts(layer):
        payload["mounts"] = [
            _run_mount_payload(mount, resolved_digests=resolved_digests, pin_digest=pin_digest)
            for mount in mounts
        ]
    return payload
