"""ImageSpec — fluent, immutable image specification."""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast, overload

from containerspec import _build, _digests, _graph
from containerspec._staging import (
    ensure_ignore_has_directory,
    expand_copy_source_globs,
    has_glob_meta,
    hash_copy_sources,
    normalize_ignore_patterns,
)
from containerspec.distros import DistroName, validate_distro
from containerspec.layers import (
    AddPython,
    AnyLayer,
    ApkInstall,
    AptInstall,
    Arg,
    AurInstall,
    BindMount,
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
    PackageManager,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    PnpmInstallLockfile,
    PnpmSetup,
    RunCommands,
    RunMount,
    RunScript,
    RustInstall,
    Shell,
    Stopsignal,
    SwitchUser,
    SystemUpdate,
    User,
    UserConflictPolicy,
    UserSwitch,
    UvPipInstall,
    UvSync,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    _StageHandle,  # pyright: ignore[reportPrivateUsage]  # acyclic model seam
)
from containerspec.renderers import (
    build_render_context,
    resolve_chown_uid_gid,
    resolve_system_update_cache_bust_arg,
)
from containerspec.validation import (
    SpecValidationError,
    validate_bool,
    validate_comment,
    validate_comment_metadata,
    validate_context_dir,
    validate_dockerfile_header,
    validate_env_mapping,
    validate_image_ref,
    validate_int,
    validate_invocation_identity,
    validate_package,
    validate_python_names,
    validate_python_requirement,
    validate_repo_name,
    validate_run_script_shell,
    validate_sequence,
    validate_shell_commands,
    validate_stage_name,
    validate_stopsignal,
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
        PushedImage,
        RegistryTarget,
    )


def _require_image_spec(spec: object) -> None:
    """Reject a non-``ImageSpec`` stage body at the construction boundary."""
    if not isinstance(spec, ImageSpec):
        raise TypeError(f"stage spec must be an ImageSpec, got {type(spec).__name__}")


def _require_stage_spec(stage: object, *, field: str = "stage") -> StageSpec:
    """Reject a non-``StageSpec`` argument at the construction boundary."""
    if not isinstance(stage, StageSpec):
        raise TypeError(
            f"{field} must be a StageSpec, got {type(stage).__name__}; "
            "create one with ImageSpec.with_stage(name)"
        )
    return stage


@dataclass(frozen=True)
class StageSpec(_StageHandle):
    """A named build stage for multi-stage Dockerfiles.

    ``name`` must be a valid stage name and ``spec`` an :class:`ImageSpec`; both
    are validated when the stage is constructed.
    """

    name: str
    spec: ImageSpec

    def __post_init__(self) -> None:
        validate_stage_name(self.name, field="stage name")
        _require_image_spec(self.spec)


@dataclass(frozen=True)
class DockerfileSpec:
    """A multi-target Dockerfile composed from named build stages.

    Each :attr:`targets` entry is one ``--target`` the rendered file can build:
    a ``StageSpec`` such as ``spec.with_stage("api")``. Targets may share
    upstream stages, so sibling images that differ only in their final stage are
    built from one deterministic, digest-pinned Dockerfile::

        import asyncio
        from pathlib import Path

        import docker

        from containerspec import DockerfileSpec, ImageSpec

        base = ImageSpec.from_registry("python:3.12-slim").with_stage("base")
        builder = (
            ImageSpec.from_stage(base)
            .run_commands("mkdir -p /app && touch /app/artifact.txt")
            .with_stage("builder")
        )
        api = ImageSpec.from_stage(builder).cmd(["uvicorn", "app.main:app"]).with_stage("api")
        worker = (
            ImageSpec.from_stage(builder)
            .cmd(["python", "-m", "app.worker"])
            .with_stage("worker")
        )

        df = DockerfileSpec.from_stages(api, worker)
        pins = asyncio.run(df.resolve_digests(client=docker.from_env()))
        Path("Dockerfile").write_text(df.to_dockerfile(resolved_digests=pins))

    The union graph is validated when the Dockerfile spec is constructed, so a
    duplicate, shadowed, or conflicting stage name fails there instead of
    rendering a file a builder would resolve differently. Construction also
    strips any suppressed inner ``ImageSpec.stage_name`` recursively across
    :attr:`targets`, :attr:`stages`, :meth:`stage`, and nested stages, and binds
    the merged file-global ``ARG`` prelude to every handle, so each one shares
    the emitted block's identity and the same prelude. A handle therefore
    matches direct standalone hashing for the standard ``stage_name=None``
    ``.with_stage(...)`` idiom only when no other stage declares a global
    ``ARG``; it also differs when a nested spec carries its own ``stage_name``.
    ``DockerfileSpec`` renders the file and resolves its
    digests only: :class:`ImageSpec` stays the owner of ``build()``,
    ``content_hash()``, and ``tag()``, so a team builds and tags one target with
    ``await df.stage("api").spec.build(...)``.

    ``global_args`` declares file-global ``ARG`` defaults rendered once before
    the first ``FROM``. Construction merges them with every declaration in the
    emitted stages, stores that merged prelude back on ``global_args``, and
    projects it onto every target handle, so ``df.stage("api").spec.build()``
    renders the same prelude as ``df.to_dockerfile()``. Each target handle keeps
    its own authored ``ImageSpec.global_args``, so reusing a handle in another
    composition does not carry sibling or file-level declarations forward.
    Declarations are shared but never injected into a stage: use
    ``ImageSpec.arg()`` inside a stage to bring a global ``ARG`` into its scope.
    """

    targets: tuple[StageSpec, ...]
    global_args: tuple[Arg, ...] = ()

    def __post_init__(self) -> None:
        validate_tuple(self.targets, field="targets")
        if not self.targets:
            raise SpecValidationError("DockerfileSpec requires at least one target stage")
        declared_global_args = _graph.validate_global_args(self.global_args)
        declared: dict[str, str] = {}
        for target in self.targets:
            validated = _require_stage_spec(target, field="DockerfileSpec target")
            # Two identical targets collapse to the same name, so the duplicate
            # check catches them before the union graph deduplicates them silently.
            key = validated.name.lower()
            existing = declared.get(key)
            if existing is not None:
                raise SpecValidationError(
                    f"Duplicate DockerfileSpec target {validated.name!r} "
                    f"(already targeting {existing!r}); target stage names must be distinct "
                    "when compared case-insensitively"
                )
            declared[key] = validated.name
        effective_globals = _graph.collect_global_args(
            (stage.spec for stage in _graph.collect_target_stages(self.targets)),
            leading=declared_global_args,
        )
        object.__setattr__(
            self,
            "targets",
            _graph.normalize_emitted_stages(self.targets, projected_global_args=effective_globals),
        )
        object.__setattr__(self, "global_args", effective_globals)

    @classmethod
    def from_stages(
        cls,
        *stages: StageSpec,
        global_args: Sequence[Arg] = (),
    ) -> DockerfileSpec:
        """Compose several named stages as the build targets of one Dockerfile.

        ``global_args`` declares file-global ``ARG`` defaults rendered once
        before the first ``FROM``. They are shared by every emitted stage but
        never injected into one: a stage that uses a value still declares it
        with :meth:`ImageSpec.arg`. A name that a stage declares differently
        raises ``ValueError`` at construction. Build arguments are not a secret
        channel, so keep credentials out of a global ``ARG`` default.
        """
        return cls(
            targets=stages,
            global_args=_graph.validate_global_args(
                validate_sequence(
                    global_args,
                    requirement="from_stages() global_args must be a sequence of Arg",
                )
            ),
        )

    def global_arg(
        self,
        name: str,
        default: str | None = None,
        *,
        expand: bool = False,
    ) -> DockerfileSpec:
        """Return this Dockerfile with one more file-global ``ARG`` declaration.

        ``default``, ``expand``, conflict handling, and the secret-handling
        warning match :meth:`ImageSpec.global_arg`. The declaration renders once
        before the first ``FROM`` and participates in the root identity of every
        target that renders this file.
        """
        return replace(
            self,
            global_args=(*self.global_args, Arg(name=name, default=default, expand=expand)),
        )

    @property
    def stages(self) -> tuple[StageSpec, ...]:
        """Every stage the Dockerfile emits, in deterministic topological order.

        Depth-first post-order over :attr:`targets` in caller order, deduplicated
        case-insensitively: a stage several targets share is emitted once, before
        its first consumer, and sibling leaf targets emit in the order the caller
        listed them, so ``from_stages(api, worker)`` emits ``base, builder, api,
        worker``. Returned specs have any suppressed inner ``ImageSpec.stage_name``
        removed recursively, matching :attr:`targets` and :meth:`stage`.
        """
        return _graph.collect_target_stages(self.targets)

    def stage(self, name: str) -> StageSpec:
        """Return one emitted stage by name, matched case-insensitively.

        The returned stage shares the normalized emitted identity stored in
        :attr:`targets` and :attr:`stages`: any suppressed inner
        ``ImageSpec.stage_name`` is removed recursively across its spec and
        nested stages.

        Raises:
            ValueError: If ``name`` falls outside BuildKit's stage-name grammar or
                the Dockerfile defines no stage of that name.
        """
        return _graph.resolve_dockerfile_target(self.stages, name)

    def to_dockerfile(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        header: str | Sequence[str] | None = None,
        comments: bool = True,
    ) -> str:
        """Render this multi-target Dockerfile. Pure: no Docker or network I/O.

        Every stage in :attr:`stages` is emitted exactly once, in that order, so
        each ``StageSpec.name`` is the ``--target`` a builder selects. The
        ``syntax``, ``buildkit``, ``resolved_digests``, ``header``, and
        ``comments`` arguments behave exactly as they do for
        :meth:`ImageSpec.to_dockerfile`, including stage comments declared on a
        stage's ``with_stage()``, ``from_registry()``, or ``from_stage()`` call
        and instruction comments declared with ``.comment()``, which render even
        when ``comments=False``. An omitted ``syntax=`` is
        promoted to ``docker/dockerfile:1.20`` while any emitted stage uses
        ``copy(..., parents=True)``. ``resolved_digests`` must cover every
        eligible unpinned reference in the whole file (extra valid entries are
        allowed), so the mapping :meth:`resolve_digests` returns pins the whole
        file a team commits for Dependabot to refresh.

        Raises:
            ValueError: If ``syntax`` or ``header`` is malformed, if
                ``resolved_digests`` is malformed or misses a reference the file
                emits, or if ``buildkit=False`` is incompatible with a layer in
                any emitted stage.
        """
        if syntax is not None:
            validate_image_ref(syntax, field="syntax")
        header_lines = validate_dockerfile_header(header)
        include_comments = validate_bool(comments, field="comments")
        stages = self.stages
        digests = (
            _digests.validate_spec_digests(
                tuple(stage.spec for stage in stages), resolved_digests, buildkit=buildkit
            )
            if resolved_digests is not None
            else None
        )
        return _graph.render_stage_sequence(
            tuple((stage.spec, stage.name) for stage in stages),
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=digests or {},
            header_lines=header_lines,
            comments=include_comments,
            global_args=self.global_args,
            # Only the public render includes human rationale; a composed
            # Dockerfile's build context omits these user comments.
            include_user_comments=True,
        )

    async def resolve_digests(
        self,
        *,
        client: Any = None,
        resolver: Callable[[str], str | Awaitable[str]] | None = None,
        buildkit: bool = True,
        target_stage: str | None = None,
    ) -> dict[str, str]:
        """Resolve manifest digests for this Dockerfile's unpinned image references.

        Collects every unique eligible unpinned reference across the emitted
        stages (base images, ``copy_from_image()`` references,
        ``BindMount(from_image=...)`` references, and custom
        ``add_python(uv_version=...)`` images when ``buildkit=True``) and resolves
        each one once, so the returned mapping pins the whole file.

        Args:
            client: A Docker SDK client exposing ``client.images.get_registry_data(ref)``.
                Blocking lookups are offloaded via ``asyncio.to_thread``. Mutually
                exclusive with ``resolver``.
            resolver: A sync or async callable accepting an image reference ``str``
                and returning an OCI digest string. Sync callables are offloaded via
                ``asyncio.to_thread``. Mutually exclusive with ``client``.
            buildkit: Whether to resolve for BuildKit rendering (``True``) or portable
                rendering (``False``). A layer portable rendering cannot express in
                the resolved scope raises ``ValueError`` before any I/O.
            target_stage: Resolve only the references reachable from one emitted
                stage and its transitive upstream stages, so a targeted pin mapping
                never resolves a sibling target's references. The scope is exactly
                the stages the file emits for that target. A ``target_stage=`` pin
                map only covers that target's reachable stages and may be incomplete
                for whole-file :meth:`to_dockerfile`, which requires pins for every
                emitted stage. Names are matched case-insensitively; an invalid or
                unknown name raises ``ValueError`` before any I/O.

        Returns:
            A fresh ``dict[str, str]`` mapping each resolved image reference to its
            validated OCI digest.

        Raises:
            ValueError: If neither or both of ``client`` and ``resolver`` are given,
                if ``buildkit=False`` is incompatible with a reachable layer, or if
                ``target_stage`` is invalid or unknown.
            TypeError: If ``resolver`` is not callable.
            RuntimeError: If the client or resolver returns a malformed digest.
        """
        stages = self.stages
        if target_stage is None:
            specs = tuple(stage.spec for stage in stages)
        else:
            target = _graph.resolve_dockerfile_target(stages, target_stage)
            specs = tuple(stage.spec for stage in _graph.collect_target_stages((target,)))
        return await _digests.resolve_spec_digests(
            specs, client=client, resolver=resolver, buildkit=buildkit
        )


def _normalize_copy_src(src: object, *, method: str) -> str | tuple[str, ...]:
    """Normalize a COPY source argument to a single str or multi-element tuple."""
    if isinstance(src, str):
        return src
    # Elements are validated by the copy layer the caller constructs; this only
    # narrows the container shape so the collapse below is well typed.
    paths = validate_sequence(src, requirement=f"{method}() src must be a str or sequence of str")
    if not paths:
        raise SpecValidationError("copy source sequence cannot be empty")
    if len(paths) == 1 and isinstance(paths[0], str):
        return paths[0]
    # Keep an invalid sole element in its tuple so the layer reports a scalar
    # ValueError rather than misclassifying it as a wrong top-level container.
    return cast(tuple[str, ...], paths)


def _normalize_commands(commands: object, *, method: str) -> tuple[str, ...] | None:
    """Normalize a fluent command sequence into a tuple, or ``None`` for no override."""
    if commands is None:
        return None
    return cast(
        tuple[str, ...],
        validate_sequence(
            commands, requirement=f"{method}() expects a sequence of command arguments"
        ),
    )


def _normalize_python_sources(value: object, *, option: str) -> tuple[str, ...]:
    """Normalize an index / find-links option to a tuple, preserving order and duplicates."""
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    # Elements are validated by the layer the caller constructs; this only
    # narrows the container shape. Caller order and duplicates stay intact.
    return cast(
        tuple[str, ...],
        validate_sequence(value, requirement=f"{option} must be a str or a sequence of str"),
    )


@dataclass(frozen=True)
class ImageSpec:
    """Fluent, immutable image specification.

    Build with ``ImageSpec.from_registry(base).apt_install(...).uv_pip_install(...)``
    and call ``.build(target)`` to produce a Docker image, Firecracker rootfs, OCI
    tarball, or registry-pushed image.

    For multi-stage builds, use ``copy_from_stage()`` to compose a build stage
    into a runtime image.

    Every field is validated when the spec is constructed: an invalid base image
    reference, distro, stage name, non-tuple layer/stage container, or a stage
    that is not a ``StageSpec`` fails eagerly with ``ValueError``/``TypeError``
    instead of at render time.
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
    # Fluent default host root for subsequent copies and host binds, normalized
    # to an absolute path. Each copy layer or bind mount records the root it
    # resolves against, so this stays a construction convenience and never participates in
    # equality: two stages staging identical files from the same roots must not
    # conflict only because an unused default differed.
    context_dir: str | None = field(default=None, repr=False, compare=False)
    # File-global ARG prelude rendered once before the first FROM. Declarations
    # are shared by every stage but never injected into one: an in-stage
    # .arg("NAME") stays the explicit way to bring a global ARG into scope.
    global_args: tuple[Arg, ...] = ()
    # Presentation-only rationale rendered above this stage's FROM. It is
    # deliberately outside equality: two stages that differ only in comments
    # must still deduplicate to one emitted stage.
    _stage_comment: tuple[str, ...] = field(default=(), repr=False, compare=False)
    # Presentation-only instruction comments keyed by the layer slot they precede,
    # or by ``len(layers)`` for comments trailing the last instruction. Same
    # equality exclusion as the stage comment.
    _layer_comments: tuple[tuple[int, tuple[str, ...]], ...] = field(
        default=(), repr=False, compare=False
    )
    # File-global ARG prelude projected from an owning DockerfileSpec or
    # targeted subgraph. Kept separate from authored ``global_args`` and outside
    # equality so handles render, hash, and redact the originating file's
    # prelude without leaking sibling declarations when reused elsewhere.
    _projected_global_args: tuple[Arg, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )
    # Construction policy: whether auto-hashed ``copy()`` sources and host
    # ``BindMount`` sources are read from disk while the spec is constructed. It
    # never reaches equality, the canonical payload, or a rendered instruction, so
    # a disk-free spec is byte-identical to one spelling ``content_hash=""``
    # explicitly. The layers it produced are immutable history: ``from_stage()``
    # inherits the policy and may override it in either direction.
    hash_copies: bool = field(default=True, repr=False, compare=False, kw_only=True)

    def __post_init__(self) -> None:
        validate_image_ref(self.base, field="base image")
        validate_bool(self.pin_digest, field="pin_digest")
        validate_bool(self._base_is_stage, field="base stage flag")
        validate_bool(self.hash_copies, field="hash_copies")
        object.__setattr__(
            self, "context_dir", validate_context_dir(self.context_dir, field="context_dir")
        )
        validate_distro(self.distro)
        if self.stage_name is not None:
            validate_stage_name(self.stage_name, field="stage name")
        validate_tuple(self.layers, field="layers")
        validate_tuple(self.stages, field="stages")
        object.__setattr__(self, "global_args", _graph.validate_global_args(self.global_args))
        object.__setattr__(
            self,
            "_projected_global_args",
            _graph.validate_global_args(self._projected_global_args, field="projected global_args"),
        )
        validate_comment_metadata(
            self._stage_comment, self._layer_comments, layer_count=len(self.layers)
        )
        for stage in self.stages:
            _require_stage_spec(stage)

    @classmethod
    def from_registry(
        cls,
        base: str,
        *,
        pin_digest: bool = True,
        distro: DistroName | None = None,
        stage_name: str | None = None,
        context_dir: str | os.PathLike[str] | None = None,
        hash_copies: bool = True,
        comment: str | Sequence[str] | None = None,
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
            context_dir: Default host root for later ``copy()`` and host ``BindMount``
                sources, so a monorepo service directory can be used without changing
                the process working directory. Inherited by ``from_stage()`` and
                overridable per ``copy()`` call or bind mount.
            hash_copies: When False, auto-hashed ``copy()`` sources and host
                ``BindMount`` sources are never read from disk while the spec is
                constructed, rendered, hashed, or tagged. Each such layer records
                an empty content hash, so source edits do not bust identity and a
                warm cache hit can return the earlier artifact. A cache-miss
                ``build()`` still stages local sources, so literal paths must
                exist and raw globs must be replaced with their literal matches.
                Inherited by ``from_stage()`` and overridable there in either
                direction.
            comment: Presentation-only rationale (a ``str`` or a sequence of lines)
                rendered above this stage's ``FROM``. See :meth:`comment` for the
                text rules; the lines never reach ``content_hash()``, ``tag()``, or
                ``build()``.

        Raises:
            ValueError: If ``base`` is not a ``str``, is empty/whitespace, or is not a
                valid image reference (including a malformed ``@<digest>`` payload);
                if ``distro`` is not a known distro family name; if ``context_dir``
                is empty/whitespace or contains a NUL character; if ``hash_copies``
                is not a ``bool``; or if ``comment``
                is empty or carries a line a ``#`` comment cannot express.
            TypeError: If ``context_dir`` is not a text path or is a ``bytes`` path.
        """
        validated_base = validate_str(base, field="base image")
        if not validated_base.strip():
            raise SpecValidationError("from_registry requires a non-empty base image reference")
        stage_comment = (
            () if comment is None else validate_comment(comment, field="from_registry() comment")
        )
        return cls(
            base=validated_base,
            pin_digest=pin_digest,
            layers=(),
            stages=(),
            distro=distro,
            stage_name=stage_name,
            context_dir=validate_context_dir(context_dir, field="from_registry() context_dir"),
            hash_copies=hash_copies,
            _stage_comment=stage_comment,
        )

    @classmethod
    def from_stage(
        cls,
        stage: StageSpec,
        *,
        stage_name: str | None = None,
        distro: DistroName | None = None,
        pin_digest: bool | None = None,
        context_dir: str | os.PathLike[str] | None = None,
        hash_copies: bool | None = None,
        comment: str | Sequence[str] | None = None,
    ) -> ImageSpec:
        """Create an ImageSpec whose base is an earlier named build stage.

        ``pin_digest`` inherits ``stage.spec.pin_digest`` when omitted, so a child
        of a digest-pinned stage stays pinned and a child of an unpinned stage
        still pulls. Pass an explicit boolean to override either way.
        ``context_dir`` likewise inherits ``stage.spec.context_dir`` when omitted,
        and ``hash_copies`` inherits ``stage.spec.hash_copies``. The parent stage's
        layers are already built history and are never rewritten: an explicit
        ``hash_copies=True`` re-enables host hashing for this stage's own copies
        and binds without changing the parent.

        ``comment`` is this stage's own presentation-only rationale. The parent
        stage keeps its own comment, so one comment never appears above two
        ``FROM`` lines; pass ``comment=`` here to explain what this stage adds.
        """
        stage = _require_stage_spec(stage)
        if pin_digest is not None:
            validate_bool(pin_digest, field="pin_digest")
        if hash_copies is not None:
            validate_bool(hash_copies, field="hash_copies")
        effective_distro = distro if distro is not None else stage.spec.distro
        effective_context_dir = (
            stage.spec.context_dir
            if context_dir is None
            else validate_context_dir(context_dir, field="from_stage() context_dir")
        )
        spec = cls(
            base=stage.name,
            pin_digest=stage.spec.pin_digest if pin_digest is None else pin_digest,
            layers=(),
            stages=(stage,),
            distro=effective_distro,
            stage_name=stage_name,
            _base_is_stage=True,
            context_dir=effective_context_dir,
            hash_copies=stage.spec.hash_copies if hash_copies is None else hash_copies,
            _stage_comment=(
                () if comment is None else validate_comment(comment, field="from_stage() comment")
            ),
        )
        spec._collect_stages()
        return spec

    def _with(self, layer: AnyLayer) -> ImageSpec:
        return replace(self, layers=(*self.layers, layer), _projected_global_args=())

    def _with_stage(self, stage: StageSpec) -> ImageSpec:
        return replace(self, stages=(*self.stages, stage), _projected_global_args=())

    def _prepare_run_mounts(
        self,
        mounts: Sequence[RunMount],
        *,
        method: str,
        build_layer: Callable[[tuple[RunMount, ...]], AnyLayer],
    ) -> ImageSpec:
        """Complete run-layer mounts, validate the stage graph, then hash host sources.

        Runs before any host file is read: bind mounts are normalized, their
        stages are registered, and the candidate layer joins stage-graph
        validation. Only then are auto-hashed host bind sources read from disk,
        so an invalid stage graph or image reference can never be masked by a
        missing file.
        """
        validated_mounts = cast(
            tuple[RunMount, ...],
            validate_sequence(mounts, requirement=f"{method}() mounts must be a sequence"),
        )
        prepared = tuple(self._inherit_bind_mount_context(mount) for mount in validated_mounts)
        if not any(isinstance(mount, BindMount) for mount in prepared):
            # Cache and secret mounts never change the stage graph, so a run
            # layer without bind mounts keeps the original single-construction
            # path instead of revalidating the graph on every call.
            return self._with(build_layer(prepared))
        staged = self
        for mount in prepared:
            if isinstance(mount, BindMount) and mount.from_stage is not None:
                staged = staged._with_stage(mount.from_stage)
        # The candidate layer joins graph validation so an image reference that
        # shadows a stage fails before any host file is read.
        staged._with(build_layer(prepared))._collect_stages()
        hashed = tuple(self._hash_bind_mount(mount, method=method) for mount in prepared)
        # Duplicate stages are equivalent or already rejected by the graph check,
        # so keep the first declaration to avoid growing the spec on every call.
        unique: list[StageSpec] = []
        seen: set[str] = set()
        for stage in staged.stages:
            key = stage.name.lower()
            if key in seen:
                continue
            seen.add(key)
            unique.append(stage)
        return replace(
            staged,
            stages=tuple(unique),
            layers=(*self.layers, build_layer(hashed)),
            _projected_global_args=(),
        )

    def _inherit_bind_mount_context(self, mount: RunMount) -> RunMount:
        """Resolve a host bind's context root without touching stage or image mounts."""
        if not isinstance(mount, BindMount):
            return mount
        if mount.from_stage is not None or mount.from_image is not None:
            return mount
        context_dir = mount.context_dir if mount.context_dir is not None else self.context_dir
        if context_dir == mount.context_dir:
            return mount
        return replace(mount, context_dir=context_dir)

    def _hash_bind_mount(self, mount: RunMount, *, method: str) -> RunMount:
        """Record the content hash of a host bind source, or return the mount unchanged."""
        if not isinstance(mount, BindMount):
            return mount
        if mount.from_stage is not None or mount.from_image is not None:
            return mount
        if mount.content_hash is not None:
            return mount
        if not self.hash_copies:
            # Disk-free construction records the same empty hash an explicit
            # ``content_hash=""`` yields, so the layer is byte-identical while
            # build staging still requires the source to exist locally.
            return replace(mount, content_hash="")
        source = mount.source
        if source is None:  # pragma: no cover - construction requires a host source
            return mount
        if mount.ignore:
            ensure_ignore_has_directory(
                (source,), context_dir=mount.context_dir, label="bind mount"
            )
        try:
            source_hash = hash_copy_sources(
                (source,),
                ignore=cast(tuple[str, ...], mount.ignore),
                context_dir=mount.context_dir,
                label="bind mount",
            )
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"{exc.args[0] if exc.args else ''} {method}() hashes host bind sources so "
                "changes bust the image cache; pass content_hash= explicitly to "
                f"BindMount({mount.target!r}, source={source!r}, "
                "content_hash='sha256:...') to render without local files, or "
                "construct the spec with hash_copies=False to skip host hashing."
            ) from None
        return replace(
            mount,
            content_hash=source_hash.digest,
            src_is_dir=source_hash.src_is_dir[0],
            src_hash=source_hash.src_hashes[0],
            auto_hashed=True,
        )

    def _with_packages(
        self,
        layer_cls: Callable[[tuple[str, ...]], AnyLayer],
        packages: tuple[str, ...],
    ) -> ImageSpec:
        # Validate before sorting so a non-str package raises ValueError
        # instead of a sort TypeError; the layer then revalidates the frozen tuple.
        return self._with(layer_cls(tuple(sorted(packages, key=validate_package))))

    def _system_update(
        self,
        manager: PackageManager,
        *,
        no_cache: bool,
        cache_bust_arg: str | None,
    ) -> ImageSpec:
        """Append a system update, validating a requested cache-bust ``ARG`` eagerly.

        The same resolver runs again at render time, so a directly constructed
        ``SystemUpdate`` layer obeys identical rules. Building a render context is
        skipped unless a ``cache_bust_arg`` actually needs checking.
        """
        layer = SystemUpdate(manager=manager, no_cache=no_cache, cache_bust_arg=cache_bust_arg)
        if cache_bust_arg is not None:
            resolve_system_update_cache_bust_arg(layer, build_render_context(self))
        return self._with(layer)

    def _with_python_packages(
        self,
        layer_cls: type[PipInstall | UvPipInstall],
        label: str,
        packages: tuple[str, ...],
        *,
        index_url: str | None,
        extra_index_url: str | Sequence[str] | None,
        find_links: str | Sequence[str] | None,
        no_deps: bool,
        no_build_isolation: bool,
        pre: bool,
    ) -> ImageSpec:
        # Same validate-then-sort shape as _with_packages; index and find-links
        # order is preserved verbatim because uv resolves indexes by priority.
        sorted_packages = tuple(sorted(packages, key=validate_python_requirement))
        return self._with(
            layer_cls(
                sorted_packages,
                index_url=index_url,
                extra_index_url=_normalize_python_sources(
                    extra_index_url, option=f"{label} extra_index_url"
                ),
                find_links=_normalize_python_sources(find_links, option=f"{label} find_links"),
                no_deps=no_deps,
                no_build_isolation=no_build_isolation,
                pre=pre,
            )
        )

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

    def apt_update(self, *, no_cache: bool = False, cache_bust_arg: str | None = None) -> ImageSpec:
        """Bring the base image's packages up to date with apt-get upgrade.

        ``no_cache=True`` drops the apt cache mounts and the ``docker-clean`` hook
        removal, leaving the base image's cleanup hooks intact and chaining a
        same-layer ``apt-get clean`` instead. This is not retroactive when an
        earlier layer already removed the hook, and offline rendering cannot
        inspect an external base image's apt configuration.
        ``cache_bust_arg`` names an ``ARG`` declared in this stage: Docker and
        BuildKit include active in-stage ``ARG`` values in subsequent ``RUN``
        cache keys, and the rendered ``RUN`` leads with a ``: "${NAME}"`` no-op
        to make that dependency explicit. Passing a new value with
        ``build_args=`` re-runs the update (and subsequent ``RUN`` steps in the
        stage) while every layer rendered before the declaration stays cached,
        so declare the ``ARG`` directly above the update. A name that is
        undeclared, declared only in a parent stage, or shadowed by an active
        ``ENV`` of the same name (from ``.env()`` or an earlier layer) raises
        ``SpecValidationError`` here. Offline rendering cannot inspect an
        external base image's ``Config.Env``, so choose a dedicated token name
        not set by the base image (a base-image ``ENV`` of the same name shadows
        the ``ARG`` and can keep the update cached).
        """
        return self._system_update("apt", no_cache=no_cache, cache_bust_arg=cache_bust_arg)

    def apk_install(self, *packages: str) -> ImageSpec:
        """Install Alpine packages with ``apk add``, sorted within the layer.

        With BuildKit, apk caches indexes and ``.apk`` files in a
        ``/var/cache/apk`` mount via ``--cache-dir /var/cache/apk --update-cache``;
        portable rendering passes ``--no-cache`` instead.
        """
        return self._with_packages(ApkInstall, packages)

    def dnf_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(DnfInstall, packages)

    def dnf_update(self, *, no_cache: bool = False, cache_bust_arg: str | None = None) -> ImageSpec:
        """Bring the base image's packages up to date with dnf upgrade.

        ``no_cache=True`` drops the dnf cache mount and its ``keepcache=True``
        override, chaining a same-layer ``dnf clean all`` instead.
        ``cache_bust_arg`` behaves as in :meth:`ImageSpec.apt_update`.
        """
        return self._system_update("dnf", no_cache=no_cache, cache_bust_arg=cache_bust_arg)

    def pacman_install(self, *packages: str) -> ImageSpec:
        """Install packages from Arch Linux repositories via pacman. Sorted within layer."""
        return self._with_packages(PacmanInstall, packages)

    def pacman_update(
        self, *, no_cache: bool = False, cache_bust_arg: str | None = None
    ) -> ImageSpec:
        """Bring the Arch base's packages up to date with pacman -Syu.

        ``no_cache=True`` drops the pacman cache mount and the
        ``package-cleanup.hook`` removal, chaining a same-layer ``pacman -Scc``
        instead. ``cache_bust_arg`` behaves as in :meth:`ImageSpec.apt_update`.
        """
        return self._system_update("pacman", no_cache=no_cache, cache_bust_arg=cache_bust_arg)

    def aur_install(self, *packages: str) -> ImageSpec:
        """Install packages from the AUR (Arch User Repository).

        Uses yay as the AUR helper. Requires yay installed (via run_commands or base image).
        Sorted within layer for hash stability.
        """
        return self._with_packages(AurInstall, packages)

    def zypper_install(self, *packages: str) -> ImageSpec:
        """Install packages via zypper (openSUSE). Sorted within layer."""
        return self._with_packages(ZypperInstall, packages)

    def zypper_update(
        self, *, no_cache: bool = False, cache_bust_arg: str | None = None
    ) -> ImageSpec:
        """Bring the openSUSE base's packages up to date with zypper update.

        ``no_cache=True`` drops the zypper cache mount and the repository-rewriting
        ``--keep-packages`` prelude, chaining a same-layer ``zypper clean -a``
        instead. ``cache_bust_arg`` behaves as in :meth:`ImageSpec.apt_update`.
        """
        return self._system_update("zypper", no_cache=no_cache, cache_bust_arg=cache_bust_arg)

    def yarn_install(self, *packages: str, yarn_version: str | None = None) -> ImageSpec:
        """Install npm packages globally via yarn. Requires nvm_install or base with node.

        ``yarn_version`` pins the yarn release bootstrapped with ``npm`` to an exact
        Yarn Classic ``1.x`` SemVer 2.0.0 release such as ``"1.22.22"``; omitting it
        installs the latest release. Dist-tags, ranges, partial versions, and
        non-``1.x`` releases are rejected because floating specs drift away from the
        pin and ``yarn_install()`` renders ``yarn global add`` (removed in Yarn 2+).
        With BuildKit and a statically known home and owner, the ``npm install -g``
        bootstrap mounts ``$HOME/.npm`` as a cache, so npm's ``_cacache`` stays out
        of the image layer and shares the cache with the other JS bootstraps.
        """
        return self._with_packages(
            lambda layer_packages: YarnInstall(layer_packages, yarn_version=yarn_version),
            packages,
        )

    def gem_install(self, *packages: str) -> ImageSpec:
        """Install Ruby gems. Requires Ruby in base image or installed via run_commands."""
        return self._with_packages(GemInstall, packages)

    def go_install(self, *packages: str) -> ImageSpec:
        """Install Go packages. Requires Go in base image or installed via run_commands.

        Supports version pins (``pkg@v1.2.3``) and git URLs without embedded
        credentials; a passwordless SSH username selects the remote account and
        stays allowed.
        """
        return self._with_packages(GoInstall, packages)

    def uv_pip_install(
        self,
        *packages: str,
        index_url: str | None = None,
        extra_index_url: str | Sequence[str] | None = None,
        find_links: str | Sequence[str] | None = None,
        no_deps: bool = False,
        no_build_isolation: bool = False,
        pre: bool = False,
    ) -> ImageSpec:
        """Install Python requirements with ``uv pip install``.

        Requirements may be PEP 508 specifiers and markers, local wheel or
        directory specs (``./app``, ``.[dev]``,
        ``/app/wheels/pkg-1.0-py3-none-any.whl[extra]``), and direct URL or VCS
        references. They render as exec-form argv and are sorted within the layer
        for hash stability.

        ``index_url`` and ``extra_index_url`` select the indexes uv consults;
        ``extra_index_url`` keeps the caller's order and duplicates because uv
        resolves indexes by priority. ``find_links`` adds local directories or
        HTML pages to search. ``no_deps`` and ``no_build_isolation`` map to the
        pip flags of the same name, and ``pre`` allows prereleases.

        ``index_url``, ``extra_index_url``, and URL ``find_links`` entries must be
        absolute ``http``, ``https``, or ``file`` URLs and reject embedded
        userinfo, query strings, and fragments (blocking presigned tokens and SAS
        keys). Requirement URLs reject embedded userinfo (allowing passwordless
        SSH usernames such as ``git+ssh://git@host/repo``), while query strings
        and fragments (such as ``#sha256=`` or ``#subdirectory=``) pass through
        verbatim into the rendered Dockerfile and :meth:`content_hash` — do not
        put presigned wheel URLs with secret query tokens directly in requirements.
        """
        return self._with_python_packages(
            UvPipInstall,
            "uv_pip_install",
            packages,
            index_url=index_url,
            extra_index_url=extra_index_url,
            find_links=find_links,
            no_deps=no_deps,
            no_build_isolation=no_build_isolation,
            pre=pre,
        )

    def uv_sync(
        self,
        *,
        locked: bool | None = None,
        frozen: bool = False,
        no_dev: bool = False,
        no_install_project: bool = False,
        no_install_workspace: bool = False,
        no_editable: bool = False,
        no_cache: bool = False,
        compile_bytecode: bool = False,
        active: bool = False,
        group: str | Sequence[str] | None = None,
        only_group: str | Sequence[str] | None = None,
        no_group: str | Sequence[str] | None = None,
        extra: str | Sequence[str] | None = None,
        all_extras: bool = False,
        package: str | Sequence[str] | None = None,
        all_packages: bool = False,
        mounts: Sequence[RunMount] = (),
    ) -> ImageSpec:
        """Install the project's locked dependencies with ``uv sync``.

        Copy ``pyproject.toml`` and ``uv.lock`` into the image, ``workdir()``
        into that directory, then call this method. The layer renders one
        exec-form ``RUN ["uv", "sync", ...]``, so it is unaffected by an active
        ``SHELL``.

        ``uv`` is never bootstrapped here: take it from the base image,
        :meth:`add_python`, ``copy_from_image("ghcr.io/astral-sh/uv:...",
        "/uv", "/bin/uv")``, or ``BindMount(..., from_image=...)``. Official
        ``python:*-slim`` images ship no ``uv`` and let uv download its own
        interpreter, so add ``.env({"UV_PYTHON_DOWNLOADS": "never"})`` when the
        build must not reach the network for a Python toolchain. Pass
        ``active=True`` to sync into an existing virtual environment such as
        :meth:`add_python`'s ``/opt/venv`` rather than the project's ``.venv``.

        With BuildKit and a statically known home directory the layer mounts
        ``$HOME/.cache/uv`` as a build cache and syncs with
        ``--link-mode=copy`` and an explicit ``--cache-dir`` pointing at that
        mount, keeping the package cache out of the image layer even when
        ``UV_CACHE_DIR`` or ``XDG_CACHE_HOME`` is set. Without a usable cache
        (portable rendering, an unknown non-root user, or ``create_home=False``
        without a home) it passes ``--no-cache`` instead. A caller
        ``CacheMount`` on that same directory replaces the derived mount, so its
        ``id``, ``sharing``, and ownership win without duplicating the target.
        ``no_cache=True`` skips the cache even when it is available, so a
        non-editable install (``no_editable=True``) that follows a copied
        source tree cannot reuse a stale cached wheel for a local package whose
        manifest did not change. It is not a general ``--reinstall``: the
        target ``.venv`` keeps its installed dependencies and only the
        project's build steps run again without the cache.

        In a uv workspace, ``uv sync`` installs the root project by default, and
        a virtual workspace root (one with no project of its own) installs every
        member. Narrow that set with ``package`` (``--package``) or request all
        of it explicitly with ``all_packages`` (``--all-packages``). Both are
        independent of ``no_install_workspace`` and ``no_install_project``: a
        two-stage non-editable workspace build installs the selected members'
        dependencies first (``no_install_workspace=True``) and then their wheels
        from the copied source trees.

        Args:
            locked: Require ``uv.lock`` to be up to date (``--locked``). ``None``
                (default) keeps that check unless ``frozen`` is set; ``False``
                passes ``--no-locked`` and ``--no-frozen`` so uv can update the
                lockfile even when the image sets ``UV_LOCKED`` or ``UV_FROZEN``.
            frozen: Use the lockfile exactly as written (``--frozen``) without
                checking it, which implies ``locked=False`` and conflicts with
                ``locked=True``.
            no_dev: Skip the development dependency group (``--no-dev``).
            no_install_project: Install dependencies without the project itself
                (``--no-install-project``).
            no_install_workspace: Skip workspace members
                (``--no-install-workspace``).
            no_editable: Install workspace packages without editable installs
                (``--no-editable``).
            no_cache: Bypass uv's persistent cache (``--no-cache``) and omit the
                derived ``$HOME/.cache/uv`` cache mount, so a non-editable local
                package whose source changed is rebuilt instead of reinstalled
                from a stale cached wheel. Unlike :meth:`build`'s ``no_cache``,
                it affects only this sync and does not bypass Docker's layer
                cache; as a layer option, it changes the content hash and tag
                (even when portable or unknown-home rendering already emits
                ``--no-cache``). It is not a ``--reinstall``: dependencies
                already present in the target ``.venv`` stay installed.
                Build-backend setup is uncached too, so a backend not bundled
                with uv may need to be downloaded for each build. Conflicts with
                a ``CacheMount`` on the active user's uv cache directory
                (``$HOME/.cache/uv``).
            compile_bytecode: Compile Python files to bytecode
                (``--compile-bytecode``).
            active: Sync into the active virtual environment (``--active``)
                instead of a project ``.venv``.
            group: Dependency groups to add to the default groups (``--group``).
            only_group: Install only these dependency groups (``--only-group``);
                conflicts with ``group``.
            no_group: Dependency groups to leave out (``--no-group``).
            extra: Extras of the project to install (``--extra``).
            all_extras: Install every declared extra (``--all-extras``);
                conflicts with ``extra``.
            package: Workspace members to sync for (``--package``), as a single
                name or a sequence of names using each member's declared
                ``[project] name`` (not its directory path). Names are validated
                against the PEP 508/735 grammar and preserve their exact
                spelling without PEP 503 folding (making spelling
                hash-significant); sorting and deduplication make order and
                duplicates irrelevant to the argv and content hash. Conflicts
                with ``all_packages``.
            all_packages: Sync every package in the workspace
                (``--all-packages``); conflicts with a non-empty ``package``.
            mounts: BuildKit mounts attached to the ``RUN``, rendered in caller
                order. They behave as they do in :meth:`run_commands`: cache and
                secret mounts inherit the active non-root user's ownership
                unless ``uid``/``gid`` is set, a bind mount's host source is
                hashed when attached unless the spec sets ``hash_copies=False``
                and staged by :meth:`build`, and a bind or secret mount requires
                BuildKit.

        Raises:
            ValueError: If a flag is not a bool, a group, extra, or workspace
                package name is not a valid PEP 508/735 name, a uv conflict is
                requested, or a mount field or source combination is invalid.
                Rendering also rejects ``no_cache=True`` together with a
                ``CacheMount`` on the active user's uv cache directory.
            TypeError: If a group, extra, workspace package, or ``mounts``
                value has the wrong container shape, or a mount is not a
                :class:`CacheMount`, :class:`SecretMount`, or
                :class:`BindMount`.
            FileNotFoundError: If a host bind source does not exist when its
                content is hashed.
        """
        return self._prepare_run_mounts(
            mounts,
            method="uv_sync",
            build_layer=lambda prepared: UvSync(
                locked=locked,
                frozen=frozen,
                no_dev=no_dev,
                no_install_project=no_install_project,
                no_install_workspace=no_install_workspace,
                no_editable=no_editable,
                no_cache=no_cache,
                compile_bytecode=compile_bytecode,
                active=active,
                group=validate_python_names(group, field="uv_sync group"),
                only_group=validate_python_names(only_group, field="uv_sync only_group"),
                no_group=validate_python_names(no_group, field="uv_sync no_group"),
                extra=validate_python_names(extra, field="uv_sync extra"),
                all_extras=all_extras,
                package=validate_python_names(package, field="uv_sync package"),
                all_packages=all_packages,
                mounts=prepared,
            ),
        )

    def pip_install(
        self,
        *packages: str,
        index_url: str | None = None,
        extra_index_url: str | Sequence[str] | None = None,
        find_links: str | Sequence[str] | None = None,
        no_deps: bool = False,
        no_build_isolation: bool = False,
        pre: bool = False,
    ) -> ImageSpec:
        """Install Python requirements with ``pip install``.

        Requirements, options, and URL validation rules behave as in
        :meth:`uv_pip_install`, with ``pre`` rendering pip's ``--pre`` flag.
        ``index_url``, ``extra_index_url``, and URL ``find_links`` entries reject
        embedded userinfo, query strings, and fragments; requirement URLs reject
        embedded userinfo (allowing passwordless SSH usernames) while preserving
        query strings and fragments verbatim, so do not put presigned wheel URLs
        with secret query tokens directly in requirements.
        """
        return self._with_python_packages(
            PipInstall,
            "pip_install",
            packages,
            index_url=index_url,
            extra_index_url=extra_index_url,
            find_links=find_links,
            no_deps=no_deps,
            no_build_isolation=no_build_isolation,
            pre=pre,
        )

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
        such as ``arg("SUB", "$BASE/app", expand=True)``; references then
        resolve from an ``ARG`` default, a preceding ``ENV``, a value passed to
        ``build(build_args=...)``, or ``--build-arg`` passed to an external
        builder via :meth:`to_dockerfile`. This is also the explicit declaration
        that brings a :meth:`global_arg` into a stage's scope, because Docker
        resets ``ARG`` scope at ``FROM``; a global declaration is never injected
        into a stage. Build arguments are not a secret channel: Docker records
        them in image history and provenance, so keep credentials out of
        ``arg()`` and ``build_args=`` and use a
        :class:`SecretMount` with an external ``--secret`` instead.
        """
        return self._with(Arg(name=name, default=default, expand=expand))

    def global_arg(
        self,
        name: str,
        default: str | None = None,
        *,
        expand: bool = False,
    ) -> ImageSpec:
        """Declare a file-global build argument before the first ``FROM`` (``ARG``).

        A global ``ARG`` renders once at the top of the Dockerfile, after
        ``# syntax=`` and any ``header``, and is shared by every stage the file
        emits. Docker resets in-stage ``ARG`` scope at ``FROM``, so a stage that
        uses the value still declares it with :meth:`arg`; a global declaration
        is never injected into a stage. Use :meth:`arg` for an argument one
        stage consumes.

        ``default`` and ``expand`` behave exactly as they do for :meth:`arg`,
        including ``$`` escaping. A name declared anywhere in the stage graph
        with a different default or expansion raises ``ValueError`` when the
        graph is collected, so the file always has one definition per name.

        Build arguments are not a secret channel: Docker records them in image
        history and provenance, so keep credentials out of a global ``ARG``
        default and use a :class:`SecretMount` with an external ``--secret``
        instead. The prelude participates in the root ``content_hash()``, so
        changing a global ``ARG`` invalidates every target that renders this
        spec.
        """
        updated = replace(
            self,
            global_args=(*self.global_args, Arg(name=name, default=default, expand=expand)),
            _projected_global_args=(),
        )
        updated._collect_stages()
        return updated

    def label(self, labels: Mapping[str, str], *, expand: bool = False) -> ImageSpec:
        """Attach OCI image metadata labels (``LABEL``).

        Keys are validated against an OCI-compatible allowlist (alphanumeric
        segments separated by ``.``, ``_``, ``-``, or ``/``), rejected when they
        start with the reserved ``containerspec`` prefix (case-insensitively),
        and sorted deterministically for hash stability. Values are validated like
        other Dockerfile directives and rendered double-quoted with ``\\`` and
        ``"`` escaped. By default (``expand=False``) ``$`` characters are also
        escaped so values survive build-time substitution intact; pass
        ``expand=True`` to leave ``$VAR`` / ``${VAR}`` references intact for
        ``ARG``-backed metadata such as ``GIT_SHA`` or ``BUILD_VERSION``.
        References then resolve from an ``ARG`` default, a preceding ``ENV``, a
        value passed to ``build(build_args=...)``, or ``--build-arg`` passed to
        an external builder via :meth:`to_dockerfile`.

        Labels participate in ``content_hash()``. To embed a spec's hash as a
        version label without recursion, compute the hash on the unlabeled spec
        first::

            base = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("httpx")
            df = base.label({"org.opencontainers.image.version": f"sha-{base.content_hash()[:16]}"}).to_dockerfile()

        Do not use ``.label()`` as secret storage: label values are stored in
        plain text in image metadata and saved debug Dockerfiles. Sensitive
        label values are still redacted from build diagnostics, matching the
        exact rendered directive either way.
        """
        return self._with(Label(labels=labels, expand=expand))

    def comment(self, text: str | Sequence[str]) -> ImageSpec:
        """Attach presentation-only rationale to the instruction that follows.

        The lines render directly above the instruction this call precedes in the
        fluent chain, so the reason reads next to the step it explains::

            spec = (
                ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
                .comment("Build tooling only; dropped from the runtime image.")
                .apt_install("build-essential")
                .comment(["Runtime dependencies.", "Pinned through the lockfile."])
                .uv_pip_install("httpx")
            )

        Consecutive calls attach contiguously to the same slot. A comment attached
        after the last layer stays at the end of the stage, documenting the
        image's final state instead of being dropped, and attaches to the next
        instruction if another layer is chained later. ``text`` is a ``str`` or a
        sequence of lines, normalized exactly like a ``to_dockerfile()`` header:
        blank lines become a bare ``#``, lines already starting with ``#`` are
        kept, and every other line is prefixed with ``# ``. A line that would
        declare a parser directive (``syntax=``, ``escape=``, ``check=``) is
        rejected.

        Comments survive ``to_dockerfile(comments=False)``, which suppresses only
        the generated ``# method(...)`` annotations, and they are never part of
        ``content_hash()``, ``tag()``, ``build()``, the canonical payload, or a
        build-context Dockerfile. Comment metadata is excluded from spec equality,
        so identical stages differing only in comments deduplicate to one emitted
        stage and the first emitted comment wins.
        """
        lines = validate_comment(text, field="comment")
        slot = len(self.layers)
        attached = list(self._layer_comments)
        if attached and attached[-1][0] == slot:
            attached[-1] = (slot, (*attached[-1][1], *lines))
        else:
            attached.append((slot, lines))
        return replace(self, _layer_comments=tuple(attached))

    def run_commands(self, *commands: str, mounts: Sequence[RunMount] = ()) -> ImageSpec:
        """Chain commands into one ``RUN`` layer, optionally with BuildKit mounts.

        Multiple commands render as a single ``RUN cmd1 && cmd2`` (preserving
        order); call ``.run_commands(...)`` again for a separate ``RUN`` layer.

        A command may not carry a raw ``--mount`` or ``--mount=...`` option in
        its leading Dockerfile ``RUN`` option region, for example
        ``--mount=type=cache,... make`` or ``--network=none --mount=... make``.
        Those raw flags would reach the builder without validation, hashing,
        staging, or digest pinning, so pass typed mounts through ``mounts=``
        instead. An ordinary command that mentions ``--mount`` after its
        program name, such as ``echo --mount=foo`` or ``mount --bind /a /b``, is
        unaffected.

        Args:
            commands: One or more non-blank command strings, chained with ``&&`` in
                caller order.
            mounts: BuildKit mounts to attach to the ``RUN``, rendered in the order
                given before the commands. A :class:`CacheMount` persists a
                directory across builds and is omitted from portable
                (``buildkit=False``) output; a :class:`SecretMount` makes a
                caller-supplied build secret available at ``/run/secrets/<id>``
                and makes portable rendering raise ``ValueError``.
                A :class:`BindMount` exposes host files, an earlier build stage,
                or another image to this one command without baking them into a
                layer; a host source is hashed when the mount is attached unless
                the spec sets ``hash_copies=False``, and its content is staged
                into the build context by :meth:`build`.
                Bind mounts require BuildKit, so portable rendering raises
                ``ValueError`` rather than silently dropping the mount.
                :meth:`build` does not forward build secrets and raises
                ``ValueError`` when any stage it reaches contains a
                :class:`SecretMount`; render with :meth:`to_dockerfile` and pass
                the secret externally with ``docker buildx build --secret id=<id>,src=<file>`` or
                ``buildah build --secret id=<id>,src=<file>``. Cache and secret
                mounts inherit the active non-root user's ownership when its
                numeric identity is known, unless ``uid``/``gid`` is set
                explicitly. Without explicit ownership, an unknown non-root user
                omits a cache mount, while a secret mount raises ``ValueError`` at
                render time unless a world-readable ``mode`` (such as
                ``"0444"``) is set.

        Raises:
            ValueError: If called with no commands, a command is invalid, a command
                carries a raw ``--mount`` option, or a mount field or source
                combination is invalid.
            TypeError: If a mount is not a :class:`CacheMount`,
                :class:`SecretMount`, or :class:`BindMount`, or ``mounts`` is not
                a sequence.
            FileNotFoundError: If a host bind source does not exist when its
                content is hashed.
        """
        return self._prepare_run_mounts(
            mounts,
            method="run_commands",
            build_layer=lambda prepared: RunCommands(commands=commands, mounts=prepared),
        )

    def run_script(
        self,
        script: str,
        *,
        shell: str | Sequence[str] | None = None,
        mounts: Sequence[RunMount] = (),
    ) -> ImageSpec:
        """Run a multiline shell script as one ``RUN`` layer.

        BuildKit runs the body as a quoted heredoc, so newlines, indentation,
        comments, blank lines, quoting, and ``$VAR`` references reach the shell
        exactly as written instead of being chained with ``&&`` and re-quoted.
        Multi-line shell scripts follow ordinary shell exit-status rules rather
        than ``&&`` chaining; add ``set -eu`` at the top for fail-fast
        execution. With BuildKit, a body whose first line is a ``#!`` shebang
        runs under that interpreter. Portable (``buildkit=False``) output has
        no heredoc syntax, so it hands the same body to the active shell (the
        one selected by :meth:`shell`, or ``/bin/sh -c``) and rejects a shebang
        script when ``shell=None``, because the classic builder treats the
        shebang as a comment and never starts the interpreter it names.

        Args:
            script: The script body. Indentation and blank lines are preserved;
                a trailing newline is added when absent, so a script written with
                or without its final newline hashes and renders identically. LF
                and tab are allowed; NUL, CR, other control characters, and
                Unicode line separators are rejected.
            shell: The interpreter argv that reads the script from stdin, for
                example ``"python3"`` or ``["/bin/bash", "-euo", "pipefail"]``.
                A ``str`` is a one-argument argv. ``None`` (default) uses the
                active shell from :meth:`shell`, including one inherited from a
                parent stage; an explicit ``shell=`` selects the stdin interpreter instead.
            mounts: BuildKit mounts attached to the ``RUN``, rendered in caller
                order. They behave much like the mounts accepted by
                :meth:`run_commands`: cache and secret mounts inherit the active
                non-root user's ownership unless ``uid``/``gid`` is set, a
                :class:`CacheMount` is omitted from portable output, and a
                :class:`SecretMount` requires BuildKit because :meth:`build` does
                not forward build secrets. A :class:`BindMount` exposes host
                files, an earlier build stage, or another image to this script;
                host content is hashed when the mount is attached unless the
                spec sets ``hash_copies=False``, and bind mounts require
                BuildKit.

        Raises:
            TypeError: If ``shell`` is a bare ``bytes``/``bytearray``/``memoryview``
                or not a sequence, if ``mounts`` is not a sequence, or if a mount is not a
                :class:`CacheMount`, :class:`SecretMount`, or :class:`BindMount`.
            ValueError: If ``script`` is not a ``str``, is blank, or carries a
                character that would corrupt the heredoc (``SpecValidationError``),
                if ``shell`` is empty or names an invalid executable, or if a mount
                field or source combination is invalid.
            FileNotFoundError: If a host bind source does not exist when its
                content is hashed.
        """
        return self._prepare_run_mounts(
            mounts,
            method="run_script",
            build_layer=lambda prepared: RunScript(
                script=script,
                shell=validate_run_script_shell(shell),
                mounts=prepared,
            ),
        )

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
                selected yet (with an actionable message mentioning ``switch=False``
                when an earlier ``.user(..., switch=False)`` created an account without
                activating it), or if the active user has no statically known numeric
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
        switch: UserSwitch = True,
        system: bool = False,
        on_conflict: UserConflictPolicy = "error",
    ) -> ImageSpec:
        """Create a non-root user and switch to it (or defer with ``switch=False``).

        Args:
            uid: User ID.
            gid: Group ID.
            name: Username (also used for group name and default home directory).
            alpine: Set True for Alpine/BusyBox-based images (uses addgroup/adduser -D
                instead of groupadd/useradd). Inferred automatically if .apk_install()
                precedes this layer, but set explicitly if .user() comes before any
                package install on an Alpine base.
            create_home: Create the home directory (default True). Pass False for
                hardened accounts that must not own a home directory. When creating
                an account, ``home`` is still recorded in ``/etc/passwd`` (driving
                runtime ``$HOME``); reuse leaves an existing entry untouched, though
                direct reuse (``switch=True``) still emits ``ENV HOME`` pointing at
                the requested effective home without creating it unless an
                ``ENV HOME`` is already active. In either
                case, render-time optional home cache mounts are omitted,
                ``uv_pip_install()`` and ``uv_sync()`` render ``--no-cache``,
                ``pnpm_install_lockfile()`` omits its store cache mount and
                ``--store-dir`` unless an explicit ``store_dir=`` is passed
                (which keeps the BuildKit cache mount because the account's
                numeric identity is known, and an active literal
                ``ENV XDG_CACHE_HOME`` still mounts the metadata cache),
                ``BuiltImage.hf_home`` stays ``None`` (unless ``ENV HF_HOME`` has a
                statically known literal value), and installers that
                render the home path (``add_python()``, ``nvm_install()``,
                ``pnpm_install()``, ``pnpm_setup()``, ``uvx_install()``, ``rust_install()``,
                ``brew_install()``) fail fast. To opt back in after provisioning a
                writable directory outside ``.user()``, either record the matching
                ``home=`` on ``.user(..., create_home=False, home="/var/lib/app")``
                and call ``.chown("/var/lib/app").switch_user("app", home="/var/lib/app")``,
                or set ``.env({"HOME": "/var/lib/app"})`` before
                ``.switch_user("app", home="/var/lib/app")``.
            home: Absolute container path used as the account's effective home.
                Defaults to ``/home/<name>``. Creation records it in ``/etc/passwd``;
                reuse leaves an existing entry unchanged, with direct reuse emitting
                a matching ``ENV HOME`` unless one is already active. When
                ``create_home=False``, render-time caches
                and home-dependent installers ignore this path until it is
                provisioned and opted into via ``switch_user(..., home=...)``.
            shell: Absolute container path to the account's login shell, for example
                ``/usr/sbin/nologin``. Defaults to the distro's choice.
            switch: How to spell the emitted ``USER`` directive (default ``True``).
                ``True`` and the ``"numeric"`` alias both emit ``USER uid:gid``, which
                keeps the numeric identity that BuildKit mounts and ``BuiltImage.uid``
                already follow. Pass ``"name"`` to emit ``USER <name>`` for tooling
                that reads ``Config.User`` as an account name; the renderers restore
                that name after every ``.chown()`` root sandwich, both in this stage
                and in downstream ``from_stage()`` stages, while numeric ownership and
                metadata stay unchanged. Kubernetes treats ``runAsNonRoot: true``
                without an explicit ``runAsUser`` as a startup check that a named
                ``USER`` cannot satisfy, so deploy with both set. ``"name"`` is
                rejected with ``on_conflict="reuse"`` (the reused account may have a
                different name) and with an all-digit name (Docker parses that as a
                uid). Pass ``switch=False`` to create and register the account without
                leaving the active user: the ``RUN`` line emits group/user creation
                only, and a later ``.switch_user(name)`` (or numeric ``"uid:gid"``,
                which is required for ``on_conflict="reuse"``) activates the account
                for ownership resolution, cache mounts, and ``BuiltImage.uid`` /
                ``BuiltImage.hf_home``. After initial root with no user selected, bare
                ``.chown()`` fails eagerly and names ``switch=False``; an earlier active
                user remains valid for ownership resolution.
            system: Create a system account (default False). Renders
                ``groupadd -r``/``useradd -r`` on shadow-utils distros and
                ``addgroup -S``/``adduser -S`` once the spec knows the base is Alpine
                (``alpine=True``, ``from_registry(..., distro="alpine")``, or a
                preceding ``.apk_install()``). ``uid`` and ``gid``
                are used verbatim, so pass conventional system-range values such as
                ``999`` yourself; they are never rewritten. Requires a distro profile
                that defines the pure creation templates (all built-in profiles do);
                a custom profile without them raises ``SpecValidationError``.
            on_conflict: What to do when the base image already occupies ``uid``/
                ``gid`` (default ``"error"``, which fails closed). Pass ``"reuse"``
                to accept the existing account: a pure-POSIX preflight scans
                ``/etc/group`` and ``/etc/passwd`` completely before any mutation,
                reuses the group and user that already own ``gid``/``uid`` (which may
                carry a different name), and creates only what is missing. The
                requested ``shell=`` must match an existing account's shell, while
                ``shell=None`` preserves it. With ``switch=True`` the layer also
                emits ``ENV HOME`` for the account's effective home unless an
                ``ENV HOME`` is already active (even with ``create_home=False``,
                without creating that directory, while home caches and
                ``BuiltImage.hf_home`` stay disabled). With ``switch=False`` neither
                ``USER`` nor ``ENV HOME`` is emitted, and activating the account
                later requires its numeric id (``.switch_user("{uid}:{gid}")``)
                because the reused account's name is not known at render time.
                Compose with ``system=True`` to create a missing service account
                while still reusing an existing one.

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
                switch=switch,
                system=system,
                on_conflict=on_conflict,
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

        An account created with ``.user(..., on_conflict="reuse", switch=False)``
        must be activated by its numeric id (``switch_user("{uid}:{gid}")``): the
        reused account's name is not known at render time. Switching to the
        requested name raises ``ValueError`` with that guidance. Because the reused
        ``/etc/passwd`` entry's home is unknown, pass ``home=`` only together with a
        matching ``.env({"HOME": ...})`` (or rely on an earlier one); otherwise
        rendering fails closed instead of assuming the requested path is the
        runtime ``$HOME``.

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

    def stopsignal(self, signal: str | int) -> ImageSpec:
        """Set the signal the runtime sends to stop the container (``STOPSIGNAL``).

        Docker and Podman send this signal first when stopping the container and
        only escalate to ``SIGKILL`` after the grace period, so it must match the
        signal the wrapped process handles for a graceful shutdown (``SIGQUIT``
        for nginx, ``SIGINT`` for JVM and Python applications).

        Args:
            signal: A Linux signal name such as ``"SIGTERM"`` or ``"term"``, or a
                signal number between 1 and 64. Names are case-insensitive, an
                optional single ``SIG`` prefix is normalized, and the real-time
                spellings ``"RTMIN"``, ``"RTMIN+1"`` through ``"RTMIN+15"``,
                ``"RTMAX-14"`` through ``"RTMAX-1"``, and ``"RTMAX"`` are
                accepted. Names and numbers are never cross-mapped, so ``9``
                renders ``STOPSIGNAL 9`` while ``"KILL"`` renders
                ``STOPSIGNAL SIGKILL``.

        Raises:
            ValueError: If ``signal`` is a boolean, an out-of-range number, or not
                a known Linux signal name (including ``"SIG"`` alone, a
                ``"SIGSIGTERM"`` double prefix, or a non-ASCII lookalike).
        """
        return self._with(Stopsignal(signal=validate_stopsignal(signal)))

    def shell(self, commands: Sequence[str]) -> ImageSpec:
        """Override the shell for later shell-form instructions (``SHELL``).

        The directive applies to every subsequent shell-form ``RUN``, ``CMD``,
        and ``ENTRYPOINT``, including commands and scripts emitted by
        :meth:`run_commands` and :meth:`run_script`. The built-in layers that
        emit POSIX shell syntax (:meth:`add_python`,
        :meth:`chown`, and :meth:`user`) are insulated from any :class:`Shell`
        layer declared in this spec or an ancestor stage: they keep running
        under ``/bin/sh`` so a non-POSIX shell cannot break them (a base
        image's own ``Config.Shell`` is not inspected).

        Args:
            commands: The shell argv, for example
                ``["/bin/bash", "-euo", "pipefail", "-c"]`` or
                ``["cmd.exe", "/S", "/C"]``. The final argument must consume
                the command string (such as ``"-c"`` or ``"/C"``). It renders
                as a JSON exec-form array, so element content needs no quoting.

        Raises:
            TypeError: If ``commands`` is ``None``, a bare
                ``str``/``bytes``/``bytearray``/``memoryview``, or not a sequence.
            ValueError: If ``commands`` is empty, an element is not a ``str``,
                the executable is blank, or an element contains a control
                character, a Unicode line separator, or a lone surrogate.
        """
        return self._with(Shell(commands=validate_shell_commands(commands)))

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
        normalized_cmd: str | tuple[str, ...] | None
        if cmd is None or isinstance(cmd, str):
            normalized_cmd = cmd
        else:
            normalized_cmd = cast(
                tuple[str, ...],
                validate_sequence(
                    cmd, requirement="healthcheck() cmd must be a str or a sequence of str"
                ),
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
        chmod: str | None = None,
        parents: bool = False,
        ignore: Sequence[str] | None = None,
        context_dir: str | os.PathLike[str] | None = None,
    ) -> ImageSpec:
        """Copy one or more files or directories into the image (COPY).

        A sequence of two or more sources renders ``COPY s1 s2 ... <dest>``,
        where ``dest`` must be a directory ending in ``/`` — ``docker build``
        treats any other destination as a single file name and rejects the
        copy. Single-source destinations have no such rule unless ``parents`` is
        set.

        ``parents=True`` renders ``COPY --parents``: every source keeps its own
        relative directory chain under ``dest`` instead of being flattened into
        it. That is what copies a set of monorepo workspace manifests without
        same-named files colliding, and a glob source expands to exactly those
        manifests when ``copy()`` is called::

            repo = Path("path/to/monorepo")
            spec = spec.copy(
                "packages/*/pyproject.toml", "/app/", context_dir=repo, parents=True
            )

        Auto-hashed glob sources expand deterministically into sorted literal
        paths, so ``content_hash()``, ``tag()``, ``to_dockerfile()``, and
        ``build()`` all see the snapshot a manual, ordered enumeration would have
        produced. ``*`` and ``?`` stay inside one path segment, ``[abc]`` and
        ``[a-z]`` match one character, a whole-segment ``**`` matches across
        directories, and a trailing ``/`` matches directories only. Each source is
        resolved and statted under its literal spelling first, so a real file or
        directory whose name contains ``*``, ``?``, or ``[`` stays that literal
        source; only a missing spelling carrying one of those characters expands,
        and a glob that matches nothing raises ``FileNotFoundError``. Matches keep
        the caller's source order and sort by relative path within each glob, and a
        path matched twice is copied once. A literal or matched source that is a
        symlink, and a literal-prefix directory whose symlink leaves the context, raise
        ``ValueError``; symlinked directories found through a wildcard are never
        followed. ``parents=False``, :meth:`copy_from_stage`,
        :meth:`copy_from_image`, and an explicit ``content_hash=`` stay strictly
        literal, so a glob spelling there names one path and keeps its
        Dockerfile-only meaning.

        On a cache-miss build, when ``build()`` stages a glob-expanded layer, it
        re-runs the recorded source patterns and raises ``ValueError`` if the
        matched paths changed after construction (warm cache hits return the
        cached artifact for the construction-time hash without staging or disk
        I/O). Without ``context_dir=``, glob revalidation (like literal copy
        staging) resolves relative to the working directory at build time; pass
        ``context_dir=`` for working-directory-independent builds. Changes to
        matched file contents or modes are caught by the staged-byte verification
        described below.

        Because each source carries its relative parents, ``dest`` must end in
        ``/`` even for a single source, and every source must name a relative path
        below the context root: a leading ``/``, ``..`` segments, internal or
        trailing ``.`` segments, and the context root itself (``.``/``./``) are
        rejected at construction. A leading ``./`` stays valid. The parent
        directories are part of image identity, so the same bytes at
        ``packages/a/pyproject.toml`` and ``packages/b/pyproject.toml`` produce
        different hashes; so does each preserved directory's mode, because
        BuildKit copies those directories into the image with it.

        ``COPY --parents`` is BuildKit-only: :meth:`to_dockerfile` promotes an
        omitted ``syntax=`` to ``docker/dockerfile:1.20``, the first frontend
        where it is stable, and ``buildkit=False`` rendering raises ``ValueError``.

        ``context_dir`` resolves every source against an explicit host root, so a
        monorepo service or per-repository context can be copied without changing
        the process working directory or rewriting relative paths. It defaults to
        the spec's ``from_registry()``/``from_stage()`` root and a per-call value
        overrides it for this layer only. Relative sources — including ``"."`` for
        the root itself — are joined to that root; absolute sources and lexical
        ``..`` segments are rejected at construction, before any disk access.
        Existence, directory-ness, and symlink containment are checked only when
        sources are read, so an explicit ``content_hash=`` stays fully disk-free.
        A symlinked source, or a symlinked intermediate directory that resolves
        outside the root, raises ``ValueError``; the root itself may be a symlink.

        With hashing enabled, the source content is hashed and included in the
        canonical payload for cache busting. The hash covers source content, kind, and the name
        each file contributes to the image, but never the host parent directory
        a source happens to live in — nor, with ``context_dir``, the root the
        source was resolved from — so identical inputs staged from a fresh
        scratch directory per run share a cache key, while distinct file
        basenames still produce distinct ones. Three modes:

        1. Local source exists: ``copy("./app.py", "/app/app.py")`` — hashes the
           file or directory content automatically, and ``build()`` re-verifies the
           staged bytes against that hash.
        2. Caller provides the hash: ``copy("./artifact.tar", "/app/artifact.tar",
           content_hash="sha256:...")`` — skips construction-time hashing for
           pre-computed digests, large trees, or Dockerfile-only rendering.
           ``content_hash()``, ``tag()``, and ``to_dockerfile()`` then never touch
           the disk. The supplied hash is trusted rather than recomputed at build
           time, but a cache-miss ``build()`` still stages every source, so each path
           must exist locally for that export.

        3. Spec-wide disk-free rendering: ``hash_copies=False`` is the same escape
           hatch for every copy at once: an auto-hashed call behaves exactly like an
           explicit ``content_hash=""``, so construction never reads the host
           filesystem and the rendered instruction, canonical payload, and content
           hash match the manual spelling. Eager argument validation still runs, an
           explicit ``content_hash=`` still wins. Source edits do not bust identity,
           so a warm cache hit can return the earlier artifact without staging them.
           A cache-miss ``build()`` still stages local sources, so paths must exist
           and a raw glob must be replaced with the literal paths it should match.

        Optional ``ignore`` filters entries inside copied directories using
        segment-aware glob patterns (e.g.
        ``["__pycache__", "*.pyc", "node_modules/", "sub/*.tmp", "dist/**"]``).
        ``ignore`` applies only to directory sources and raises ``ValueError``
        when every source is a non-directory (at construction time when
        auto-hashing, or at build-context staging time when ``content_hash=`` is
        supplied or the spec sets ``hash_copies=False``). Glob sources expand
        first, so ``ignore`` filters each expanded
        directory source. Multi-source copies that mix directories and regular
        files filter the directories and copy explicitly named files verbatim.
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
        targets that escape the tree, targets whose resolved intermediate
        prefixes leave the copied directory even if the final target re-enters it
        (such as ``a -> .`` with ``link -> a/../<copied dir name>/file.txt``),
        and symlinked copy sources raise ``ValueError``, because the build
        context would otherwise link outside itself. Pass the resolved target
        path (or its parent directory) instead of a symlink source.

        Invalid arguments fail before any disk access: a non-``str``
        ``content_hash``, an invalid ``src``/``dest``/``chown``/``chmod``, an
        invalid ``context_dir``, or a malformed ``ignore`` pattern raises
        ``ValueError`` (a wrong container shape raises ``TypeError``) even for
        sources that do not exist yet.
        ``content_hash`` itself stays opaque — it is never parsed as an OCI
        digest. ``chmod`` takes three or four octal digits (``"755"``,
        ``"0755"``), is canonicalized to the four-digit form, and renders
        ``COPY --chmod=0755``; it requires BuildKit, so ``buildkit=False``
        rendering raises ``ValueError``.

        With hashing enabled, if a file doesn't exist AND no ``content_hash`` is
        provided, raises ``FileNotFoundError`` with a clear message; an auto-hashed
        ``parents=True``
        glob that matches nothing raises ``FileNotFoundError`` naming that pattern.
        A ``hash_copies=False`` spec never reads sources at construction, so those
        failures surface when ``build()`` stages the sources.
        """
        ignore_patterns = normalize_ignore_patterns(ignore, label="copy()", field="copy")

        normalized_src = _normalize_copy_src(src, method="copy")
        # A disk-free spec skips every host read below while keeping the same
        # syntactic validation, producing the layer an explicit
        # ``content_hash=""`` would have produced.
        auto_hashed = self.hash_copies and content_hash is None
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
            chmod=chmod,
            parents=parents,
            context_dir=(
                self.context_dir
                if context_dir is None
                else validate_context_dir(context_dir, field="copy() context_dir")
            ),
        )
        if not auto_hashed:
            return self._with(layer)
        if parents:
            expansion = expand_copy_source_globs(layer.src_paths, context_dir=layer.context_dir)
            if expansion.expanded:
                layer = replace(
                    layer,
                    src=_normalize_copy_src(expansion.paths, method="copy"),
                    source_patterns=layer.src_paths,
                )
        if ignore_patterns:
            ensure_ignore_has_directory(layer.src_paths, context_dir=layer.context_dir)
        try:
            source_hash = hash_copy_sources(
                layer.src_paths,
                ignore=ignore_patterns,
                context_dir=layer.context_dir,
                parents=parents,
            )
        except FileNotFoundError as exc:
            missing = exc.args[0] if exc.args else f"copy() source '{src}' does not exist."
            if not parents and any(has_glob_meta(path) for path in layer.src_paths):
                raise FileNotFoundError(
                    f"{missing} Glob sources are only expanded for auto-hashed "
                    "copy(..., parents=True); pass parents=True, list the literal paths, "
                    "or pass content_hash= explicitly. Constructing the spec with "
                    "hash_copies=False also skips host hashing."
                ) from None
            raise FileNotFoundError(
                f"{missing} "
                f"Provide a local path that exists, pass content_hash= "
                f"explicitly: copy({src!r}, {dest!r}, content_hash='sha256:...'), "
                "or construct the spec with hash_copies=False to skip host hashing."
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
        chmod: str | None = None,
        expand: bool = False,
    ) -> ImageSpec:
        """Copy from a named build stage into this image (COPY --from=<stage>).

        A multi-source copy requires ``dest`` to end in ``/``. ``docker build``
        treats any other destination as a single file name and rejects the copy.
        ``stage`` must be a ``StageSpec``; a stage name string, ``None``, or an
        ``ImageSpec`` raises ``TypeError`` before ``src``/``dest`` are validated.
        The stage name and copy fields are validated when the layer is
        constructed, before the stage graph is collected. ``chmod`` takes three
        or four octal digits and renders ``COPY --chmod=0755``; it requires
        BuildKit, so ``buildkit=False`` rendering raises ``ValueError``.

        ``expand=True`` opts ``src`` into strict ``$NAME`` / ``${NAME}``
        build-time variable expansion, for sources such as ``/app/$APP/dist``;
        the stage name and ``dest`` stay literal. Each reference resolves from
        the ``ARG`` and ``ENV`` values in scope before the copy, so declare it
        in the stage with ``arg()`` and supply a value through
        ``build(build_args=...)`` or ``--build-arg`` (omitting the in-stage
        ``arg()`` keeps ``--build-arg`` out of stage scope). BuildKit expands an
        unset variable to an empty string and collapses adjacent separators: a
        mid-path reference (``/app/$APP/dist`` -> ``/app/dist``) can fail the
        build when the shortened path does not exist, whereas a trailing
        reference (``/out/$APP`` -> ``/out/``) widens the copy to the entire
        parent directory.

        The stage's content hash is included in the canonical payload, so changes
        to the stage's spec bust the cache. Identical duplicate stages are
        deduplicated; reusing a stage name with a different spec raises
        ``ValueError``.
        """
        stage = _require_stage_spec(stage)
        normalized_src = _normalize_copy_src(src, method="copy_from_stage")
        layer = CopyFromStage(
            stage_name=stage.name,
            src=normalized_src,
            dest=dest,
            chown=chown,
            chmod=chmod,
            expand=expand,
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
        chmod: str | None = None,
        expand: bool = False,
    ) -> ImageSpec:
        """Copy files from an external image reference without registering a stage.

        Emits ``COPY --from=<image>`` in both ``buildkit=True`` and
        ``buildkit=False`` modes (or ``COPY --from=<image>@<digest>`` when
        ``pin_digest=True`` and digests are resolved via ``build()`` or passed to
        ``to_dockerfile(resolved_digests=...)``).
        This is supported by BuildKit and classic Docker (including
        ``DockerBackend``), but rejected by remote builders that disallow
        external-image ``COPY --from``.

        A multi-source copy requires ``dest`` to end in ``/``. ``docker build``
        treats any other destination as a single file name and rejects the copy.
        The image reference and copy fields are validated when the layer is
        constructed, so an invalid reference, destination, or ``chmod`` fails
        immediately. ``chmod`` takes three or four octal digits and renders
        ``COPY --chmod=0755``; it requires BuildKit, so ``buildkit=False``
        rendering raises ``ValueError``.
        An ``image`` matching a defined stage name is rejected to prevent
        stage/registry ambiguity; use ``copy_from_stage()``.

        ``expand=True`` opts ``src`` into strict ``$NAME`` / ``${NAME}``
        build-time variable expansion; the image reference and ``dest`` stay
        literal. Each reference resolves from the ``ARG`` and ``ENV`` values in
        scope before the copy, so declare it in the stage with ``arg()`` and
        supply a value through ``build(build_args=...)`` or ``--build-arg``
        (omitting the in-stage ``arg()`` keeps ``--build-arg`` out of stage
        scope). BuildKit expands an unset variable to an empty string and
        collapses adjacent separators: a mid-path reference
        (``/app/$APP/dist`` -> ``/app/dist``) can fail the build when the
        shortened path does not exist, whereas a trailing reference
        (``/out/$APP`` -> ``/out/``) widens the copy to the entire parent
        directory.
        """
        normalized_src = _normalize_copy_src(src, method="copy_from_image")
        updated = self._with(
            CopyFromImage(
                image=image,
                src=normalized_src,
                dest=dest,
                chown=chown,
                chmod=chmod,
                expand=expand,
            )
        )
        # A bare copy_from_image() image that matches a stage name is ambiguous,
        # so reject it as soon as the graph is known.
        updated._collect_stages()
        return updated

    def with_stage(self, name: str, *, comment: str | Sequence[str] | None = None) -> StageSpec:
        """Create a named build stage from this spec for use in multi-stage builds.

        ``comment`` attaches presentation-only comment lines above this stage's
        ``FROM`` and replaces any stage comment the spec already carries, while
        ``None`` keeps the one it has. Lines follow the rules in :meth:`comment`.
        """
        if comment is None:
            return StageSpec(name=name, spec=self)
        return StageSpec(
            name=name,
            spec=replace(
                self, _stage_comment=validate_comment(comment, field="with_stage() comment")
            ),
        )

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

    def pnpm_install(self, *packages: str, pnpm_version: str | None = None) -> ImageSpec:
        """Install pnpm packages globally. Requires nvm_install or base with node.

        ``pnpm_version`` pins the pnpm release bootstrapped with ``npm`` to an exact
        SemVer 2.0.0 version such as ``"9.12.0"``; omitting it installs the latest
        release. Dist-tags, ranges, and partial versions are rejected because they
        would float the build away from the pin. With BuildKit and a statically
        known home and owner, the ``npm install -g`` bootstrap mounts
        ``$HOME/.npm`` as a cache, so npm's ``_cacache`` stays out of the image
        layer and shares the cache with the other JS bootstraps.
        """
        return self._with_packages(
            lambda layer_packages: PnpmInstall(layer_packages, pnpm_version=pnpm_version),
            packages,
        )

    def pnpm_setup(
        self, pnpm_version: str | None = None, *, package_json: str | None = None
    ) -> ImageSpec:
        """Install the pnpm CLI on its own, without installing a global package.

        Use this when a later layer needs ``pnpm`` itself, for example
        :meth:`pnpm_install_lockfile`, on an image that already provides Node and
        npm. Calling :meth:`pnpm_install` instead requires at least one package
        and installs it too. A subsequent :meth:`pnpm_install` runs its own pnpm
        bootstrap, which replaces an earlier manifest-derived release unless
        ``pnpm_version=`` is passed to it; prefer :meth:`pnpm_install_lockfile`
        for project dependencies or pass ``pnpm_version=`` to
        :meth:`pnpm_install`.

        The rendered install follows the active user. As root, pnpm lands in the
        image's npm global prefix with ``PNPM_HOME=/opt/pnpm`` and both
        ``/opt/pnpm/bin`` and ``/opt/pnpm`` on ``PATH``. As a non-root user, it
        installs under ``{home}/.local`` with an explicit ``--prefix``, so it
        works on an official ``node:*-slim`` image after :meth:`user` without
        :meth:`nvm_install`, and points ``PNPM_HOME`` and ``PATH`` at that
        user's own directories (both ``PNPM_HOME/bin`` and ``PNPM_HOME``, plus
        ``{home}/.local/bin``).

        With BuildKit and a statically known home and owner, the ``npm install
        -g`` bootstrap mounts ``$HOME/.npm`` as a cache, so npm's ``_cacache``
        stays out of the image layer and shares the cache with the other JS
        bootstraps. The bootstrap always passes ``--no-fund --no-audit``.

        Args:
            pnpm_version: Exact SemVer 2.0.0 release of pnpm to install, such as
                ``"9.12.0"``. ``None`` installs the latest release.
            package_json: Path of a ``package.json`` already inside the image
                whose ``packageManager`` field names the exact pnpm release to
                install, such as ``"/app/package.json"``. A relative path
                resolves against the image's active ``WORKDIR``; the build host
                is never read. Mutually exclusive with ``pnpm_version``.

        Raises:
            ValueError: If ``pnpm_version`` is not an exact SemVer 2.0.0 release,
                if ``package_json`` is not a container file path, or if both are
                given. The build also fails when the named ``package.json`` is
                unreadable, malformed, or declares a ``packageManager`` that is
                not an exact ``pnpm@<semver>`` release.
        """
        return self._with(PnpmSetup(pnpm_version=pnpm_version, package_json=package_json))

    def pnpm_install_lockfile(
        self,
        *,
        frozen_lockfile: bool = True,
        prod: bool = False,
        offline: bool = False,
        ignore_scripts: bool = False,
        store_dir: str | None = None,
        mounts: Sequence[RunMount] = (),
    ) -> ImageSpec:
        """Install a project's locked dependencies with ``pnpm install``.

        Copy ``package.json`` and ``pnpm-lock.yaml`` into the image,
        ``workdir()`` into that directory, then call this method. The layer
        renders one exec-form ``RUN ["pnpm", "install", ...]``, so it is
        unaffected by an active ``SHELL``. Run :meth:`pnpm_setup` first when the
        image does not already provide ``pnpm``.

        With BuildKit and a statically known home directory, the layer mounts
        ``$HOME/.local/share/pnpm/store`` as a cache and passes an explicit
        ``--store-dir`` alongside ``--config.enable-global-virtual-store=false``,
        so a preceding ``PNPM_HOME=/opt/pnpm`` cannot move the store into the
        image layer and a workspace ``enableGlobalVirtualStore: true`` setting
        on pnpm >= 11 cannot symlink ``node_modules`` into the unmounted cache
        mount. Without a usable cache mount (portable rendering, an unknown
        non-root user, or ``create_home=False`` without a home) pnpm keeps its
        own default store location. A caller ``CacheMount`` on that same
        directory replaces the derived mount, so its ``id``, ``sharing``, and
        ownership win without duplicating the target. An absolute caller bind or
        secret mount on either cache directory likewise suppresses the derived
        cache mount.

        pnpm's registry metadata cache is mounted beside the store so cold
        metadata lookups stay out of the image layer and are reused across
        builds. It lives at ``$XDG_CACHE_HOME/pnpm`` when a preceding
        ``ENV XDG_CACHE_HOME`` declared in the spec or an ancestor stage is a
        literal absolute path, and at ``$HOME/.cache/pnpm`` otherwise;
        ``PNPM_HOME`` never moves it. An expanded or otherwise unsafe
        ``XDG_CACHE_HOME`` omits the metadata mount instead of guessing. A
        caller mount already occupying that directory, or a store mounted on it,
        suppresses the derived mount. A non-root install prepares every mounted
        cache's parent inside its home with one deduplicated ``mkdir -p``. A
        base-image ``ENV XDG_CACHE_HOME``, as well as a custom ``cacheDir`` from
        ``.npmrc`` or ``PNPM_CONFIG_CACHE_DIR`` resolved by pnpm at runtime,
        stays outside what the layer can mount statically (pass
        ``mounts=[CacheMount(...)]`` or declare
        ``.env({"XDG_CACHE_HOME": ...})``).

        ``store_dir`` selects the store explicitly instead of deriving it from
        the active user's home. It becomes both the cache mount target and the
        ``--store-dir`` argument, so a later
        ``run_commands("pnpm --store-dir=...", mounts=[CacheMount(...)])`` layer
        shares one store and the installed ``node_modules/.modules.yaml`` names
        it. An explicit store keeps the derived cache mount when BuildKit is
        enabled and the active user's numeric identity is known and always keeps
        the argument; whenever the store is mounted,
        ``--config.enable-global-virtual-store=false`` is passed too, while a
        caller ``CacheMount`` on the same target still replaces the derived
        mount.

        Args:
            frozen_lockfile: Install the lockfile exactly as written
                (``--frozen-lockfile``). When ``False`` the layer passes an
                explicit ``--no-frozen-lockfile``, so an image that sets
                ``CI=true`` cannot silently force a frozen install.
            prod: Skip devDependencies (``--prod``).
            offline: Install only from the store and the local cache
                (``--offline``).
            ignore_scripts: Do not run package lifecycle scripts
                (``--ignore-scripts``).
            store_dir: Absolute container path for the pnpm store, such as
                ``"/pnpm/store"``. ``None`` keeps the home-derived store. The
                path is canonicalized, and a non-root install prepares the
                parent directories of the cache mounts it renders, when those
                parents lie inside the active user's home, in one deduplicated
                ``mkdir -p``.
            mounts: BuildKit mounts attached to the ``RUN``, rendered in caller
                order. They behave as they do in :meth:`run_commands`: cache and
                secret mounts inherit the active non-root user's ownership
                unless ``uid``/``gid`` is set, a bind mount's host source is
                hashed when attached unless the spec sets ``hash_copies=False``
                and staged by :meth:`build`, and a bind or secret mount requires
                BuildKit.

        Raises:
            ValueError: If a flag is not a bool, ``store_dir`` is not an
                absolute path below ``/`` without ``..`` segments, or a mount
                field or source combination is invalid.
            TypeError: If ``mounts`` is not a sequence, or a mount is not a
                :class:`CacheMount`, :class:`SecretMount`, or :class:`BindMount`.
            FileNotFoundError: If a host bind source does not exist when its
                content is hashed.
        """
        return self._prepare_run_mounts(
            mounts,
            method="pnpm_install_lockfile",
            build_layer=lambda prepared: PnpmInstallLockfile(
                frozen_lockfile=frozen_lockfile,
                prod=prod,
                offline=offline,
                ignore_scripts=ignore_scripts,
                store_dir=store_dir,
                mounts=prepared,
            ),
        )

    def brew_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(BrewInstall, packages)

    def rust_install(self) -> ImageSpec:
        """Install Rust via rustup. Sets PATH for cargo/rustc."""
        return self._with(RustInstall())

    def cargo_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(CargoInstall, packages)

    def uvx_install(self, *packages: str) -> ImageSpec:
        return self._with_packages(UvxInstall, packages)

    def _collect_stages(self) -> tuple[StageSpec, ...]:
        """Collect transitive stages in dependency order and validate the stage graph."""
        return _graph.collect_stages(self)

    async def resolve_digests(
        self,
        *,
        client: Any = None,
        resolver: Callable[[str], str | Awaitable[str]] | None = None,
        buildkit: bool = True,
        target_stage: str | None = None,
    ) -> dict[str, str]:
        """Resolve manifest digests for the eligible unpinned image references.

        Collects every unique unpinned image reference across the specs emitted for
        the selected target (the full graph by default), including base images,
        ``copy_from_image()`` references, ``BindMount(from_image=...)`` references,
        and custom ``add_python(uv_version=...)`` images when ``buildkit=True`` for
        specs with ``pin_digest=True``, and resolves each unique reference once.

        Pass the returned mapping into :meth:`to_dockerfile`, :meth:`content_hash`,
        :meth:`tag`, or :meth:`build` via ``resolved_digests=`` to render digest-pinned
        Dockerfiles and compute matching content hashes without coupling rendering to
        network I/O. When ``target_stage`` is set, pass that same target to
        :meth:`content_hash`, :meth:`tag`, or :meth:`build`; a scoped mapping may not
        be complete for :meth:`to_dockerfile`, which always renders and requires pins
        for the full stage graph.

        Args:
            client: A Docker SDK client exposing ``client.images.get_registry_data(ref)``.
                Blocking lookups are offloaded via ``asyncio.to_thread``. Mutually
                exclusive with ``resolver``.
            resolver: A sync or async callable accepting an image reference ``str``
                and returning an OCI digest string (e.g. ``"sha256:..."``). Sync
                callables are offloaded via ``asyncio.to_thread``. Mutually exclusive
                with ``client``.
            buildkit: Whether to resolve for BuildKit rendering (``True``) or portable
                rendering (``False``). A layer portable rendering cannot express (an
                explicit ``add_python(uv_version=...)``, a ``SecretMount`` or
                ``BindMount`` on ``run_commands()``, ``run_script()``,
                ``uv_sync()``, or ``pnpm_install_lockfile()``, a ``run_script()``
                body with a leading ``#!``
                shebang, ``COPY --chmod``, or ``COPY --parents``) requires
                ``buildkit=True`` and raises ``ValueError`` before any I/O.
            target_stage: Resolve only the references reachable from one named stage
                of a multi-stage spec and its transitive upstream stages. Names are
                matched case-insensitively and canonicalized to their declared
                spelling. An invalid or unknown name raises ``ValueError`` before
                any I/O, and the full stage graph is still validated.

        Returns:
            A fresh ``dict[str, str]`` mapping each resolved image reference to its
            validated OCI digest.

        Raises:
            ValueError: If neither or both of ``client`` and ``resolver`` are given,
                if ``buildkit=False`` is incompatible with a reachable layer, or if
                ``target_stage`` is invalid or unknown.
            TypeError: If ``resolver`` is not callable.
            RuntimeError: If the client or resolver returns ``None``, an empty string,
                a non-string, or a malformed OCI digest (``sha256``, ``sha512``, and
                ``blake3`` must carry their exact lowercase hex payload). Provider
                exceptions propagate unchanged.
        """
        return await _digests.resolve_digests(
            self,
            client=client,
            resolver=resolver,
            buildkit=buildkit,
            target_stage=target_stage,
        )

    def _resolve_all_digests(
        self, *, client: Any, buildkit: bool, target_stage: str | None = None
    ) -> dict[str, str]:
        """Resolve registry digests once for the pinned refs of one build target."""
        return _digests.resolve_all_digests(
            _graph.resolve_target_stage(self, target_stage), client=client, buildkit=buildkit
        )

    def _canonical_payload(
        self,
        *,
        client: Any,
        resolved_digests: Mapping[str, str] | None = None,
        buildkit: bool = True,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        target_stage: str | None = None,
    ) -> dict[str, Any]:
        digests: Mapping[str, str] = (
            resolved_digests
            if resolved_digests is not None
            else self._resolve_all_digests(
                client=client, buildkit=buildkit, target_stage=target_stage
            )
        )
        return _graph.canonical_payload(
            self,
            client_present=client is not None,
            resolved_digests=digests,
            buildkit=buildkit,
            build_args=build_args,
            platform=platform,
            syntax=syntax,
            target_stage=target_stage,
        )

    def _canonical_json(
        self,
        *,
        client: Any,
        resolved_digests: Mapping[str, str] | None = None,
        buildkit: bool = True,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        target_stage: str | None = None,
    ) -> str:
        digests: Mapping[str, str] = (
            resolved_digests
            if resolved_digests is not None
            else self._resolve_all_digests(
                client=client, buildkit=buildkit, target_stage=target_stage
            )
        )
        return _graph.canonical_json(
            self,
            client_present=client is not None,
            resolved_digests=digests,
            buildkit=buildkit,
            build_args=build_args,
            platform=platform,
            syntax=syntax,
            target_stage=target_stage,
        )

    def _content_hash(
        self,
        *,
        client: Any = None,
        resolved_digests: Mapping[str, str] | None = None,
        buildkit: bool = True,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        target_stage: str | None = None,
    ) -> str:
        return _graph.hash_canonical_json(
            self._canonical_json(
                client=client,
                resolved_digests=resolved_digests,
                buildkit=buildkit,
                build_args=build_args,
                platform=platform,
                syntax=syntax,
                target_stage=target_stage,
            )
        )

    def content_hash(
        self,
        *,
        client: Any = None,
        buildkit: bool = True,
        resolved_digests: Mapping[str, str] | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        target_stage: str | None = None,
    ) -> str:
        """Return the SHA-256 content hash for this spec.

        Digest resolution, rendering mode, and the invocation identity inputs
        below shape the hash, so precompute it with the same inputs the build
        will use:

        1. ``client`` / ``resolved_digests`` and image digest pinning: when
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

        ``build_args`` are part of the root identity but never persisted in
        clear text: the canonical payload records a ``sha256:<hex>`` fingerprint
        per value, and nested stage hashes stay invocation-independent.
        ``platform`` joins the root identity verbatim. ``syntax`` shapes the root
        identity in ``buildkit=True`` mode, where it renders the ``# syntax=``
        directive; ``buildkit=False`` omits the directive, so portable hashes stay
        syntax-neutral even though a non-``None`` ``syntax`` is still validated.
        An omitted ``syntax=`` resolves exactly as :meth:`to_dockerfile` resolves
        it (``docker/dockerfile:1.20`` for a spec or stage using
        ``copy(..., parents=True)``, otherwise ``docker/dockerfile:1.7``), so a
        hash matches the Dockerfile the same inputs render. An explicit
        ``syntax=`` (including ``1.7``) and ``syntax=None`` stay verbatim.

        ``target_stage`` selects one named stage of a multi-stage spec (matched
        case-insensitively and canonicalized to its declared spelling) and hashes
        that stage and its transitive upstream stages. With no global ``ARG``
        prelude the identity equals hashing that stage's spec with any suppressed
        inner ``stage_name`` removed, so
        ``runtime.content_hash(target_stage="builder")`` equals
        ``builder.spec.content_hash()`` for the standard ``stage_name=None``
        ``.with_stage(...)`` idiom (while differing if a nested spec carries its
        own ``stage_name``). No extra identity entry is recorded: targeting the
        spec's own root stage equals the untargeted hash, and editing a
        downstream or sibling stage's layers never changes an upstream stage's
        hash or tag. The file-global ``ARG`` prelude is the exception: it belongs
        to the whole file, so every declaration anywhere in the file joins every
        targeted identity and editing a sibling or downstream stage's global
        ``ARG`` does change an upstream stage's hash. Registry digest resolution,
        syntax promotion, and portable-rendering checks are scoped to the same
        reachable stages. Invalid or unknown stage names raise ``ValueError``,
        and the full stage graph is still validated first, so a conflicting graph
        fails closed.

        A layer portable rendering cannot express (an explicit
        ``add_python(uv_version=...)``, a ``SecretMount`` or ``BindMount`` on
        ``run_commands()``, ``run_script()``, ``uv_sync()``, or
        ``pnpm_install_lockfile()``, a ``run_script()`` body with a leading
        ``#!`` shebang, ``COPY --chmod``, or ``COPY --parents``) requires
        ``buildkit=True`` and raises ``ValueError`` otherwise.

        To match a build's exact hash, pass the same ``client`` (or
        ``resolved_digests``), ``buildkit`` mode, ``build_args``, ``platform``,
        ``syntax``, and ``target_stage`` that ``build()`` will use, or consume the
        hash/tag on the artifact returned by ``build()`` (for example ``BuiltImage.tag``)
        directly.
        """
        if client is not None and resolved_digests is not None:
            raise SpecValidationError(
                "content_hash() accepts either 'client' or 'resolved_digests', not both"
            )
        resolved_target = _graph.resolve_target_stage(self, target_stage)
        digests = (
            _digests.validate_resolved_digests(resolved_target, resolved_digests, buildkit=buildkit)
            if resolved_digests is not None
            else None
        )
        validated_build_args, validated_platform, validated_syntax = validate_invocation_identity(
            build_args=build_args, platform=platform, syntax=syntax
        )
        return self._content_hash(
            client=client,
            resolved_digests=digests,
            buildkit=buildkit,
            build_args=validated_build_args,
            platform=validated_platform,
            syntax=validated_syntax,
            target_stage=resolved_target.declared_name,
        )

    def tag(
        self,
        name: str,
        *,
        client: Any = None,
        buildkit: bool = True,
        resolved_digests: Mapping[str, str] | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        target_stage: str | None = None,
    ) -> str:
        """Return the content-hashed tag ``{name}:sha-{hash[:16]}``.

        Accepts the same ``client``, ``buildkit``, ``resolved_digests``,
        ``build_args``, ``platform``, ``syntax``, and ``target_stage`` inputs as
        :meth:`content_hash` (``client`` and ``resolved_digests`` are mutually
        exclusive). For content-hashed targets, ``tag(name, ...)`` matches
        ``build(target, ...).tag`` when given the same invocation inputs; an explicit
        ``DockerTarget`` or ``RegistryTarget`` tag takes precedence instead. ``name``
        must be an untagged repository
        name (``distribution/reference`` grammar), so a tag or digest suffix
        raises ``ValueError``. The ``target_stage`` identity follows
        :meth:`content_hash`: the selected stage and its transitive upstream stages
        hash with any suppressed inner ``stage_name`` removed (matching direct
        standalone hashing for the standard ``stage_name=None``
        ``.with_stage(...)`` idiom when the file declares no global ``ARG``,
        while differing if a nested spec carries its own ``stage_name``), and
        ignore downstream or sibling layer edits. A file-global ``ARG`` prelude
        is shared by the whole file, so it joins every targeted identity and a
        change to it on any stage changes the tag.
        """
        if client is not None and resolved_digests is not None:
            raise SpecValidationError(
                "tag() accepts either 'client' or 'resolved_digests', not both"
            )
        validated_name = validate_repo_name(name, field="tag name")
        content_hash = self.content_hash(
            client=client,
            buildkit=buildkit,
            resolved_digests=resolved_digests,
            build_args=build_args,
            platform=platform,
            syntax=syntax,
            target_stage=target_stage,
        )
        return f"{validated_name}:sha-{content_hash[:16]}"

    def to_dockerfile(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        header: str | Sequence[str] | None = None,
        comments: bool = True,
    ) -> str:
        """Generate a Dockerfile from the layer sequence. Pure — no Docker or network I/O.

        With ``buildkit=True`` (default), emits ``# syntax=docker/dockerfile:1.7``
        (overridable via ``syntax=``), flags for typed cache, secret, and bind
        mounts, and, for ``add_python()`` without a custom ``uv_version``,
        digest-pinned ``COPY --from=ghcr.io/astral-sh/uv:...``. A spec whose own
        layers or any transitive stage use ``copy(..., parents=True)`` promotes an
        omitted ``syntax=`` to ``# syntax=docker/dockerfile:1.20``, the first
        frontend where ``COPY --parents`` is stable.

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
        ``syntax``. An explicit ``syntax=`` (including
        ``"docker/dockerfile:1.7"``) and ``syntax=None`` are emitted verbatim;
        only an omitted ``syntax=`` is promoted. The same ``syntax`` value
        participates in
        ``content_hash()``, ``tag()``, and ``build()`` identity in BuildKit mode;
        passing ``syntax=`` here alone never changes a hash you did not ask those
        methods to compute with it.

        With ``buildkit=False``, omits the ``# syntax=`` directive, omits
        ``--mount=type=cache`` flags, and switches ``add_python()`` to a
        SHA-256-verified tarball download (avoiding implicit BuildKit directives
        and implicit external-image ``COPY --from``). Explicit
        ``copy_from_image()`` layers still emit ``COPY --from=<image>``.

        When ``resolved_digests`` is ``None`` (default), unpinned image references
        render tag-only. Pass a validated mapping (for example from
        :meth:`resolve_digests`) via ``resolved_digests=`` to emit digest-pinned
        ``FROM``, ``COPY --from``, and bind-mount ``from=`` references across all
        stages and layers where ``pin_digest=True``. Every entry is validated as a
        valid image reference and OCI digest (``sha256``, ``sha512``, and ``blake3`` require their exact
        lowercase hex payload), and every eligible unpinned reference in the spec
        must be present (extra valid entries are allowed); malformed or incomplete
        mappings raise ``ValueError``.

        A layer portable rendering cannot express, such as an explicit
        ``add_python(uv_version=...)``, a ``SecretMount`` or ``BindMount`` on
        ``run_commands()``, ``run_script()``, ``uv_sync()``, or
        ``pnpm_install_lockfile()``, a ``run_script()`` body with a leading
        ``#!`` shebang, ``COPY --chmod``, or ``COPY --parents``, requires
        ``buildkit=True`` and raises ``ValueError`` otherwise. Portable ``add_python()`` rendering can
        only verify the built-in uv tarball against its baked-in checksums.

        ``stopsignal()`` renders ``STOPSIGNAL``, ``shell()`` renders ``SHELL``
        (and keeps the built-in POSIX shell steps on ``/bin/sh``), and
        ``run_script()`` renders each multiline script as a BuildKit heredoc, or
        as the active shell's argument under ``buildkit=False``.

        ``header`` prepends presentation-only comment lines (a ``str`` or a
        sequence of lines) once per Dockerfile: after ``# syntax=`` when it is
        emitted, otherwise at line 1, always followed by a blank line before the
        first ``FROM``. Blank lines become a bare ``#``, lines already starting
        with ``#`` are kept, and any other line is prefixed with ``# ``.
        Parser-directive lines (``syntax=``, ``escape=``, ``check=``) are
        rejected (pass ``syntax=`` for the real directive). ``comments=False``
        drops the generated per-layer ``# ...`` annotations, including layers
        whose only output is that annotation, while keeping ``# syntax=``, the
        header, ``#``/``#!`` lines inside a ``run_script()`` body, stage comments
        declared on ``from_registry()``, ``from_stage()``, or ``with_stage()``,
        and instruction comments declared with :meth:`comment`. Stage comments
        render directly above their ``FROM``; a :meth:`global_arg` prelude, when
        declared, renders after the header and before the first stage comment,
        once per Dockerfile. These presentation controls never reach
        ``content_hash()``, ``tag()``, the canonical payload, ``build()``, or a
        build-context Dockerfile.
        """
        if syntax is not None:
            validate_image_ref(syntax, field="syntax")
        digests = (
            _digests.validate_resolved_digests(
                _graph.resolve_target_stage(self, None), resolved_digests, buildkit=buildkit
            )
            if resolved_digests is not None
            else None
        )
        return self._render_dockerfile(
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=digests,
            header=header,
            comments=comments,
        )

    def _render_dockerfile(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        staged_copy_sources: Sequence[Mapping[int, Sequence[str]]] | None = None,
        header: str | Sequence[str] | None = None,
        comments: bool = True,
    ) -> str:
        return _graph.render_dockerfile(
            self,
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=resolved_digests,
            staged_copy_sources=staged_copy_sources,
            header=header,
            comments=comments,
            # Only the public render includes human rationale; the canonical
            # payload and build-context Dockerfile omit these user comments.
            include_user_comments=True,
        )

    def _prepare_build_context(
        self,
        *,
        buildkit: bool = True,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        embed_dockerfile: bool = True,
        target_stage: str | None = None,
    ) -> tuple[str, str]:
        """Stage local copy and host bind sources and render the build Dockerfile.

        ``target_stage`` stages and renders only the selected stage and its
        transitive upstream stages, so the emitted Dockerfile's final stage is
        ``FROM ... AS <selected stage>``; ``None`` builds the whole graph.

        ``embed_dockerfile=False`` leaves the generated Dockerfile out of the
        staged context, for a backend that receives it separately.

        Returns ``(context_path, effective_dockerfile)``.
        """
        return _build.prepare_build_context(
            self,
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=resolved_digests,
            embed_dockerfile=embed_dockerfile,
            target_stage=target_stage,
        )

    def _enrich_result[T](self, result: T, *, target_stage: str | None = None) -> T:
        """Attach the built image's metadata, resolved from the stage this build targeted.

        Applies to both local (``BuiltImage``) and registry (``PushedImage``)
        results. ``target_stage`` is resolved through the shared target projection,
        so a targeted build reports the metadata of the stage it built rather than
        the final runtime stage's.
        """
        from containerspec.targets import BuiltImage, PushedImage

        if not isinstance(result, BuiltImage | PushedImage):
            return result
        source = _graph.resolve_target_stage(self, target_stage).spec
        return cast(
            T,
            replace(
                result,
                hf_home=source._resolve_hf_home(),
                uid=source._resolve_uid(),
            ),
        )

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
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> BuiltImage: ...

    @overload
    async def build(
        self,
        target: RegistryTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> PushedImage: ...

    @overload
    async def build(
        self,
        target: FirecrackerRootfsTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> FirecrackerRootfs: ...

    @overload
    async def build(
        self,
        target: OciTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> OciArtifact: ...

    @overload
    async def build(
        self,
        target: BuildTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> object: ...

    async def build(
        self,
        target: str | BuildTarget,
        *,
        client: Any = None,
        backend: BuildBackend | None = None,
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
        resolved_digests: Mapping[str, str] | None = None,
        pull: bool | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> object:
        """Build an artifact for the given target.

        Locally cached targets skip a fresh export when their artifact already
        exists; ``RegistryTarget`` always pushes fresh.

        The build's content hash and tag depend on several inputs that must match
        how you precompute a tag ahead of time:

        1. ``client`` and image digest pinning: when ``pin_digest=True``, targets
           with ``needs_client=True`` (such as ``DockerTarget``) resolve base,
           ``copy_from_image()``, and ``BindMount(from_image=...)`` registry digests
           via ``client`` and fold them into the hash, whereas daemonless targets
           (with ``client=None``) hash the raw image tag strings.
        2. ``buildkit`` mode: derived from ``backend.supports_buildkit`` (``True``
           for BuildKit and Buildah, ``False`` for ``DockerBackend``), whereas
           ``tag()`` and ``content_hash()`` default to ``buildkit=True``.
        3. ``build_args``, ``platform``, and ``syntax``: part of the root
           identity, exactly as in :meth:`tag` and :meth:`content_hash`.

        ``resolved_digests`` supplies pre-resolved manifest digests (for example
        from :meth:`resolve_digests`), replacing registry lookups for the hash
        and the rendered Dockerfile without network I/O. Unlike :meth:`tag` and
        :meth:`content_hash`, it may be passed alongside ``client``: ``client``
        still serves cache lookup, image inspection, and ``DockerBackend`` while
        the digests supersede ``get_registry_data()``. A complete mapping also
        lets daemonless ``OciTarget`` and ``FirecrackerRootfsTarget`` builds pin
        digests instead of falling back to tag strings.

        ``pull`` governs ``--pull`` when a build runs (on cache misses),
        overriding the default policy of pulling only when the build still
        carries a tag-only external image reference (for a targeted build, only
        references reachable from ``target_stage`` count). Pass
        ``True`` to refresh a mutable tag during export and ``False`` to reuse
        local layers. Because ``pull`` never affects the content hash, cache
        hits still return the existing artifact; use ``pin_digest=True`` (or
        ``resolved_digests``) to invalidate caches when a moving base tag
        updates.

        ``target_stage`` builds one named stage of a multi-stage spec, forwarding
        ``--target`` (or the backend's equivalent) and enriching the returned
        ``BuiltImage`` from that stage's own spec instead of the final runtime
        stage. It joins the identity exactly as in :meth:`tag` (the selected stage
        and its transitive upstream stages, with any suppressed inner
        ``stage_name`` removed, plus the file-global ``ARG`` prelude), so a
        content-hashed target's returned tag matches
        ``tag(name, target_stage=...)`` and matches a standalone build of that
        stage for the standard ``stage_name=None`` ``.with_stage(...)`` idiom
        when the file declares no global ``ARG`` (while differing if a nested
        spec carries its own ``stage_name``).
        The build then works only on that reachable subgraph: it stages and
        renders just those stages, so the emitted Dockerfile's final stage is
        ``FROM ... AS <selected stage>``, and evaluates ``--pull``,
        ``resolved_digests`` completeness, secret mounts, ``COPY --parents``
        support, output redactions, and the reported ``base`` the same way. A
        downstream or sibling stage's local sources are never read, so
        ``build(target_stage="builder")`` succeeds even when an unreachable
        stage's ``copy()`` or host ``bind_mount()`` source does not exist on disk,
        and an unreachable ``SecretMount`` or BuildKit-only layer never fails it.
        The full stage graph is still validated first, so a conflicting graph
        fails closed even when targeting an unrelated stage.

        ``no_cache`` forces a whole-build rebuild and ``no_cache_filter`` ignores
        cached layers for each named stage; both bypass ContainerSpec's local
        target cache (no cache lookup, a fresh export, ``cached=False`` on the
        result) and neither changes the tag. They are mutually exclusive. A
        backend that cannot honour ``no_cache_filter`` raises
        ``SpecValidationError`` rather than silently rebuilding less or more than
        requested: ``BuildahBackend`` does not enable ``--layers`` and
        ``DockerBackend``'s classic builder has no per-stage equivalent, so both
        fail closed; ``BuildKitBackend`` supports it. Every filtered stage must be
        reachable from ``target_stage``, so a filter naming a stage this build will
        not build raises ``SpecValidationError`` before any daemon, registry, or
        staging work rather than being forwarded to a builder that never sees it.

        A ``RegistryTarget`` pushes one image to an OCI registry instead of
        loading it locally and returns a ``PushedImage`` whose ``digest`` was
        verified from the builder's metadata file and whose ``media_type``
        reports the manifest media type the builder published (``None`` when it
        reported none). A present but malformed descriptor or media type fails
        the build instead of being treated as ``None``. Stage-aware enrichment
        applies to it exactly as for ``BuiltImage``. A built-in backend that cannot push
        (``BuildahBackend`` or ``DockerBackend``) and an
        ``oci_mediatypes=False`` single-manifest request without disabled
        attestations fail closed before staging, and an
        ``oci_mediatypes=False`` push that reports an image index or Docker
        manifest list fails closed after the push.

        A ``RegistryTarget`` with ``extra_tags`` publishes those tags in the same
        export, so one push publishes the primary reference and every extra tag
        as references to the same manifest or image index. ``PushedImage`` still
        reports the primary reference once, with the shared ``digest``,
        ``digest_ref``, and ``media_type``. A tag that spells the resolved primary tag is skipped,
        and ``extra_tags`` never enters ``content_hash()``, ``spec_hash``, or the
        resolved tag. Buildx publishes the names one after another when the
        build finalizes, so a failed or cancelled push can leave a subset of the
        tags updated and ContainerSpec performs no rollback. The extra
        references appear on ``containerspec.build.pushed``,
        ``containerspec.build.complete``, ``containerspec.build.failed``, and
        ``containerspec.build.cancelled``, each masked where the tag spells a
        value the build already treats as sensitive.

        A ``DockerTarget`` tags the local image ``{name}:{tag}`` when ``tag`` is
        explicit and ``{name}:sha-{hash[:16]}`` otherwise. An explicit tag is a
        mutable reference the caller owns, so it bypasses the local target cache
        and always exports fresh with ``cached=False``. A content-hashed target is
        reusable, but its cache lookup fails closed on the target's spec-label
        policy: an image is a hit only when its own ``SPEC_LABEL`` matches what
        this build would attach, so toggling ``attach_spec_label`` in either
        direction exports once instead of reusing an image with the wrong label
        state. Extra local aliases from ``extra_tags`` are applied as
        ``{name}:{extra_tag}`` on both a fresh export and a cache hit, so a
        mutable alias such as ``latest`` can follow a content-hashed image without
        making the primary tag mutable or disabling caching. An alias that spells
        the resolved primary tag is skipped, and a failed alias tag fails the
        build rather than returning a partly tagged image. ``extra_tags`` neither
        enters ``content_hash()`` nor changes ``tag()``.

        Custom ``BuildTarget`` and ``BuildBackend`` implementations keep working
        unchanged with the other built-in targets on default builds:
        ``target_stage``, ``no_cache``, and ``no_cache_filter`` are omitted from
        both calls when they hold their defaults (``None``, ``False``, and
        empty). A custom backend for ``RegistryTarget`` must also accept and
        honour ``push=True`` and ``metadata_file``, plus ``oci_mediatypes`` when
        configured and ``extra_tags`` when the target has effective extras.

        ``build_args`` are forwarded to the builder as ``--build-arg`` values
        (or docker-py ``buildargs``) and change the root identity by value only:
        the canonical payload records a ``sha256:<hex>`` fingerprint, never the
        raw value. Build arguments are **not** a secret channel — Docker records
        them in image history and provenance — so keep credentials out of
        ``arg()`` and ``build_args`` and use a :class:`SecretMount` with an
        external ``--secret`` instead. ``platform`` selects the target platform
        for builders that accept ``--platform``.

        A spec containing a ``SecretMount`` raises ``ValueError`` immediately
        (on any backend, including in the stages a targeted build reaches)
        because ``build()`` does not forward build secrets; render with
        :meth:`to_dockerfile` and build externally with
        ``docker buildx build --secret ...`` or
        ``buildah build --secret ...``. A spec with an explicit
        ``add_python(uv_version=...)``, a ``BindMount`` on ``run_commands()``,
        ``run_script()``, ``uv_sync()``, or ``pnpm_install_lockfile()``, a
        ``run_script()`` body with a leading
        ``#!`` shebang and no explicit interpreter, ``COPY --chmod``, or
        ``COPY --parents`` requires a BuildKit-capable backend and raises
        ``ValueError`` before staging or backend execution
        otherwise. A targeted build checks those reachable features only, so an
        unreachable stage's BuildKit-only layer neither fails a portable build nor
        promotes an omitted ``syntax=``. Invalid ``build_args``, ``platform``,
        ``syntax``, ``pull``, or malformed ``resolved_digests`` raise before a
        Docker client is opened or a backend is detected.

        A ``copy(parents=True)`` layer keeps each source's relative directories
        under its destination. The build stages those sources at their
        repository-relative paths when ``context_dir=`` allows an unambiguous
        placement, sharing bytes and BuildKit layers with a ``COPY .`` of the
        same root; otherwise it stages them under a deterministic
        ``ctx_<digest>`` prefix and renders ``COPY --parents
        ctx_<digest>/./<relative path> ...`` so the prefix never reaches the
        image. Each preserved directory is staged with its host mode, so image
        directory permissions match a raw build of the same repository. An
        omitted ``syntax=`` is promoted to
        ``docker/dockerfile:1.20`` (where ``COPY --parents`` is stable), while
        an explicit ``syntax=`` or ``syntax=None`` is honoured verbatim. A
        ``BuildahBackend`` build of such a spec fails closed before digest
        resolution, cache lookup, or staging; ``BuildKitBackend`` supports it.

        Callers that need the exact built tag should consume ``BuiltImage.tag``
        (or, for a content-hashed target, pass the same invocation inputs to
        ``tag()`` / ``content_hash()``).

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
        raises ``ValueError``. Backend detection and the detected backend's
        compatibility preflights run first and need no daemon connection, so a
        rejected auto-detected backend fails before anything is opened.

        The built-in ``DockerTarget`` built with ``BuildKitBackend`` opens a
        client only for a daemon operation that build performs: resolving
        tag-only registry references, a local cache lookup, or applying
        ``extra_tags``. With no unpinned image reference to resolve
        (``pin_digest=False``, all image references digest-pinned, or a complete
        ``resolved_digests`` mapping), the local cache bypassed (an explicit
        ``tag``, ``no_cache``, or ``no_cache_filter``), and no effective
        ``extra_tags``, the build imports no ``docker`` package at all and
        returns ``BuiltImage(tag=..., digest=None)``. Subclasses of
        ``DockerTarget`` or ``BuildKitBackend``, custom targets, and custom
        backends keep the conservative ``needs_client`` contract.
        """
        return self._enrich_result(
            await _build.execute_build(
                self,
                target,
                client=client,
                backend=backend,
                build_args=build_args,
                platform=platform,
                syntax=syntax,
                resolved_digests=resolved_digests,
                pull=pull,
                target_stage=target_stage,
                no_cache=no_cache,
                no_cache_filter=no_cache_filter,
            ),
            target_stage=target_stage,
        )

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
