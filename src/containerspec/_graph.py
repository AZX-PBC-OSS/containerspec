"""Deterministic stage graph, Dockerfile rendering, and canonical content hashing.

Everything here is pure: stage-DAG collection and validation, pinned ``FROM``
formatting, multi-stage Dockerfile rendering, and the canonical
payload/JSON/SHA-256 identity. Registry digest resolution lives in ``_digests``.
The functions here perform no registry, filesystem, or async I/O, and the module
never imports ``spec`` or ``_digests`` at runtime.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from containerspec.layers import (
    AddPython,
    AnyLayer,
    BindMount,
    Copy,
    CopyFromImage,
    RunMount,
    layer_mounts,
    layer_payload,
    replace_layer_mounts,
    uv_image_ref,
)
from containerspec.renderers import build_render_context, render_layer
from containerspec.validation import (
    SpecValidationError,
    resolve_stage,
    validate_bool,
    validate_dockerfile_header,
    validate_image_ref,
    validate_target_stage,
)

if TYPE_CHECKING:
    from containerspec.spec import ImageSpec, StageSpec

logger = logging.getLogger("containerspec")


class _DefaultSyntax(str):
    """Marks a ``syntax=`` argument the caller omitted.

    A plain ``str`` default cannot tell an omitted argument from an explicit
    ``syntax="docker/dockerfile:1.7"``, and only an omitted one may be promoted to
    the frontend a spec's features need. Subclassing ``str`` keeps every public
    signature, type check, and API doc reading ``str | None``.
    """


# Default BuildKit Dockerfile frontend directive. ``to_dockerfile()``,
# ``content_hash()``, ``tag()``, and ``build()`` all accept ``syntax=`` to
# override it (or omit the directive with ``syntax=None``); this constant only
# supplies their default, so changing it changes every default identity.
DEFAULT_DOCKERFILE_SYNTAX: Final[str] = _DefaultSyntax("docker/dockerfile:1.7")

# ``COPY --parents`` graduated from labs to stable in this frontend, so a spec
# that uses it cannot render against the older default.
COPY_PARENTS_DOCKERFILE_SYNTAX: Final[str] = "docker/dockerfile:1.20"


def has_copy_parents(specs: Sequence[ImageSpec]) -> bool:
    """Whether any of the emitted ``specs`` copies sources with ``COPY --parents``."""
    return any(isinstance(layer, Copy) and layer.parents for spec in specs for layer in spec.layers)


def resolve_dockerfile_syntax(specs: Sequence[ImageSpec], syntax: str | None) -> str | None:
    """Promote an omitted ``syntax=`` to the frontend ``COPY --parents`` requires.

    ``specs`` is every spec the Dockerfile emits, so promotion follows what the
    rendered output actually contains and never an unreachable stage. Only the
    omitted-argument sentinel is promoted; a caller's explicit
    ``syntax="docker/dockerfile:1.7"``, a custom or digest-pinned reference, and
    ``syntax=None`` pass through unchanged, because choosing the frontend stays
    the caller's decision.
    """
    # Identity, not equality: an explicit 1.7 is the caller's choice, not a default.
    if syntax is not DEFAULT_DOCKERFILE_SYNTAX:
        return syntax
    if has_copy_parents(specs):
        return COPY_PARENTS_DOCKERFILE_SYNTAX
    return DEFAULT_DOCKERFILE_SYNTAX


def serialize_canonical_payload(payload: dict[str, Any]) -> str:
    """Serialize a canonical payload dict deterministically for hashing and metadata."""
    return json.dumps(payload, sort_keys=True)


def hash_canonical_json(canonical_json: str) -> str:
    """Return the SHA-256 hex digest of a canonical JSON payload string."""
    return hashlib.sha256(canonical_json.encode()).hexdigest()


def is_stage_base(spec: ImageSpec) -> bool:
    """Read model-owned stage provenance without expanding its public API."""
    return spec._base_is_stage  # pyright: ignore[reportPrivateUsage]  # acyclic model seam


def unpinned_image_refs(layer: AnyLayer, *, buildkit: bool) -> tuple[str, ...]:
    """Return the tag-only image references this layer wants pinned.

    Drives both digest resolution and the ``pin_digest_skipped`` warning so the
    two never disagree about which layers need a registry lookup. uv images only
    exist when BuildKit rendering copies them from the registry.
    """
    if isinstance(layer, CopyFromImage):
        return () if "@" in layer.image else (layer.image,)
    if (
        isinstance(layer, AddPython)
        and buildkit
        and layer.uv_version is not None
        and layer.uv_digest is None
    ):
        return (uv_image_ref(layer.uv_version),)
    return tuple(
        mount.from_image
        for mount in layer_mounts(layer)
        if isinstance(mount, BindMount)
        and mount.from_image is not None
        and "@" not in mount.from_image
    )


def _reject_stage_shadowing_images(spec: ImageSpec, stage_names: set[str]) -> None:
    """Reject external image refs that are ambiguous with a defined build stage."""
    for layer in spec.layers:
        if isinstance(layer, CopyFromImage) and layer.image.lower() in stage_names:
            raise SpecValidationError(
                f"copy_from_image({layer.image!r}) shadows a build stage of the same name; "
                "use copy_from_stage() to copy from a stage"
            )
        for mount in layer_mounts(layer):
            if (
                isinstance(mount, BindMount)
                and mount.from_image is not None
                and mount.from_image.lower() in stage_names
            ):
                raise SpecValidationError(
                    f"BindMount(from_image={mount.from_image!r}) shadows a build stage "
                    "of the same name; use from_stage= to mount from a stage"
                )


def _validate_final_stage_name(spec: ImageSpec, stage_names: set[str]) -> None:
    if spec.stage_name is None:
        return
    if spec.stage_name.lower() in {name.lower() for name in stage_names}:
        raise SpecValidationError(
            f"Final stage name {spec.stage_name!r} conflicts with an earlier stage of the same name"
        )


def collect_stages(spec: ImageSpec) -> tuple[StageSpec, ...]:
    """Collect transitive stages in dependency order and validate the stage graph."""
    stages = _collect_stages_unvalidated(spec)
    _validate_stage_graph(spec, stages)
    return stages


def _normalize_emitted_spec(
    spec: ImageSpec,
    memo: dict[int, ImageSpec],
) -> ImageSpec:
    """Return ``spec`` with suppressed ``stage_name`` cleared on it and every nested stage."""
    spec_id = id(spec)
    cached = memo.get(spec_id)
    if cached is not None:
        return cached

    changed = spec.stage_name is not None

    new_stages_list: list[StageSpec] | None = None
    for idx, nested in enumerate(spec.stages):
        normalized_nested = _normalize_emitted_stage(nested, memo)
        if normalized_nested is not nested:
            if new_stages_list is None:
                new_stages_list = list(spec.stages[:idx])
            changed = True
        if new_stages_list is not None:
            new_stages_list.append(normalized_nested)

    new_layers_list: list[AnyLayer] | None = None
    for idx, layer in enumerate(spec.layers):
        mounts = layer_mounts(layer)
        if mounts:
            new_mounts_list: list[RunMount] | None = None
            for mount_idx, mount in enumerate(mounts):
                if isinstance(mount, BindMount) and mount.from_stage is not None:
                    normalized_from_stage = _normalize_emitted_stage(mount.from_stage, memo)
                    if normalized_from_stage is not mount.from_stage:
                        if new_mounts_list is None:
                            new_mounts_list = list(mounts[:mount_idx])
                        new_mounts_list.append(replace(mount, from_stage=normalized_from_stage))
                        continue
                if new_mounts_list is not None:
                    new_mounts_list.append(mount)
            if new_mounts_list is not None:
                updated_layer = replace_layer_mounts(layer, tuple(new_mounts_list))
                if new_layers_list is None:
                    new_layers_list = list(spec.layers[:idx])
                new_layers_list.append(updated_layer)
                changed = True
                continue
        if new_layers_list is not None:
            new_layers_list.append(layer)

    if not changed:
        memo[spec_id] = spec
        return spec

    normalized = replace(
        spec,
        stage_name=None,
        stages=tuple(new_stages_list) if new_stages_list is not None else spec.stages,
        layers=tuple(new_layers_list) if new_layers_list is not None else spec.layers,
    )
    memo[spec_id] = normalized
    return normalized


def _normalize_emitted_stage(
    stage: StageSpec,
    memo: dict[int, ImageSpec],
) -> StageSpec:
    """Return ``stage`` with suppressed ``stage_name`` cleared across its spec graph."""
    normalized_spec = _normalize_emitted_spec(stage.spec, memo)
    if normalized_spec is stage.spec:
        return stage
    return replace(stage, spec=normalized_spec)


def normalize_emitted_stages(stages: Sequence[StageSpec]) -> tuple[StageSpec, ...]:
    """Strip suppressed ``stage_name`` aliases across ``stages`` and their nested graphs."""
    memo: dict[int, ImageSpec] = {}
    return tuple(_normalize_emitted_stage(stage, memo) for stage in stages)


def collect_target_stages(targets: Sequence[StageSpec]) -> tuple[StageSpec, ...]:
    """Collect several named targets' transitive stages as one emitted Dockerfile sequence.

    Traversal is depth-first post-order over ``targets`` in caller order,
    deduplicated by case-folded stage name: a stage shared by several targets is
    emitted once, before its first consumer, and sibling leaf targets emit in the
    order the caller listed them. A target that is an ancestor of another is
    emitted once, before its descendant, in either caller order.

    Because the collected stages form a single Dockerfile, their union graph is
    validated as one file: a duplicate name with a different spec, a case-only
    name collision, a ``FROM`` shadowed by another emitted stage, and a
    ``copy_from_image()`` / ``BindMount(from_image=...)`` reference shadowed by
    any emitted stage name all fail closed before network or filesystem I/O.
    Returned specs have any suppressed inner ``stage_name`` removed recursively
    across nested stages and bind-mount stage references, so every handle in a
    composed Dockerfile shares the emitted block's identity.
    """
    memo: dict[int, tuple[StageSpec, ...]] = {}
    ordered: list[StageSpec] = []
    seen: dict[str, tuple[str, ImageSpec]] = {}
    for target in targets:
        for stage in _collect_stages_unvalidated(target.spec, _memo=memo):
            _add_unique_stage(ordered, seen, stage)
        _add_unique_stage(ordered, seen, target)
    _validate_composed_stage_graph(tuple(ordered))
    return normalize_emitted_stages(ordered)


def _add_unique_stage(
    ordered: list[StageSpec], seen: dict[str, tuple[str, ImageSpec]], stage: StageSpec
) -> None:
    """Append ``stage`` once, rejecting a case-only or conflicting duplicate name."""
    key = stage.name.lower()
    existing = seen.get(key)
    if existing is not None:
        existing_name, existing_spec = existing
        if existing_name != stage.name:
            raise SpecValidationError(
                f"Conflicting stage names {existing_name!r} and {stage.name!r} "
                "differ only in case; BuildKit stage names are case-insensitive"
            )
        if existing_spec is not stage.spec and existing_spec != stage.spec:
            raise SpecValidationError(
                f"Conflicting duplicate stage name {stage.name!r}: "
                f"two stages share the name {stage.name!r} with different specs"
            )
        return
    seen[key] = (stage.name, stage.spec)
    ordered.append(stage)


def _collect_stages_unvalidated(
    spec: ImageSpec,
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

    def _visit(stage: StageSpec) -> None:
        spec_id = id(stage.spec)
        deps = memo.get(spec_id)
        if deps is None:
            deps = _collect_stages_unvalidated(stage.spec, _memo=memo)
            memo[spec_id] = deps
        for dep in deps:
            _add_unique_stage(ordered, seen, dep)
        _add_unique_stage(ordered, seen, stage)

    for stage in spec.stages:
        _visit(stage)

    # A bind mount can read from a stage that is not otherwise part of the
    # declared stage list, so its stage reference joins the collected graph.
    for layer in spec.layers:
        for mount in layer_mounts(layer):
            if isinstance(mount, BindMount) and mount.from_stage is not None:
                _visit(mount.from_stage)

    return tuple(ordered)


def _validate_stage_graph(spec: ImageSpec, stages: tuple[StageSpec, ...]) -> None:
    """Reject ambiguous stage references before any network or staging I/O."""
    _validate_final_stage_name(spec, {s.name for s in stages})
    stage_names = {s.name.lower() for s in stages}
    defined_names = set(stage_names)
    if spec.stage_name is not None:
        defined_names.add(spec.stage_name.lower())

    for stage in stages:
        _validate_emitted_stage(stage, defined_names)

    if not is_stage_base(spec) and spec.base.lower() in stage_names:
        raise SpecValidationError(
            f"FROM {spec.base!r} shadows an earlier build stage of the same name; "
            "use ImageSpec.from_stage() to build on a stage"
        )
    _reject_stage_shadowing_images(spec, defined_names)


def _validate_emitted_stage(stage: StageSpec, defined_names: set[str]) -> None:
    """Validate one emitted stage against every stage name defined in the Dockerfile."""
    stage_spec = stage.spec
    base_key = stage_spec.base.lower()
    if (
        not is_stage_base(stage_spec)
        and base_key != stage.name.lower()
        and base_key in defined_names
    ):
        raise SpecValidationError(
            f"Stage {stage.name!r} has FROM {stage_spec.base!r}, which shadows a build stage "
            "of the same name; use ImageSpec.from_stage() to build on a stage"
        )
    _reject_stage_shadowing_images(stage_spec, defined_names)


def _validate_composed_stage_graph(stages: tuple[StageSpec, ...]) -> None:
    """Reject stage references one composed Dockerfile would resolve ambiguously."""
    defined_names = {stage.name.lower() for stage in stages}
    for stage in stages:
        _validate_emitted_stage(stage, defined_names)


def selectable_stages(spec: ImageSpec) -> dict[str, tuple[str, ImageSpec]]:
    """Map case-folded stage names to ``(declared name, spec)`` for stage selection.

    The selectable universe is the transitive ``StageSpec.name`` entries plus the
    root spec's own ``stage_name``. A collected stage is always rendered under its
    ``StageSpec.name``, so a ``stage_name`` alias on that stage's spec is
    suppressed in the Dockerfile and must never be selectable here. Keys are
    case-folded because BuildKit stage identity is case-insensitive; values keep
    the declared spelling so a build emits the name the author wrote.
    """
    selectable = {stage.name.lower(): (stage.name, stage.spec) for stage in collect_stages(spec)}
    if spec.stage_name is not None:
        selectable[spec.stage_name.lower()] = (spec.stage_name, spec)
    return selectable


def collected_specs(spec: ImageSpec) -> tuple[ImageSpec, ...]:
    """Every spec a full render of ``spec`` emits: transitive stages, then ``spec``.

    This is the sequence a Dockerfile, a digest sweep, and a capability preflight
    all have to agree on, so callers derive it instead of rebuilding the same
    ``stages + spec`` tuple in each place.
    """
    return (*(stage.spec for stage in collect_stages(spec)), spec)


class ResolvedTarget(NamedTuple):
    """One selected build target projected onto its reachable subgraph.

    ``declared_name`` is the canonical declared spelling of the selected stage,
    or ``None`` for an untargeted build. ``spec`` is the root of the projection:
    the selected stage's spec with any suppressed inner alias removed, or ``spec``
    itself when the selected stage is its own root stage name.
    ``include_stage_name`` is true only for that root spec, whose own
    ``stage_name`` is the name its Dockerfile body emits. ``stage_as`` is the
    stage name a rendered build Dockerfile emits on its final stage.
    """

    declared_name: str | None
    spec: ImageSpec
    include_stage_name: bool
    stage_as: str | None


def resolve_target_stage(spec: ImageSpec, target_stage: str | None) -> ResolvedTarget:
    """Project ``target_stage`` onto the subgraph reachable from it.

    Hashing, digest resolution, and capability checks follow the projection, so a
    targeted build shares its cache key with hashing that stage's spec with any
    suppressed inner ``stage_name`` removed (matching a standalone build for the
    standard ``stage_name=None`` ``.with_stage(...)`` idiom, while differing if a
    nested spec carries its own ``stage_name``) and never depends on a downstream
    or sibling stage. The full stage graph is always
    validated first, so a spec with conflicting or shadowing stages fails closed
    even when the selected stage is unrelated. Names are matched
    case-insensitively and reported in their declared spelling; an invalid or
    unknown name raises :class:`SpecValidationError` before any I/O.
    """
    selectable = selectable_stages(spec)
    declared = validate_target_stage(
        target_stage, available={key: name for key, (name, _) in selectable.items()}
    )
    if declared is None:
        return ResolvedTarget(None, spec, True, spec.stage_name)
    is_root_stage = spec.stage_name is not None and declared.lower() == spec.stage_name.lower()
    target_spec = selectable[declared.lower()][1]
    if not is_root_stage and target_spec.stage_name is not None:
        # A nested stage renders under its StageSpec.name, not its inner alias.
        # Remove that alias from the projection so every downstream graph walk
        # applies the same emitted-stage semantics as hashing and rendering.
        target_spec = replace(target_spec, stage_name=None)
    return ResolvedTarget(
        declared_name=declared,
        spec=target_spec,
        include_stage_name=is_root_stage,
        stage_as=declared,
    )


def reachable_stage_names(resolved: ResolvedTarget) -> dict[str, str]:
    """Map case-folded stage names to their declared spelling across a target's reachable stages.

    The reachable universe is the selected spec's transitive upstream stages plus
    the stage the build stops at (``stage_as``), which is not part of its own
    upstream graph. Build-time validation that names stages, such as
    ``no_cache_filter``, uses this mapping so a downstream or sibling stage fails
    closed instead of being forwarded to a builder that never sees it.
    """
    names = {stage.name.lower(): stage.name for stage in collect_stages(resolved.spec)}
    if resolved.stage_as is not None:
        names[resolved.stage_as.lower()] = resolved.stage_as
    return names


def resolve_dockerfile_target(stages: Sequence[StageSpec], target_stage: str) -> StageSpec:
    """Resolve one stage name against an emitted stage sequence, case-insensitively.

    Names are matched case-insensitively and reported in their declared spelling,
    because BuildKit stage identity is case-insensitive and a rendered file emits
    the name the author wrote. ``stages`` is the sequence a composed Dockerfile
    emits, so the resolved stage is exactly the block a builder selects with
    ``--target``; any suppressed inner ``ImageSpec.stage_name`` is removed from
    its returned spec. An invalid or unknown name raises
    :class:`SpecValidationError` naming the stages the file offers.
    """
    by_key = {stage.name.lower(): stage for stage in stages}
    declared = resolve_stage(
        target_stage, field="target_stage", available={key: s.name for key, s in by_key.items()}
    )
    return by_key[declared.lower()]


def pinned_from_ref(spec: ImageSpec, resolved_digests: Mapping[str, str]) -> str:
    """Return ``spec.base`` pinned to its resolved digest when it is eligible for pinning."""
    if (
        spec.pin_digest
        and not is_stage_base(spec)
        and "@" not in spec.base
        and spec.base in resolved_digests
    ):
        return f"{spec.base}@{resolved_digests[spec.base]}"
    return spec.base


def _render_stage_body(
    spec: ImageSpec,
    *,
    from_ref: str,
    buildkit: bool,
    include_header: bool,
    stage_as: str | None,
    resolved_digests: Mapping[str, str],
    syntax: str | None = DEFAULT_DOCKERFILE_SYNTAX,
    canonical_copy_sources: bool = False,
    staged_copy_sources: Mapping[int, Sequence[str]] | None = None,
    staged_bind_sources: Mapping[int, Mapping[int, str]] | None = None,
    header_lines: Sequence[str] = (),
    comments: bool = True,
) -> list[str]:
    """Render the optional file header, ``FROM`` line, and layers for a single stage.

    ``include_header`` marks the stage that begins the Dockerfile, which owns the
    single ``# syntax=`` directive and the caller's presentation-only
    ``header_lines``. ``comments=False`` drops generated layer annotations; a
    layer that renders nothing then adds no separator blank line either.
    """
    lines: list[str] = []
    if include_header and buildkit and syntax is not None:
        lines.append(f"# syntax={syntax}")
    if include_header and header_lines:
        lines.extend(header_lines)
        # The blank line keeps BuildKit from reading the header as the FROM's
        # doc comment (`DocComment`), which would attach it to the stage.
        lines.append("")

    validated_from = validate_image_ref(from_ref, field="base image")
    if stage_as is not None:
        lines.append(f"FROM {validated_from} AS {stage_as}")
    else:
        lines.append(f"FROM {validated_from}")

    ctx = build_render_context(spec, up_to=0, buildkit=buildkit)
    for i, layer in enumerate(spec.layers):
        rendered = render_layer(
            spec,
            layer,
            ctx,
            resolved_digests=resolved_digests,
            canonical_copy_sources=canonical_copy_sources,
            staged_copy_sources=(
                staged_copy_sources.get(i) if staged_copy_sources is not None else None
            ),
            staged_bind_sources=(
                staged_bind_sources.get(i) if staged_bind_sources is not None else None
            ),
            comments=comments,
        )
        if rendered:
            lines.append("")
            lines.extend(rendered)
        ctx.update(layer)
    return lines


def render_stage_sequence(
    stages: Sequence[tuple[ImageSpec, str | None]],
    *,
    buildkit: bool,
    syntax: str | None,
    resolved_digests: Mapping[str, str],
    staged_copy_sources: Sequence[Mapping[int, Sequence[str]]] | None = None,
    staged_bind_sources: Sequence[Mapping[int, Mapping[int, str]]] | None = None,
    header_lines: Sequence[str] = (),
    comments: bool = True,
) -> str:
    """Render ordered ``(spec, stage_as)`` pairs as one Dockerfile body sequence.

    Each pair contributes one emitted stage: its ``FROM`` base, its ``AS`` name
    when ``stage_as`` is not ``None``, and its layers. The first pair owns the
    single ``# syntax=`` directive and the caller's presentation-only header.
    Every other pair starts after a blank separator, so a single-stage render and
    a multi-stage render share exactly one layout path.

    ``staged_copy_sources`` and ``staged_bind_sources`` are indexed by emitted
    position, in the same order as ``stages``.
    """
    resolved_syntax = resolve_dockerfile_syntax(tuple(spec for spec, _ in stages), syntax)
    lines: list[str] = []
    for index, (spec, stage_as) in enumerate(stages):
        lines.extend(
            _render_stage_body(
                spec,
                from_ref=pinned_from_ref(spec, resolved_digests),
                buildkit=buildkit,
                include_header=index == 0,
                stage_as=stage_as,
                resolved_digests=resolved_digests,
                syntax=resolved_syntax,
                staged_copy_sources=(
                    staged_copy_sources[index] if staged_copy_sources is not None else None
                ),
                staged_bind_sources=(
                    staged_bind_sources[index] if staged_bind_sources is not None else None
                ),
                header_lines=header_lines,
                comments=comments,
            )
        )
        if index != len(stages) - 1:
            lines.append("")
    return "\n".join(lines) + "\n"


def render_dockerfile(
    spec: ImageSpec,
    *,
    target_stage: str | None = None,
    buildkit: bool = True,
    syntax: str | None = DEFAULT_DOCKERFILE_SYNTAX,
    resolved_digests: Mapping[str, str] | None = None,
    staged_copy_sources: Sequence[Mapping[int, Sequence[str]]] | None = None,
    staged_bind_sources: Sequence[Mapping[int, Mapping[int, str]]] | None = None,
    header: str | Sequence[str] | None = None,
    comments: bool = True,
) -> str:
    """Render the multi-stage Dockerfile for ``spec`` and its collected stages.

    ``target_stage`` renders only the subgraph a targeted build stops in: the
    selected stage's transitive upstream stages, then that stage under its
    declared name, so the emitted file never mentions a downstream or sibling
    stage the builder will not build. An untargeted render emits the whole graph
    and the root spec's own ``stage_name``.

    ``header`` and ``comments`` are presentation-only: they are validated and
    consumed here, and the canonical payload deliberately renders through
    ``_render_stage_body`` without them, so neither can reach
    ``content_hash()``, ``tag()``, or ``build()``.
    """
    header_lines = validate_dockerfile_header(header)
    include_comments = validate_bool(comments, field="comments")
    resolved = resolve_target_stage(spec, target_stage)
    stages = (
        *((stage.spec, stage.name) for stage in collect_stages(resolved.spec)),
        (resolved.spec, resolved.stage_as),
    )
    return render_stage_sequence(
        stages,
        buildkit=buildkit,
        syntax=syntax,
        resolved_digests=resolved_digests or {},
        staged_copy_sources=staged_copy_sources,
        staged_bind_sources=staged_bind_sources,
        header_lines=header_lines,
        comments=include_comments,
    )


def _build_args_fingerprints(build_args: Mapping[str, str] | None) -> dict[str, str] | None:
    """Fingerprint caller build arguments so identity tracks values without persisting them.

    Build arguments commonly carry credentials, and the canonical JSON is stored
    verbatim in image labels and artifact sidecars, so only a SHA-256 of each
    value is recorded. Keys are sorted so mapping order never changes identity.
    """
    if not build_args:
        return None
    return {
        key: f"sha256:{hashlib.sha256(build_args[key].encode('utf-8')).hexdigest()}"
        for key in sorted(build_args)
    }


def _build_canonical_payload(
    spec: ImageSpec,
    *,
    client_present: bool,
    resolved_digests: Mapping[str, str],
    buildkit: bool,
    stages_with_hashes: tuple[tuple[StageSpec, str], ...],
    warned_pin: list[bool],
    include_stage_name: bool = True,
    build_args: Mapping[str, str] | None = None,
    platform: str | None = None,
    syntax: str | None = DEFAULT_DOCKERFILE_SYNTAX,
) -> dict[str, Any]:
    """Build the canonical payload, including the rendered identity of this stage.

    ``stages_with_hashes`` is every stage this payload's Dockerfile body depends
    on: the whole transitive graph for the root, or a stage's own dependencies
    when hashing a nested stage. The ``# syntax=`` directive is resolved against
    ``spec`` plus exactly those stages, so an omitted ``syntax=`` promotes on the
    features this payload actually renders and a nested stage hash stays
    independent of its siblings.
    """
    # ``_hash_collected_stages`` renders a stage under its ``StageSpec.name``,
    # never its own ``stage_name``, so that alias is invisible in the emitted
    # Dockerfile and must not reach validation, rendering, or the payload.
    effective_stage_name = spec.stage_name if include_stage_name else None
    stage_names = {s.name for s, _ in stages_with_hashes}
    if include_stage_name:
        _validate_final_stage_name(spec, stage_names)

    base_is_unpinned = spec.pin_digest and not is_stage_base(spec) and "@" not in spec.base
    if base_is_unpinned and spec.base in resolved_digests:
        base_entry: dict[str, Any] = {"ref": spec.base, "digest": resolved_digests[spec.base]}
    else:
        if base_is_unpinned and not client_present and not warned_pin[0]:
            warned_pin[0] = True
            logger.warning(
                "containerspec.hash.pin_digest_skipped",
                extra={"reason": "no client or resolved digests available, using tag string"},
            )
        base_entry = {"ref": spec.base}

    if (
        spec.pin_digest
        and not client_present
        and not warned_pin[0]
        and any(
            ref not in resolved_digests
            for layer in spec.layers
            for ref in unpinned_image_refs(layer, buildkit=buildkit)
        )
    ):
        warned_pin[0] = True
        logger.warning(
            "containerspec.hash.pin_digest_skipped",
            extra={"reason": "no client or resolved digests available, using tag string"},
        )

    from_ref = pinned_from_ref(spec, resolved_digests)

    layers = [
        layer_payload(
            layer,
            resolved_digests=resolved_digests,
            pin_digest=spec.pin_digest,
        )
        for layer in spec.layers
    ]
    rendered_lines = _render_stage_body(
        spec,
        from_ref=from_ref,
        buildkit=buildkit,
        include_header=True,
        stage_as=effective_stage_name,
        resolved_digests=resolved_digests,
        syntax=resolve_dockerfile_syntax(
            (*(stage.spec for stage, _ in stages_with_hashes), spec), syntax
        ),
        # Copy sources render canonically so this identity survives a fresh
        # scratch parent per run; every other directive renders verbatim.
        canonical_copy_sources=True,
    )
    render_sha256 = hashlib.sha256(("\n".join(rendered_lines) + "\n").encode("utf-8")).hexdigest()

    payload: dict[str, Any] = {
        "base": base_entry,
        "pin_digest": spec.pin_digest,
        "layers": layers,
        "render_sha256": render_sha256,
    }
    if not buildkit:
        payload["buildkit"] = False
    build_args_payload = _build_args_fingerprints(build_args)
    if build_args_payload is not None:
        payload["build_args"] = build_args_payload
    if platform is not None:
        payload["platform"] = platform
    if spec.distro:
        payload["distro"] = spec.distro
    if effective_stage_name:
        payload["stage_name"] = effective_stage_name
    if stages_with_hashes:
        payload["stages"] = [
            {"name": s.name, "hash": stage_hash} for s, stage_hash in stages_with_hashes
        ]
    return payload


def _hash_collected_stages(
    spec: ImageSpec,
    *,
    client_present: bool,
    resolved_digests: Mapping[str, str],
    buildkit: bool,
    warned_pin: list[bool],
) -> tuple[tuple[StageSpec, str], ...]:
    """Collect transitive stages in topological order and hash each stage once."""
    stage_memo: dict[int, tuple[StageSpec, ...]] = {}
    ordered_stages = _collect_stages_unvalidated(spec, _memo=stage_memo)
    _validate_stage_graph(spec, ordered_stages)
    if not ordered_stages:
        return ()

    hashes_by_name: dict[str, str] = {}
    result: list[tuple[StageSpec, str]] = []
    for stage in ordered_stages:
        dep_entries = tuple((dep, hashes_by_name[dep.name]) for dep in stage_memo[id(stage.spec)])
        payload = _build_canonical_payload(
            stage.spec,
            client_present=client_present,
            resolved_digests=resolved_digests,
            buildkit=buildkit,
            stages_with_hashes=dep_entries,
            warned_pin=warned_pin,
            include_stage_name=False,
        )
        stage_hash = hash_canonical_json(serialize_canonical_payload(payload))
        hashes_by_name[stage.name] = stage_hash
        result.append((stage, stage_hash))
    return tuple(result)


def canonical_payload(
    spec: ImageSpec,
    *,
    client_present: bool,
    resolved_digests: Mapping[str, str],
    buildkit: bool,
    build_args: Mapping[str, str] | None = None,
    platform: str | None = None,
    syntax: str | None = DEFAULT_DOCKERFILE_SYNTAX,
    target_stage: str | None = None,
) -> dict[str, Any]:
    """Build the canonical hashing payload from already-resolved registry digests.

    ``build_args``, ``platform``, and ``syntax`` describe the build invocation
    rather than the spec, so they affect only the root payload: nested stage hashes
    stay invocation-independent and identical across callers.

    ``target_stage`` names one stage of a multi-stage spec in any casing. The
    payload then describes only that stage and its transitive upstream stages,
    with any suppressed inner ``stage_name`` removed, matching direct standalone
    hashing for the standard ``stage_name=None`` ``.with_stage(...)`` idiom
    (while differing if a nested spec carries its own ``stage_name``). No extra
    identity entry is recorded, and an untargeted payload is unchanged. The full
    stage graph is still validated, so a conflicting graph fails closed.
    """
    resolved = resolve_target_stage(spec, target_stage)
    warned_pin = [False]
    stages_with_hashes = _hash_collected_stages(
        resolved.spec,
        client_present=client_present,
        resolved_digests=resolved_digests,
        buildkit=buildkit,
        warned_pin=warned_pin,
    )
    return _build_canonical_payload(
        resolved.spec,
        client_present=client_present,
        resolved_digests=resolved_digests,
        buildkit=buildkit,
        stages_with_hashes=stages_with_hashes,
        warned_pin=warned_pin,
        include_stage_name=resolved.include_stage_name,
        build_args=build_args,
        platform=platform,
        syntax=syntax,
    )


def canonical_json(
    spec: ImageSpec,
    *,
    client_present: bool,
    resolved_digests: Mapping[str, str] | None,
    buildkit: bool,
    build_args: Mapping[str, str] | None = None,
    platform: str | None = None,
    syntax: str | None = DEFAULT_DOCKERFILE_SYNTAX,
    target_stage: str | None = None,
) -> str:
    """Serialize the canonical hashing payload from already-resolved registry digests."""
    return serialize_canonical_payload(
        canonical_payload(
            spec,
            client_present=client_present,
            resolved_digests=resolved_digests or {},
            buildkit=buildkit,
            build_args=build_args,
            platform=platform,
            syntax=syntax,
            target_stage=target_stage,
        )
    )
