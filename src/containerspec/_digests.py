"""Unpinned image-reference discovery, validation, and registry digest resolution.

Collects every unique unpinned image reference across the specs a build emits,
validates caller-supplied digest mappings, and resolves manifest digests through
a Docker client or a sync/async resolver. Every function here can scope its work
to one selected target stage and its transitive upstream stages, so an
unreachable stage's references are never resolved or required. The deterministic
rendering and hashing identity that consumes these digests lives in ``_graph``.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from containerspec._graph import (
    ResolvedTarget,
    collected_specs,
    is_stage_base,
    pinned_from_ref,
    resolve_target_stage,
    unpinned_image_refs,
)
from containerspec.layers import require_buildkit_for_layer
from containerspec.validation import SpecValidationError, validate_image_ref, validate_oci_digest

if TYPE_CHECKING:
    from containerspec.spec import ImageSpec


def _validate_resolved_provider_digest(ref: str, digest: object) -> str:
    """Validate a digest returned by a registry client or resolver, failing closed."""
    try:
        return validate_oci_digest(digest, field=f"resolved digest for {ref!r}")
    except ValueError as err:
        raise RuntimeError(f"Digest resolution failed for {ref!r}: {err}") from err


def collect_unpinned_refs(specs: Sequence[ImageSpec], *, buildkit: bool) -> tuple[str, ...]:
    """Collect deduplicated unpinned image refs across an emitted spec sequence.

    Validates ``buildkit=False`` compatibility for every layer in the sequence
    before returning, so a layer that portable rendering cannot express fails
    before any registry work.
    """
    if not buildkit:
        # A layer that portable rendering cannot express is already known to be
        # invalid. Reject it before registry work so a registry failure cannot
        # mask the actionable error.
        for candidate in specs:
            for layer in candidate.layers:
                require_buildkit_for_layer(layer, buildkit=False)

    seen: set[str] = set()
    ordered: list[str] = []

    def _add(ref: str, *, eligible: bool) -> None:
        if eligible and "@" not in ref and ref not in seen:
            seen.add(ref)
            ordered.append(ref)

    for candidate in specs:
        if not is_stage_base(candidate):
            _add(candidate.base, eligible=candidate.pin_digest)
        for layer in candidate.layers:
            for ref in unpinned_image_refs(layer, buildkit=buildkit):
                _add(ref, eligible=candidate.pin_digest)

    return tuple(ordered)


def validate_resolved_digest_entries(resolved_digests: object) -> dict[str, str]:
    """Validate the shape, image refs, and digests of a caller-supplied mapping.

    This is the daemon-free half of digest validation: it never inspects the
    spec, so ``build()`` can reject a malformed mapping before it opens a Docker
    client or detects a backend. Completeness depends on the effective rendering
    mode and is checked separately once that mode is known.
    """
    if not isinstance(resolved_digests, Mapping):
        raise SpecValidationError(
            "resolved_digests must be a mapping of image ref to digest, "
            f"got {type(resolved_digests).__name__}"
        )
    mapping = cast(Mapping[object, object], resolved_digests)
    validated: dict[str, str] = {}
    for ref, digest in mapping.items():
        if not isinstance(ref, str):
            raise SpecValidationError(
                f"resolved_digests keys must be str, got {type(ref).__name__}: {ref!r}"
            )
        validated_ref = validate_image_ref(ref, field="resolved_digests image ref")
        validated_digest = validate_oci_digest(
            digest, field=f"resolved_digests digest for {validated_ref!r}"
        )
        validated[validated_ref] = validated_digest
    return validated


def require_complete_digests(
    specs: Sequence[ImageSpec], resolved_digests: Mapping[str, str], *, buildkit: bool
) -> None:
    """Require a validated mapping to cover every eligible unpinned ref in ``specs``."""
    required_refs = collect_unpinned_refs(specs, buildkit=buildkit)
    missing = [ref for ref in required_refs if ref not in resolved_digests]
    if missing:
        missing_str = ", ".join(repr(ref) for ref in missing)
        raise SpecValidationError(
            f"resolved_digests is missing digest(s) for unpinned image reference(s): {missing_str}"
        )


def require_complete_resolved_digests(
    resolved: ResolvedTarget,
    resolved_digests: Mapping[str, str],
    *,
    buildkit: bool,
) -> None:
    """Require a validated mapping to cover every eligible ref reachable from the target.

    Extra valid entries are accepted and inert, so a caller may share one pin
    mapping across several build targets.
    """
    require_complete_digests(collected_specs(resolved.spec), resolved_digests, buildkit=buildkit)


def validate_spec_digests(
    specs: Sequence[ImageSpec],
    resolved_digests: object,
    *,
    buildkit: bool,
) -> dict[str, str]:
    """Validate caller-supplied ``resolved_digests`` against an emitted spec sequence.

    A malformed mapping fails eagerly, and completeness is required only for
    refs in ``specs``, so a caller sharing one mapping across several targets may
    leave another target's pins out. Extra valid entries are accepted and inert.
    """
    validated = validate_resolved_digest_entries(resolved_digests)
    require_complete_digests(specs, validated, buildkit=buildkit)
    return validated


def validate_resolved_digests(
    resolved: ResolvedTarget,
    resolved_digests: object,
    *,
    buildkit: bool,
) -> dict[str, str]:
    """Validate caller-supplied ``resolved_digests`` and verify reachable completeness.

    A malformed mapping fails eagerly, and completeness is required only for
    refs reachable from the resolved target.
    """
    return validate_spec_digests(
        collected_specs(resolved.spec), resolved_digests, buildkit=buildkit
    )


async def resolve_spec_digests(
    specs: Sequence[ImageSpec],
    *,
    client: Any = None,
    resolver: Callable[[str], str | Awaitable[str]] | None = None,
    buildkit: bool = True,
) -> dict[str, str]:
    """Resolve manifest digests for every eligible unpinned ref in ``specs``."""
    if (client is None) == (resolver is None):
        raise SpecValidationError(
            "resolve_digests() requires exactly one of 'client' or 'resolver'"
        )
    if resolver is not None and not callable(resolver):
        raise TypeError(
            f"resolve_digests() resolver must be callable, got {type(resolver).__name__}"
        )

    refs = collect_unpinned_refs(specs, buildkit=buildkit)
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


async def resolve_digests(
    spec: ImageSpec,
    *,
    client: Any = None,
    resolver: Callable[[str], str | Awaitable[str]] | None = None,
    buildkit: bool = True,
    target_stage: str | None = None,
) -> dict[str, str]:
    """Resolve manifest digests for the unpinned image references of one build target."""
    resolved_target = resolve_target_stage(spec, target_stage)
    return await resolve_spec_digests(
        collected_specs(resolved_target.spec),
        client=client,
        resolver=resolver,
        buildkit=buildkit,
    )


def resolve_all_digests(resolved: ResolvedTarget, *, client: Any, buildkit: bool) -> dict[str, str]:
    """Resolve registry digests once for every unique pinned ref of one build target."""
    if client is None:
        return {}
    refs = collect_unpinned_refs(collected_specs(resolved.spec), buildkit=buildkit)
    resolved_digests: dict[str, str] = {}
    for ref in refs:
        registry_data = client.images.get_registry_data(ref)
        raw_digest: object = getattr(registry_data, "id", None)
        resolved_digests[ref] = _validate_resolved_provider_digest(ref, raw_digest)
    return resolved_digests


def has_unpinned_external_refs(
    resolved: ResolvedTarget,
    *,
    resolved_digests: Mapping[str, str] | None,
    buildkit: bool,
) -> bool:
    """Whether the build carries a tag-only external image reference.

    Derived from the references the build resolves and renders rather than from
    the caller's ``pin_digest`` intent, so it never diverges from the Dockerfile:
    a daemonless build resolves no digests, leaving a floating tag tag-only,
    while an already-pinned parent stage leaves nothing to refresh. Scoped to the
    resolved target's reachable subgraph, so an unreachable stage never requests
    a pull.
    """
    digests = resolved_digests or {}
    for candidate in collected_specs(resolved.spec):
        if not is_stage_base(candidate) and "@" not in pinned_from_ref(candidate, digests):
            return True
        for layer in candidate.layers:
            for ref in unpinned_image_refs(layer, buildkit=buildkit):
                if not (candidate.pin_digest and ref in digests):
                    return True
    return False
