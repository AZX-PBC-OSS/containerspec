"""Unpinned image-reference discovery, validation, and registry digest resolution.

Collects every unique unpinned image reference across a spec's transitive build
stages, validates caller-supplied digest mappings, and resolves manifest digests
through a Docker client or a sync/async resolver. The deterministic rendering and
hashing identity that consumes these digests lives in ``_graph``.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping
from typing import TYPE_CHECKING, Any, cast

from containerspec._graph import (
    collect_stages,
    is_stage_base,
    pinned_from_ref,
    unpinned_image_ref,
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


def collect_unpinned_refs(spec: ImageSpec, *, buildkit: bool) -> tuple[str, ...]:
    """Collect deduplicated unpinned image refs eligible for digest pinning.

    Validates ``buildkit=False`` compatibility for every layer across all
    collected stages and ``spec`` before returning, so a spec that portable
    rendering cannot express fails before any registry work.
    """
    stages = collect_stages(spec)
    specs = (*(s.spec for s in stages), spec)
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

    def _collect_from_spec(candidate: ImageSpec) -> None:
        if not is_stage_base(candidate):
            _add(candidate.base, eligible=candidate.pin_digest)
        for layer in candidate.layers:
            ref = unpinned_image_ref(layer, buildkit=buildkit)
            if ref is not None:
                _add(ref, eligible=candidate.pin_digest)

    for stage in stages:
        _collect_from_spec(stage.spec)
    _collect_from_spec(spec)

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


def require_complete_resolved_digests(
    spec: ImageSpec,
    resolved_digests: Mapping[str, str],
    *,
    buildkit: bool,
) -> None:
    """Require a validated mapping to cover every eligible unpinned image ref."""
    required_refs = collect_unpinned_refs(spec, buildkit=buildkit)
    missing = [ref for ref in required_refs if ref not in resolved_digests]
    if missing:
        missing_str = ", ".join(repr(ref) for ref in missing)
        raise SpecValidationError(
            f"resolved_digests is missing digest(s) for unpinned image reference(s): {missing_str}"
        )


def validate_resolved_digests(
    spec: ImageSpec,
    resolved_digests: object,
    *,
    buildkit: bool,
) -> dict[str, str]:
    """Validate caller-supplied ``resolved_digests`` and verify completeness."""
    validated = validate_resolved_digest_entries(resolved_digests)
    require_complete_resolved_digests(spec, validated, buildkit=buildkit)
    return validated


async def resolve_digests(
    spec: ImageSpec,
    *,
    client: Any = None,
    resolver: Callable[[str], str | Awaitable[str]] | None = None,
    buildkit: bool = True,
) -> dict[str, str]:
    """Resolve manifest digests for all eligible unpinned image references."""
    if (client is None) == (resolver is None):
        raise SpecValidationError(
            "resolve_digests() requires exactly one of 'client' or 'resolver'"
        )
    if resolver is not None and not callable(resolver):
        raise TypeError(
            f"resolve_digests() resolver must be callable, got {type(resolver).__name__}"
        )

    refs = collect_unpinned_refs(spec, buildkit=buildkit)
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


def resolve_all_digests(spec: ImageSpec, *, client: Any, buildkit: bool) -> dict[str, str]:
    """Resolve registry digests once for all unique pinned image refs across stages and spec."""
    if client is None:
        return {}
    refs = collect_unpinned_refs(spec, buildkit=buildkit)
    resolved: dict[str, str] = {}
    for ref in refs:
        registry_data = client.images.get_registry_data(ref)
        raw_digest: object = getattr(registry_data, "id", None)
        resolved[ref] = _validate_resolved_provider_digest(ref, raw_digest)
    return resolved


def has_unpinned_external_refs(
    spec: ImageSpec,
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
    for candidate in (*(stage.spec for stage in collect_stages(spec)), spec):
        if not is_stage_base(candidate) and "@" not in pinned_from_ref(candidate, digests):
            return True
        for layer in candidate.layers:
            ref = unpinned_image_ref(layer, buildkit=buildkit)
            if ref is not None and not (candidate.pin_digest and ref in digests):
                return True
    return False
