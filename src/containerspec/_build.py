"""Build orchestration, build-context staging, and build-diagnostic redaction.

``execute_build`` drives one ``ImageSpec.build()`` call end to end: Docker client
ownership, backend selection, digest resolution, cache lookup, preflight checks,
staged-context hand-off, and redacted failure reporting. Staging, failed
Dockerfile persistence, and output-redaction discovery live here because a build
is their only consumer.

The deterministic identity a build hashes (stage graph, rendering, canonical
payload, digest resolution) lives in ``_graph`` and ``_digests``. This module
keeps ``ImageSpec`` annotation-only so the module graph stays acyclic
(``spec -> _build -> _graph, _digests``), while ``execute_build`` dispatches
staging through ``spec._prepare_build_context`` to preserve that method as the
staging patch seam.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from containerspec import _digests, _graph
from containerspec._process import (
    BARE_REDACTION_MIN_LENGTH,
    NON_SENSITIVE_LABEL_KEYS,
    SENSITIVE_KEY_MATCHER,
    RedactedText,
    bind_output_redaction,
    extract_url_redactions,
    redact_buildx_csv_value,
    redact_cmd,
    redact_text,
)
from containerspec._staging import (
    StagingHandoff,
    bind_staging_handoff,
    hash_staged_copy_sources,
    remove_tree,
    remove_tree_async,
    require_ignore_directory,
    resolve_copy_host_path,
    run_with_lease,
    stage_directory_tree,
    staged_name,
    symlinked_source_error,
)
from containerspec.backends import (
    BuildahBackend,
    BuildBackend,
    BuildError,
    BuildKitBackend,
    DockerBackend,
    DockerClientOwner,
    auto_detect_backend,
    bind_docker_client_owner,
    close_docker_client,
    enabled_attestation_options,
    ensure_attestations_supported_for_output,
    ensure_compatible_docker_clients,
    ensure_no_cache_filter_supported,
    ensure_registry_push_backend,
    ensure_single_manifest_compatibility,
    open_docker_client,
)
from containerspec.layers import (
    Arg,
    BindMount,
    Copy,
    Env,
    Label,
    RunCommands,
    RunScript,
    SecretMount,
)
from containerspec.renderers import format_directive_value
from containerspec.rootfs import MissingToolError
from containerspec.targets import (
    AtomicCacheTarget,
    BuildTarget,
    BuiltImage,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    OciArtifact,
    PreflightTarget,
    PushedImage,
    RegistryTarget,
)
from containerspec.validation import (
    SpecValidationError,
    parse_buildx_csv_fields,
    validate_bool,
    validate_build_cache_controls,
    validate_invocation_identity,
)

if TYPE_CHECKING:
    from containerspec.spec import ImageSpec

logger = logging.getLogger("containerspec")

# Memoization key for staged content hashes: the (source, staged name) pairs plus
# the layer's ignore patterns. The same sources staged to several destinations
# hash once.
type _StagedHashKey = tuple[tuple[tuple[str, str], ...], tuple[str, ...]]
# One staged source's identity: the host root it was resolved from, the
# context-relative source, its kind, and the ignore rules applied. Two layers
# referencing the same relative source from different roots stage separately,
# while the same source referenced by several layers stages once.
type _StagedSourceKey = tuple[str | None, str, bool, tuple[str, ...]]
# Staged bind sources by spec index, then layer index, then mount index.
type _StagedBindSources = dict[int, dict[int, str]]


class _StagedSources:
    """Build-context staging ledger that stages each distinct source once.

    ``Copy`` and host ``BindMount`` sources share one ledger, so the same host
    path referenced by both reaches the build context exactly once. A staged
    name is derived from content and canonical identity, never from a host
    parent, so relocating a checkout keeps the emitted Dockerfile stable.
    """

    __slots__ = ("_key_by_name", "_name_by_key", "context_dir")

    def __init__(self, context_dir: str) -> None:
        self.context_dir = context_dir
        self._key_by_name: dict[str, _StagedSourceKey] = {}
        self._name_by_key: dict[_StagedSourceKey, str] = {}

    def __len__(self) -> int:
        return len(self._key_by_name)

    def stage(
        self,
        *,
        root: str | None,
        source: str,
        source_path: Path,
        source_stat: os.stat_result,
        ignore: tuple[str, ...],
        source_hash: str | None,
        content_hash: str,
        label: str,
    ) -> str:
        """Stage one source, returning its context-relative path.

        The same identity (root, source, kind, ignore rules) stages once even
        when several layers reference it. Distinct sources that collide on the
        content-addressed name get deterministic duplicate slots, so each keeps
        its own metadata for mutation re-verification.
        """
        if stat.S_ISLNK(source_stat.st_mode):
            raise symlinked_source_error(source, label=label)
        is_dir = stat.S_ISDIR(source_stat.st_mode)
        if not is_dir and not stat.S_ISREG(source_stat.st_mode):
            raise ValueError(f"Unsupported file type for {label} staging: {source_path}")

        key: _StagedSourceKey = (root, source, is_dir, ignore)
        existing = self._name_by_key.get(key)
        if existing is not None:
            return existing

        dest_name: str | None = None
        for duplicate_index in range(len(self._key_by_name) + 1):
            candidate = staged_name(
                source,
                basename=source_path.name,
                is_dir=is_dir,
                src_hash=source_hash,
                content_hash=content_hash,
                ignore=ignore,
                duplicate_index=duplicate_index,
            )
            if candidate not in self._key_by_name:
                dest_name = candidate
                break
        if dest_name is None:  # pragma: no cover - pigeonhole bound guarantees a slot
            raise RuntimeError(f"Failed to allocate staged path for {source!r}")

        self._name_by_key[key] = dest_name
        self._key_by_name[dest_name] = key
        ctx_dest = Path(self.context_dir) / dest_name
        ctx_dest.parent.mkdir(parents=True, exist_ok=True)
        if is_dir:
            # Staging and hashing share one ordered selection, so a
            # denied-by-default tree stages exactly what it hashed.
            stage_directory_tree(source_path, ctx_dest, ignore, label=label)
        else:
            shutil.copy2(source_path, ctx_dest)
        return dest_name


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


def collect_output_redactions(
    spec: ImageSpec,
    *,
    build_args: Mapping[str, str] | None = None,
    runtime_labels: Mapping[str, str] | None = None,
    buildx_csv_values: Sequence[str] = (),
) -> dict[str, str]:
    """Collect build-scoped output redaction rules from the spec and its invocation.

    Covers ``ENV``, ``ARG``, and sensitive ``LABEL`` directives in the spec and
    its transitive stages, every ``build_args`` value, sensitive runtime target
    ``labels`` (``DockerTarget`` and ``RegistryTarget``), and credential-shaped
    values in the Buildx CSV values this build passes: external cache
    specifications and string ``provenance`` / ``sbom`` attestation attributes.

    Diagnostics are redacted through both recognized directive/flag forms and
    the bare value where the key is credential-shaped or the value is long
    enough to be an opaque secret. Raw build-argument values are never recorded
    in the canonical payload, but builders may echo them in failure output.
    """
    replacements: dict[str, str] = {}
    whole_csv_values: list[str] = []

    def _should_redact_bare(key: str, raw: str) -> bool:
        if len(raw) >= BARE_REDACTION_MIN_LENGTH:
            return True
        return len(raw) >= 4 and SENSITIVE_KEY_MATCHER.is_sensitive(key)

    def _add_bare_value(raw: str, *, formatted: str | None = None) -> None:
        replacements[raw] = "<redacted>"
        if (
            formatted is not None
            and len(formatted) >= 2
            and formatted.startswith('"')
            and formatted.endswith('"')
        ):
            unquoted_escaped = formatted[1:-1]
            if unquoted_escaped != raw:
                replacements[unquoted_escaped] = "<redacted>"

    def _add_value(directive: str, key: str, raw: str, *, formatted: str) -> None:
        replacements[f"{directive} {key}={formatted}"] = f"{directive} {key}=<redacted>"
        if _should_redact_bare(key, raw):
            _add_bare_value(raw, formatted=formatted)

    def _add_json_pair(key: str, raw: str) -> None:
        key_json = json.dumps(key)
        # JSON producers may emit raw UTF-8, ASCII escapes, or Go's HTML-safe escapes.
        for raw_json in dict.fromkeys(
            escaped
            for spelling in (json.dumps(raw), json.dumps(raw, ensure_ascii=False))
            for escaped in (
                spelling,
                spelling.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e"),
            )
        ):
            for separator in (": ", ":"):
                replacements[f"{key_json}{separator}{raw_json}"] = (
                    f'{key_json}{separator}"<redacted>"'
                )

    def _add_build_arg(key: str, raw: str) -> None:
        """Mask a non-empty build-arg value in every form a builder may echo.

        An empty value stays verbatim: it carries no secret and keeps its
        diagnostic meaning (it overrides an ``ARG`` default with nothing).
        """
        if not raw:
            return
        token = f"{key}={raw}"
        masked = f"{key}=<redacted>"
        replacements[token] = masked
        replacements[f"--build-arg {token}"] = f"--build-arg {masked}"
        replacements[f"--build-arg={token}"] = f"--build-arg={masked}"
        replacements[f"ARG {token}"] = f"ARG {masked}"
        _add_json_pair(key, raw)
        if _should_redact_bare(key, raw):
            _add_bare_value(raw)

    def _add_runtime_label(key: str, raw: str) -> None:
        if not raw or key.lower() in NON_SENSITIVE_LABEL_KEYS:
            return
        if not SENSITIVE_KEY_MATCHER.is_sensitive(key):
            return
        token = f"{key}={raw}"
        masked = f"{key}=<redacted>"
        replacements[f"--label {token}"] = f"--label {masked}"
        replacements[f"--label={token}"] = f"--label={masked}"
        replacements[token] = masked
        _add_json_pair(key, raw)
        if len(raw) >= 4:
            _add_bare_value(raw)

    def _add_buildx_csv_value(entry: str) -> None:
        if "=" not in entry:
            return
        fields = parse_buildx_csv_fields(entry)
        if fields is None:
            replacements[entry] = "<redacted>"
            return
        has_sensitive_field = False
        for key, raw in fields:
            if not raw:
                continue
            if SENSITIVE_KEY_MATCHER.is_sensitive(key):
                has_sensitive_field = True
                replacements[f"{key}={raw}"] = f"{key}=<redacted>"
                _add_json_pair(key, raw)
                if _should_redact_bare(key, raw):
                    _add_bare_value(raw)
                if "://" in raw:
                    url_redaction = extract_url_redactions(raw)
                    if url_redaction is not None:
                        _, url_secrets = url_redaction
                        for secret in url_secrets:
                            _add_bare_value(secret)
            elif "://" in raw:
                url_redaction = extract_url_redactions(raw)
                if url_redaction is None:
                    continue
                masked_url, url_secrets = url_redaction
                has_sensitive_field = True
                replacements[f"{key}={raw}"] = f"{key}={masked_url}"
                replacements[raw] = masked_url
                _add_json_pair(key, raw)
                for secret in url_secrets:
                    _add_bare_value(secret)
        if has_sensitive_field:
            # Defer the whole-entry mask until every rule is known. Retained
            # non-sensitive fields can contain a secret from another source.
            whole_csv_values.append(entry)

    for candidate in (*(s.spec for s in _graph.collect_stages(spec)), spec):
        for layer in candidate.layers:
            if isinstance(layer, Env):
                for k, v in layer.vars.items():
                    if v:
                        formatted = format_directive_value(v, expand=layer.expand)
                        _add_value("ENV", k, v, formatted=formatted)
                        if SENSITIVE_KEY_MATCHER.is_sensitive(k) or _should_redact_bare(k, v):
                            _add_json_pair(k, v)
            elif isinstance(layer, Arg) and layer.default:
                formatted = format_directive_value(
                    layer.default, expand=layer.expand, quote_empty=True
                )
                _add_value("ARG", layer.name, layer.default, formatted=formatted)
                if SENSITIVE_KEY_MATCHER.is_sensitive(layer.name) or _should_redact_bare(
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
                        and k.lower() not in NON_SENSITIVE_LABEL_KEYS
                        and SENSITIVE_KEY_MATCHER.is_sensitive(k)
                    ):
                        formatted = format_directive_value(
                            v, expand=layer.expand, always_quote=True
                        )
                        replacements[f"LABEL {k}={formatted}"] = f"LABEL {k}=<redacted>"
                        _add_json_pair(k, v)
                        if len(v) >= 4:
                            _add_bare_value(v, formatted=formatted)

    for key, raw in (build_args or {}).items():
        _add_build_arg(key, raw)
    for key, raw in (runtime_labels or {}).items():
        _add_runtime_label(key, raw)
    for entry in buildx_csv_values:
        _add_buildx_csv_value(entry)

    if whole_csv_values:
        # Mask each complete Buildx value as the builder echoes it, covering quoted
        # CSV escaping. Apply the other rules to retained fields independently, so
        # those fields are scrubbed without reprocessing structural placeholders.
        with bind_output_redaction(replacements):
            masked_entries = {
                entry: redact_buildx_csv_value(entry, apply_active=True)
                for entry in whole_csv_values
            }
        replacements.update(masked_entries)
    return replacements


def _mark_cache_hit(result: object) -> object:
    """Report a cache hit on a built-in result dataclass returned by a custom target.

    Built-in targets already return ``cached=True`` from their cache lookups; a
    custom target that constructs a built-in result from its own cache entry
    leaves the default and is normalized here.
    """
    if isinstance(result, BuiltImage | PushedImage | FirecrackerRootfs | OciArtifact):
        return replace(result, cached=True)
    return result


def _ensure_registry_push_supported(target: BuildTarget, backend: BuildBackend) -> None:
    """Fail closed before staging when a registry push cannot be honoured."""
    if not isinstance(target, RegistryTarget):
        return
    ensure_registry_push_backend(backend)
    ensure_single_manifest_compatibility(backend, oci_mediatypes=target.oci_mediatypes)


def _ensure_attestations_supported(target: BuildTarget, backend: BuildBackend) -> None:
    """Fail closed before staging when ``backend`` enables attestations ``target`` cannot carry."""
    if not isinstance(backend, BuildKitBackend):
        return
    if isinstance(target, DockerTarget):
        ensure_attestations_supported_for_output(backend, output_type="docker")
        return
    if isinstance(target, FirecrackerRootfsTarget):
        if target.converter == "mke2fs":
            ensure_attestations_supported_for_output(backend, output_type="local")
            return
        if enabled := enabled_attestation_options(backend):
            options_text = ", ".join(enabled)
            raise SpecValidationError(
                f"BuildKitBackend attestation option(s) ({options_text}) are not supported for "
                "FirecrackerRootfsTarget: ext4 rootfs images cannot carry OCI attestations. "
                "Pass provenance=False / sbom=False to disable BuildKit defaults."
            )


def prepare_build_context(
    spec: ImageSpec,
    *,
    buildkit: bool = True,
    syntax: str | None = _graph.DEFAULT_DOCKERFILE_SYNTAX,
    resolved_digests: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Stage local copy and host bind sources and render the build Dockerfile.

    Collects ``Copy`` layers and host ``BindMount`` mounts from all transitive
    stage specs and the main spec, copies their local sources into one temp
    context directory (preserving intra-tree symlinks so staged bytes match what
    was hashed), verifies auto-hashed sources have not changed since spec
    construction, and renders the build Dockerfile directly from the domain model
    with those staged context-relative source paths.

    A build context can only be staged from real local paths, so every source
    must exist on disk. An explicit ``content_hash=`` skips construction-time
    hashing, never build-time staging.

    A spec with neither copies nor host bind mounts still receives an isolated
    empty temporary context directory: the host working directory may hold
    unrelated files and must never be sent to the builder.

    Returns ``(context_path, effective_dockerfile)``.
    """
    collected_stages = _graph.collect_stages(spec)
    all_specs = (*(stage.spec for stage in collected_stages), spec)
    copy_entries: list[tuple[int, int, Copy]] = [
        (spec_idx, layer_idx, layer)
        for spec_idx, candidate in enumerate(all_specs)
        for layer_idx, layer in enumerate(candidate.layers)
        if isinstance(layer, Copy)
    ]
    bind_entries: list[tuple[int, int, int, BindMount]] = [
        (spec_idx, layer_idx, mount_idx, mount)
        for spec_idx, candidate in enumerate(all_specs)
        for layer_idx, layer in enumerate(candidate.layers)
        if isinstance(layer, RunCommands | RunScript)
        for mount_idx, mount in enumerate(layer.mounts)
        if isinstance(mount, BindMount) and mount.from_stage is None and mount.from_image is None
    ]
    staged_layer_count = len(
        {(spec_idx, layer_idx) for spec_idx, layer_idx, _ in copy_entries}
        | {(spec_idx, layer_idx) for spec_idx, layer_idx, _, _ in bind_entries}
    )

    if not copy_entries and not bind_entries:
        # Staging-free builds still hand the builders an isolated context: the
        # host working directory may contain unrelated and sensitive files,
        # and ``.`` would expose all of them to BuildKit/Buildah.
        dockerfile = _graph.render_dockerfile(
            spec,
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=resolved_digests,
        )
        return tempfile.mkdtemp(prefix="containerspec-context-"), dockerfile

    started = time.monotonic()
    logger.debug(
        "containerspec.staging.start",
        extra={
            "layer_count": staged_layer_count,
            "source_count": sum(len(layer.src_paths) for _, _, layer in copy_entries)
            + len(bind_entries),
        },
    )

    context_dir = tempfile.mkdtemp(prefix="containerspec-context-")
    staged = _StagedSources(context_dir)
    staged_by_spec: list[dict[int, tuple[str, ...]]] = [{} for _ in all_specs]
    staged_bind_by_spec: list[_StagedBindSources] = [{} for _ in all_specs]
    staged_hashes: dict[_StagedHashKey, str] = {}
    staged_bind_hashes: dict[tuple[str, str], str] = {}

    try:
        for spec_idx, layer_idx, layer in copy_entries:
            src_stats: list[tuple[str, Path, os.stat_result]] = []
            for src in layer.src_paths:
                try:
                    src_path = resolve_copy_host_path(src, layer.context_dir)
                    st = os.lstat(src_path)
                except (FileNotFoundError, NotADirectoryError):
                    raise FileNotFoundError(
                        f"copy() source {src!r} does not exist at build time. "
                        "build() stages every copy() source into the build context, so "
                        "each one must exist locally; only ignore= accepts glob "
                        "patterns. Use content_hash= to render a Dockerfile without "
                        "local sources."
                    ) from None
                src_stats.append((src, src_path, st))

            if layer.ignore:
                require_ignore_directory([st for _, _, st in src_stats])

            layer_staged: list[str] = []
            for source_idx, (src, src_path, st) in enumerate(src_stats):
                src_hash = (
                    layer.src_hashes[source_idx]
                    if layer.auto_hashed and source_idx < len(layer.src_hashes)
                    else None
                )
                layer_staged.append(
                    staged.stage(
                        root=layer.context_dir,
                        source=src,
                        source_path=src_path,
                        source_stat=st,
                        ignore=layer.ignore,
                        source_hash=src_hash,
                        content_hash=layer.content_hash,
                        label="copy()",
                    )
                )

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
                    # Hash every staged byte without re-filtering so any over-staged
                    # excluded file fails verification.
                    staged_hash = hash_staged_copy_sources(staged_pairs)
                    staged_hashes[hash_key] = staged_hash
                if staged_hash != layer.content_hash:
                    raise ValueError(
                        f"copy() source {layer.src!r} changed after spec construction "
                        f"(expected {layer.content_hash[:16]}, got {staged_hash[:16]}). "
                        "Reconstruct the ImageSpec to include the updated files."
                    )

            staged_by_spec[spec_idx][layer_idx] = tuple(layer_staged)

        for spec_idx, layer_idx, mount_idx, mount in bind_entries:
            expected_hash = mount.require_content_hash()
            source = mount.source
            if source is None:  # pragma: no cover - construction requires a host source
                raise SpecValidationError("bind mount host source cannot be empty")
            try:
                source_path = resolve_copy_host_path(source, mount.context_dir, label="bind mount")
                source_stat = os.lstat(source_path)
            except (FileNotFoundError, NotADirectoryError):
                raise FileNotFoundError(
                    f"BindMount source {source!r} does not exist at build time. build() "
                    "stages every host bind source into the build context, so each one "
                    "must exist locally; pass content_hash= to render a Dockerfile "
                    "without local sources."
                ) from None

            if mount.ignore:
                require_ignore_directory([source_stat], label="bind mount")

            dest_name = staged.stage(
                root=mount.context_dir,
                source=source,
                source_path=source_path,
                source_stat=source_stat,
                ignore=cast(tuple[str, ...], mount.ignore),
                source_hash=mount.src_hash,
                content_hash=expected_hash,
                label="bind mount",
            )
            staged_bind_by_spec[spec_idx].setdefault(layer_idx, {})[mount_idx] = dest_name

            if mount.auto_hashed:
                bind_hash_key = (source, dest_name)
                staged_hash = staged_bind_hashes.get(bind_hash_key)
                if staged_hash is None:
                    staged_hash = hash_staged_copy_sources(
                        [(source, Path(context_dir) / dest_name)], label="bind mount"
                    )
                    staged_bind_hashes[bind_hash_key] = staged_hash
                if staged_hash != expected_hash:
                    raise ValueError(
                        f"BindMount source {source!r} changed after spec construction "
                        f"(expected {expected_hash[:16]}, got {staged_hash[:16]}). "
                        "Reconstruct the ImageSpec to include the updated files."
                    )

        dockerfile = _graph.render_dockerfile(
            spec,
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=resolved_digests,
            staged_copy_sources=staged_by_spec,
            staged_bind_sources=staged_bind_by_spec,
        )
        df_path = Path(context_dir) / "Dockerfile"
        df_path.write_text(dockerfile, encoding="utf-8")
    except BaseException:
        remove_tree(context_dir)
        raise

    logger.debug(
        "containerspec.staging.complete",
        extra={
            "layer_count": staged_layer_count,
            "staged_count": len(staged),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    )
    return context_dir, dockerfile


def _reject_secret_mounts_in_build(spec: ImageSpec) -> None:
    """Reject specs containing ``SecretMount`` before ``build()`` opens clients or stages."""
    for candidate in (*(stage.spec for stage in _graph.collect_stages(spec)), spec):
        for layer in candidate.layers:
            if isinstance(layer, RunCommands | RunScript):
                for mount in layer.mounts:
                    if isinstance(mount, SecretMount):
                        raise SpecValidationError(
                            f"SecretMount({mount.id!r}) is not supported by ImageSpec.build(): "
                            "build() does not forward build secrets. Render with to_dockerfile() "
                            "and build externally with `docker buildx build --secret ...` or "
                            "`buildah build --secret ...`."
                        )


async def execute_build(
    spec: ImageSpec,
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
    """Build the target artifact for ``spec`` and return it unenriched.

    ``ImageSpec.build()`` owns the public contract, its ``@overload``s, and the
    target-specific enrichment of the returned artifact; this function owns the
    pipeline itself.

    Every invocation option is validated before a Docker client is opened or a
    backend is detected, and a selected ``target_stage`` is canonicalized to its
    declared spelling so the tag matches ``spec.tag(target_stage=...)``.
    ``resolved_digests`` entries are validated up front; their completeness is
    checked once the backend's rendering mode is known because the required
    reference set depends on it.

    ``no_cache`` and ``no_cache_filter`` bypass ContainerSpec's local target
    cache and force a fresh export. A non-empty ``no_cache_filter`` also fails
    closed on a backend that cannot honour per-stage cache bypass, both before
    any Docker I/O when the backend is explicit and right after auto-detection
    otherwise. A ``BuildKitBackend`` with ``provenance`` or ``sbom`` enabled
    bypasses the same target cache because attestations change the exported
    artifact, although the content hash and tag still describe only image
    content; disabling defaults with ``False`` preserves local target caching.
    Enabling attestations is supported only for ``RegistryTarget`` and
    ``OciTarget`` and fails closed before staging on ``DockerTarget`` and
    ``FirecrackerRootfsTarget``.

    A ``RegistryTarget`` build resolves its tag through ``resolve_tag()`` so an
    explicit registry tag wins, and rejects a built-in backend that cannot push
    before staging. The single-manifest rule (``oci_mediatypes=False`` requires
    disabled attestations) is checked in the same pre-staging window.

    Blocking Docker client, digest lookup, cache check, and build-context
    staging operations are offloaded to leased worker threads so concurrent
    builds do not block the event loop, and a worker that fails after the
    caller stopped waiting still logs its failure instead of dropping it.
    Cancelling mid-build still removes a staged context: whichever of the caller
    and the staging worker finishes second owns that removal.

    When no ``client`` is supplied, the client this function creates for a
    client-requiring target is closed on every exit path, after any in-flight
    Docker worker still leasing it has finished. A ``DockerBackend(client=...)``
    is reused instead of opening a second daemon connection, and a conflicting
    ``client`` plus ``DockerBackend(client=...)`` raises ``ValueError``.
    """
    resolved_target: BuildTarget = DockerTarget(name=target) if isinstance(target, str) else target
    _reject_secret_mounts_in_build(spec)
    validated_build_args, validated_platform, validated_syntax = validate_invocation_identity(
        build_args=build_args, platform=platform, syntax=syntax
    )
    validated_target_stage, validated_no_cache, validated_no_cache_filter = (
        validate_build_cache_controls(
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
            available=_graph.selectable_stage_names(spec),
        )
    )
    validated_pull = validate_bool(pull, field="pull") if pull is not None else None
    cache_bypass_reasons: list[str] = []
    if validated_no_cache:
        cache_bypass_reasons.append("no_cache")
    elif validated_no_cache_filter:
        cache_bypass_reasons.append("no_cache_filter")
    if backend is not None:
        # Fail before any Docker I/O when the caller named a backend that cannot
        # honour per-stage cache bypass, a registry push, or enabled attestations.
        ensure_no_cache_filter_supported(backend, validated_no_cache_filter)
        _ensure_registry_push_supported(resolved_target, backend)
        _ensure_attestations_supported(resolved_target, backend)
    prevalidated_digests = (
        _digests.validate_resolved_digest_entries(resolved_digests)
        if resolved_digests is not None
        else None
    )
    # Absent options are omitted so custom targets and backends that predate
    # any of these invocation options keep working on default builds.
    invocation_options: dict[str, Any] = {}
    if validated_build_args is not None:
        invocation_options["build_args"] = validated_build_args
    if validated_platform is not None:
        invocation_options["platform"] = validated_platform
    if validated_target_stage is not None:
        invocation_options["target_stage"] = validated_target_stage
    if validated_no_cache:
        invocation_options["no_cache"] = True
    if validated_no_cache_filter:
        invocation_options["no_cache_filter"] = validated_no_cache_filter
    runtime_labels = (
        resolved_target.labels
        if isinstance(resolved_target, DockerTarget | RegistryTarget)
        else None
    )
    buildx_csv_values: tuple[str, ...] = ()
    if isinstance(backend, BuildKitBackend):
        buildx_csv_values = (
            *backend.cache_from,
            *backend.cache_to,
            *(value for value in (backend.provenance, backend.sbom) if isinstance(value, str)),
        )

    # Redaction must be active before the Docker client is created so teardown
    # diagnostics are scrubbed like every other build message.
    with bind_output_redaction(
        collect_output_redactions(
            spec,
            build_args=validated_build_args,
            runtime_labels=runtime_labels,
            buildx_csv_values=buildx_csv_values,
        )
    ):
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
                    functools.partial(auto_detect_backend, target=resolved_target, client=client),
                    abandoned_extra={"operation": "detect_backend"},
                )
            if isinstance(backend, DockerBackend):
                ensure_compatible_docker_clients(backend.client, client)
            # Auto-detection may have selected a backend without per-stage cache
            # support, registry push support, or attestation support for this target;
            # reject before digest resolution or staging. The self-created client is
            # closed by the outer finally on this exit path.
            ensure_no_cache_filter_supported(backend, validated_no_cache_filter)
            _ensure_registry_push_supported(resolved_target, backend)
            _ensure_attestations_supported(resolved_target, backend)

            if isinstance(backend, BuildKitBackend) and enabled_attestation_options(backend):
                # Enabled attestations change the exported artifact, so a local artifact
                # cached under this content hash must not be returned for this build.
                cache_bypass_reasons.append("attestations")
            cache_bypass_reason = "+".join(cache_bypass_reasons) or None

            use_buildkit = bool(getattr(backend, "supports_buildkit", True))
            if prevalidated_digests is not None:
                _digests.require_complete_resolved_digests(
                    spec, prevalidated_digests, buildkit=use_buildkit
                )
                effective_digests: dict[str, str] | None = prevalidated_digests
            else:
                effective_digests = (
                    await run_with_lease(
                        client_owner,
                        functools.partial(
                            _digests.resolve_all_digests, spec, client=client, buildkit=use_buildkit
                        ),
                        abandoned_extra={"operation": "resolve_digests"},
                    )
                    if client is not None
                    else None
                )
            canonical = _graph.canonical_json(
                spec,
                client_present=client is not None,
                resolved_digests=effective_digests,
                buildkit=use_buildkit,
                build_args=validated_build_args,
                platform=validated_platform,
                syntax=validated_syntax,
                target_stage=validated_target_stage,
            )
            hash_str = _graph.hash_canonical_json(canonical)
            hash_16 = hash_str[:16]
            tag = (
                resolved_target.resolve_tag(hash_16)
                if isinstance(resolved_target, RegistryTarget)
                else f"{resolved_target.name}:sha-{hash_16}"
            )
            target_name = type(resolved_target).__name__

            logger.info(
                "containerspec.build.start",
                extra={
                    "target": target_name,
                    "hash": hash_16,
                    "base": spec.base,
                    "backend": type(backend).__name__,
                    "buildkit": use_buildkit,
                    **({"platform": validated_platform} if validated_platform else {}),
                    **(
                        {"target_stage": validated_target_stage}
                        if validated_target_stage is not None
                        else {}
                    ),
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
                if validated_target_stage is not None:
                    error_extra["target_stage"] = validated_target_stage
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
                message = f"Build failed for {redact_text(tag)}: {cause_summary}"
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
                if cache_bypass_reason is not None:
                    logger.info(
                        "containerspec.build.cache_bypassed",
                        extra={
                            "hash": hash_16,
                            "target": target_name,
                            "reason": cache_bypass_reason,
                        },
                    )
                elif isinstance(resolved_target, AtomicCacheTarget):
                    cached: object = await run_with_lease(
                        client_owner,
                        functools.partial(
                            resolved_target.lookup_cache, hash=hash_16, client=client
                        ),
                        abandoned_extra={"operation": "lookup_cache"},
                    )
                    if cached is not None:
                        logger.info("containerspec.build.cache_hit", extra={"hash": hash_16})
                        return _mark_cache_hit(cached)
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
                    return _mark_cache_hit(cached)

                # A bypassed build never consulted the cache, so it is not a miss.
                if cache_bypass_reason is None:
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

                effective_pull = (
                    validated_pull
                    if validated_pull is not None
                    else _digests.has_unpinned_external_refs(
                        spec, resolved_digests=effective_digests, buildkit=use_buildkit
                    )
                )

                staging = StagingHandoff()
                try:
                    context_path, dockerfile = await run_with_lease(
                        None,
                        functools.partial(
                            staging.stage,
                            functools.partial(
                                # Dispatch through the instance method to preserve
                                # ``ImageSpec._prepare_build_context`` as the staging
                                # patch seam during builds.
                                spec._prepare_build_context,  # pyright: ignore[reportPrivateUsage]
                                buildkit=use_buildkit,
                                syntax=validated_syntax,
                                resolved_digests=effective_digests,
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
                                pull=effective_pull,
                                context_path=context_path,
                                **invocation_options,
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

        complete_extra: dict[str, Any] = {"hash": hash_16, "tag": redact_text(tag)}
        if isinstance(result, PushedImage):
            complete_extra["digest_ref"] = redact_text(result.digest_ref)
        logger.info("containerspec.build.complete", extra=complete_extra)
        return result
