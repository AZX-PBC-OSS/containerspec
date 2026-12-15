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
from dataclasses import dataclass, replace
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
    ContextPlacement,
    ContextSource,
    CopySourceExpansionError,
    StagingHandoff,
    bind_staging_handoff,
    context_relative_path,
    expand_copy_source_globs,
    has_glob_meta,
    hash_staged_copy_sources,
    iter_tree_entries,
    plan_context_layout,
    preserved_ancestors,
    remove_tree,
    remove_tree_async,
    require_ignore_directory,
    resolve_copy_host_path,
    run_with_lease,
    stage_directory_tree,
    staged_name,
    strict_prefixes,
    symlinked_source_error,
    validate_tree_selection,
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
    bind_staged_context_ignorefile_neutralization,
    close_docker_client,
    enabled_attestation_options,
    ensure_attestations_supported_for_output,
    ensure_compatible_docker_clients,
    ensure_copy_parents_supported,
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
    SecretMount,
    layer_mounts,
)
from containerspec.renderers import format_directive_value
from containerspec.rootfs import MissingToolError
from containerspec.targets import (
    AtomicCacheTarget,
    BuildTarget,
    BuiltImage,
    DockerAliasError,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    OciArtifact,
    PreflightTarget,
    PushedImage,
    RegistryTarget,
    apply_docker_extra_tags,
    ensure_docker_extra_tags,
    extra_tag_log_fields,
    lookup_docker_cache_image,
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
_DEFAULT_DOCKER_LOOKUP_CACHE = DockerTarget.lookup_cache

# Memoization key for staged content hashes: the (source, staged path) pairs,
# the layer's ``parents`` mode, and its ignore patterns. The same sources at the
# same staged paths hash once per framing mode.
type _StagedHashKey = tuple[tuple[tuple[str, Path], ...], bool, tuple[str, ...]]
# Build-scoped directory walk cache keyed by (real host path, ignore rules) so
# repeated references to the same directory tree walk and retain one selection.
type _WalkedTreeEntries = tuple[tuple[str, Path, os.stat_result], ...]
type _WalkedTreeCache = dict[tuple[str, tuple[str, ...]], _WalkedTreeEntries]
# One staged source's identity: the resolved real host path, its kind, and the
# ignore rules applied. Distinct host paths (including same relative names under
# different context roots) stage separately, while equivalent spellings of the
# same real host path (such as "./pkg" and "pkg") stage once.
type _StagedSourceKey = tuple[str, bool, tuple[str, ...]]
# A ledger key: one source's identity plus the destination it was placed at and,
# for a synthetic ``COPY --parents`` fallback, its preserved relative path and
# real context root. A repository-relative reference, a flat synthetic copy, and
# parent-preserving synthetic copies of one host file each stage their own entry
# instead of silently sharing whichever preserved ancestor metadata was claimed first.
type _StagedPlacementKey = tuple[_StagedSourceKey, str | None, str | None, str | None]
# Staged bind sources by spec index, then layer index, then mount index.
type _StagedBindSources = dict[int, dict[int, str]]


@dataclass(frozen=True, slots=True)
class _StagedEntry:
    """One staged source: where its bytes sit and what the Dockerfile selects.

    The two differ for a synthetic ``COPY --parents`` fallback, which reads
    ``ctx_<digest>/./<relative path>`` so BuildKit preserves the relative path
    while the bytes live under the ``ctx_<digest>`` prefix. Every other
    placement reads the same path it writes.
    """

    disk_path: str
    selector: str


@dataclass(frozen=True, slots=True)
class _StagingRequest:
    """One local source a build must place inside its isolated context.

    Carries the layer's staging inputs beside the repository-relative facts the
    layout planner needs, so a source's selection is walked and its identity
    resolved exactly once per build.
    """

    source: str
    host_path: Path
    source_stat: os.stat_result
    ignore: tuple[str, ...]
    source_hash: str | None
    content_hash: str
    label: str
    context: ContextSource
    parents: bool = False

    @property
    def identity(self) -> _StagedSourceKey:
        """The staging identity: real host path, kind, and ignore rules."""
        return (self.context.real_path, self.context.is_dir, self.ignore)


class _StagedSources:
    """Build-context staging ledger that stages each distinct source once.

    ``Copy`` and host ``BindMount`` sources share one ledger, so equivalent
    references at the same destination reuse their staged content. A source
    whose layout placement is repository-relative keeps that path; the rest get
    a name derived from content and canonical identity, never from a host parent,
    so relocating a checkout keeps the emitted Dockerfile stable. A synthetic
    ``COPY --parents`` fallback nests its preserved relative path under that
    generated prefix, so the image never receives the ``ctx_<sha256>`` wrapper.
    """

    __slots__ = (
        "_next_duplicate_index",
        "_root_by_placement",
        "_taken_paths",
        "_taken_prefixes",
        "context_dir",
    )

    def __init__(self, context_dir: str, *, reserved: Sequence[str] = ()) -> None:
        self.context_dir = context_dir
        self._root_by_placement: dict[_StagedPlacementKey, str] = {}
        # Every context-relative name in use, case-folded: the repository paths
        # this build reserves plus each generated name handed out below. Generated
        # names avoid all of them, so a synthetic root can never shadow a real path.
        # Keeping each in-use name's strict prefixes as well makes an ancestor or
        # descendant collision one lookup per path segment.
        self._taken_paths: set[str] = set()
        self._taken_prefixes: set[str] = set()
        # Where to resume the duplicate counter, keyed by the index-0 name each
        # source generates. Names only ever become taken, so an index already
        # handed out stays taken and resuming there never skips an available slot.
        self._next_duplicate_index: dict[str, int] = {}
        for name in reserved:
            self._take(name)

    def __len__(self) -> int:
        return len(self._root_by_placement)

    def stage(self, request: _StagingRequest, placement: ContextPlacement) -> _StagedEntry:
        """Stage one source, returning where it landed and what the build selects.

        A repository-relative placement is already planned: copy into that path
        when ``writes_content`` is set, and otherwise record the path an ancestor
        already staged. A synthetic placement allocates ``ctx_<sha256>`` and
        stages there, nested under the source's preserved relative path for a
        ``COPY --parents`` fallback. The same source placed at the same
        destination stages once; each request still selects its own spelling, so
        ``"web"`` and ``"./web"`` both render exactly as the caller wrote them.
        """
        if stat.S_ISLNK(request.source_stat.st_mode):
            raise symlinked_source_error(request.source, label=request.label)
        is_dir = request.context.is_dir
        if not is_dir and not stat.S_ISREG(request.source_stat.st_mode):
            raise ValueError(
                f"Unsupported file type for {request.label} staging: {request.host_path}"
            )

        preserved = _preserved_relative_path(request, placement)
        key: _StagedPlacementKey = (
            request.identity,
            placement.destination,
            preserved,
            request.context.context_root if preserved is not None else None,
        )
        if key in self._root_by_placement:
            return _staged_entry(request, placement, preserved, self._root_by_placement[key])

        root = (
            placement.destination
            if placement.destination is not None
            else self._allocate(request, parents_path=preserved)
        )
        entry = _staged_entry(request, placement, preserved, root)
        self._root_by_placement[key] = root
        if entry.disk_path:
            self._take(entry.disk_path)
        if not placement.writes_content:
            if is_dir:
                # Reusing an ancestor's bytes must not widen this source's own
                # symlink containment boundary or skip its special-file checks.
                staged_root = Path(self.context_dir) / entry.disk_path
                validate_tree_selection(
                    staged_root, iter_tree_entries(staged_root, ()), label=request.label
                )
            return entry

        destination = (
            Path(self.context_dir) / entry.disk_path if entry.disk_path else Path(self.context_dir)
        )
        if is_dir:
            stage_directory_tree(
                request.host_path,
                destination,
                request.ignore,
                label=request.label,
                entries=request.context.entries,
                dirs_exist_ok=entry.disk_path == "",
            )
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(request.host_path, destination)
        return entry

    def _take(self, path: str) -> None:
        """Record a context-relative name, case-folded, as in use."""
        folded = path.casefold()
        if not folded:
            return
        self._taken_paths.add(folded)
        self._taken_prefixes.update(strict_prefixes(folded))

    def _path_is_free(self, candidate: str) -> bool:
        """Whether a context-relative name overlaps nothing already in use."""
        folded = candidate.casefold()
        if folded in self._taken_paths or folded in self._taken_prefixes:
            return False
        return not any(prefix in self._taken_paths for prefix in strict_prefixes(folded))

    def _allocate(self, request: _StagingRequest, *, parents_path: str | None) -> str:
        """Allocate a deterministic synthetic name that collides with nothing in use."""
        # A ``COPY --parents`` fallback nests the preserved path under a single
        # deterministic prefix rather than a basename.
        basename = "" if parents_path is not None else request.host_path.name
        # The generated name hashes the canonical source identity, not the host
        # path, so equal content from different host parents resumes at the same
        # counter instead of rescanning names already handed out. A directory
        # names only its digest, so its host basename must not split the counter.
        # The index-0 name doubles as the counter key because it is derived from
        # exactly the inputs ``staged_name`` hashes: an auto-hashed source names
        # itself by its per-source digest alone, so its layer's combined digest
        # (which moves with every unrelated sibling) must not split the counter.
        base_name = _staged_candidate(
            request, basename=basename, parents_path=parents_path, duplicate_index=0
        )
        start = self._next_duplicate_index.get(base_name, 0)
        # One more candidate than names in use leaves a free slot: every earlier
        # index for this base name is already taken, and each other taken name can
        # block at most one candidate name.
        for duplicate_index in range(start, start + len(self._taken_paths) + 1):
            candidate = (
                base_name
                if duplicate_index == 0
                else _staged_candidate(
                    request,
                    basename=basename,
                    parents_path=parents_path,
                    duplicate_index=duplicate_index,
                )
            )
            if self._path_is_free(candidate):
                self._next_duplicate_index[base_name] = duplicate_index + 1
                return candidate
        raise RuntimeError(  # pragma: no cover - pigeonhole bound guarantees a slot
            f"Failed to allocate staged path for {request.source!r}"
        )


def _staged_candidate(
    request: _StagingRequest,
    *,
    basename: str,
    parents_path: str | None,
    duplicate_index: int,
) -> str:
    """The staged name ``request`` generates at one duplicate index."""
    return staged_name(
        request.source,
        basename=basename,
        is_dir=request.context.is_dir,
        src_hash=request.source_hash,
        content_hash=request.content_hash,
        ignore=request.ignore,
        duplicate_index=duplicate_index,
        parents_path=parents_path,
    )


def _staged_entry(
    request: _StagingRequest,
    placement: ContextPlacement,
    preserved: str | None,
    root: str,
) -> _StagedEntry:
    """Pair a staged source's disk path with the selector the Dockerfile carries.

    A repository-relative source selects the caller's own spelling, so the
    emitted ``COPY`` and bind ``source=`` read exactly as ``to_dockerfile()``
    wrote them. A synthetic ``COPY --parents`` fallback reads
    ``ctx_<digest>/./<relative path>``: BuildKit strips everything up to ``/./``
    before appending the path, so the prefix never reaches the image while the
    source keeps its parent directories.
    """
    if placement.destination is not None:
        return _StagedEntry(disk_path=root, selector=request.source)
    if preserved is None:
        return _StagedEntry(disk_path=root, selector=root)
    return _StagedEntry(disk_path=f"{root}/{preserved}", selector=f"{root}/./{preserved}")


def _preserved_relative_path(request: _StagingRequest, placement: ContextPlacement) -> str | None:
    """The relative path a synthetic ``COPY --parents`` fallback must preserve.

    Repository-relative placements and flat ``parents=False`` copies keep the
    generated name itself, so only a fallback ``parents=True`` source contributes
    a preserved path (and therefore its own ledger key).
    """
    if placement.destination is not None or not request.parents:
        return None
    return context_relative_path(request.source)


def _apply_preserved_ancestor_modes(
    context_dir: str,
    requests: Sequence[_StagingRequest],
    entries: Sequence[_StagedEntry],
) -> None:
    """Give each staged ``COPY --parents`` ancestor the mode BuildKit carries into the image.

    Staging creates missing parent directories with the process umask, but
    ``COPY --parents`` copies every directory between the context root and the
    source into the image with the mode it has in the build context. Setting
    those modes after all writes keeps the staged context faithful to a raw build
    of the same repository, and lets build-time re-verification catch a
    parent-directory mode edit. Ancestors are updated deepest-first so an outer
    directory without search permission does not block chmod on its descendants.
    """
    context_root = Path(context_dir).resolve()
    for request, entry in zip(requests, entries, strict=True):
        if not request.parents:
            continue
        ancestor_path = Path(_staged_path(context_dir, entry.disk_path)).parent
        for ancestor in reversed(request.context.ancestors):
            resolved = ancestor_path.resolve()
            if resolved == context_root or not resolved.is_relative_to(context_root):
                raise ValueError(
                    f"Preserved ancestor path {ancestor_path} escapes staged context root "
                    f"{context_root}"
                )
            os.chmod(resolved, ancestor.mode)
            ancestor_path = ancestor_path.parent


def _staging_request(
    *,
    source: str,
    host_path: Path,
    source_stat: os.stat_result,
    ignore: tuple[str, ...],
    source_hash: str | None,
    content_hash: str,
    label: str,
    context_dir: str | None,
    walked_trees: _WalkedTreeCache,
    parents: bool = False,
) -> _StagingRequest:
    """Build one staging request, walking each distinct directory tree once per build."""
    real_path = os.path.realpath(host_path)
    is_dir = stat.S_ISDIR(source_stat.st_mode)
    entries: _WalkedTreeEntries = ()
    if is_dir:
        walk_key = (real_path, ignore)
        cached = walked_trees.get(walk_key)
        if cached is None:
            # This selection decides collision analysis and staging, so one walk
            # per (real_path, ignore) is shared across repeated references.
            cached = tuple(iter_tree_entries(host_path, ignore))
            walked_trees[walk_key] = cached
        entries = cached
    preserved = context_relative_path(source)
    return _StagingRequest(
        source=source,
        host_path=host_path,
        source_stat=source_stat,
        ignore=ignore,
        source_hash=source_hash,
        content_hash=content_hash,
        label=label,
        context=ContextSource(
            real_path=real_path,
            context_root=os.path.realpath(context_dir) if context_dir is not None else None,
            relative_path=preserved if context_dir is not None else "",
            is_dir=is_dir,
            entries=entries,
            ancestors=(preserved_ancestors(host_path, preserved) if parents else ()),
        ),
        parents=parents,
    )


_GLOB_DRIFT_HINT = "Reconstruct the ImageSpec to include the updated files."


def _missing_copy_source_message(layer: Copy, source: str) -> str:
    """Explain a ``copy()`` source that is missing when the build context is staged.

    An unexpanded glob pattern reaches staging only when hashing was skipped
    through an explicit ``content_hash=`` or ``hash_copies=False``, because an
    auto-hashed ``parents=True`` call expands its globs at construction time. The
    diagnostic names the spellings that do stage the intended files.
    """
    message = (
        f"copy() source {source!r} does not exist at build time. build() stages "
        "every copy() source into the build context, so each one must exist locally."
    )
    if has_glob_meta(source) and not layer.auto_hashed:
        return (
            f"{message} A glob source expands only for an auto-hashed "
            "copy(..., parents=True), so list the literal paths it should match, or "
            "drop content_hash= and pass parents=True (with hash_copies=True)."
        )
    if layer.auto_hashed:
        return (
            f"{message} Either provide a local path that exists, or pass content_hash= "
            "to render a Dockerfile without local sources."
        )
    return message


def _require_unchanged_glob_match_set(layer: Copy) -> None:
    """Fail when the files matching a layer's recorded glob sources moved since hashing.

    ``Copy.src`` is the literal snapshot the spec hashed and ``Copy.source_patterns``
    the spellings that produced it. Re-expanding those spellings before anything is
    staged turns a file added, removed, or renamed in between into one bounded error
    instead of a silently different build context. A change that keeps the match set
    identical stays invisible here on purpose: the staged bytes are re-verified
    against the recorded hash afterwards.
    """
    if not layer.source_patterns:
        return
    patterns = layer.source_patterns
    summary = (
        f"copy() glob source(s) {patterns!r} changed after spec construction: "
        f"expected {len(layer.src_paths)} matched path(s)"
    )
    try:
        current = expand_copy_source_globs(patterns, context_dir=layer.context_dir)
    except CopySourceExpansionError as exc:
        # The cause names the pattern and root that no longer match anything, and a
        # build failure log carries only this message, not the chained traceback.
        difference = _first_match_set_difference(layer.src_paths, exc.paths)
        raise ValueError(
            f"{summary}, got {len(exc.paths)}; {difference}. {exc} {_GLOB_DRIFT_HINT}"
        ) from exc
    except FileNotFoundError as exc:
        raise ValueError(f"{summary}, got 0 because {exc} {_GLOB_DRIFT_HINT}") from exc
    if current.paths == layer.src_paths:
        return
    raise ValueError(
        f"{summary}, got {len(current.paths)}; "
        f"{_first_match_set_difference(layer.src_paths, current.paths)}. {_GLOB_DRIFT_HINT}"
    )


def _first_match_set_difference(expected: tuple[str, ...], current: tuple[str, ...]) -> str:
    """Describe the first difference between a snapshot and a fresh expansion.

    Walking both ordered tuples in step locates the first changed, added, or
    removed path. Reporting only that path keeps the diagnostic bounded however
    large the matched set grows.
    """
    for want, got in zip(expected, current, strict=False):
        if want != got:
            return f"first differing path expected {want!r}, got {got!r}"
    if len(current) > len(expected):
        return f"first differing path {current[len(expected)]!r} is newly matched"
    return f"first differing path {expected[len(current)]!r} is no longer matched"


def _copy_requests(layer: Copy, *, walked_trees: _WalkedTreeCache) -> list[_StagingRequest]:
    """Resolve every source of one ``Copy`` layer into a staging request."""
    _require_unchanged_glob_match_set(layer)
    requests: list[_StagingRequest] = []
    for source_index, source in enumerate(layer.src_paths):
        try:
            host_path = resolve_copy_host_path(source, layer.context_dir)
            source_stat = os.lstat(host_path)
        except (FileNotFoundError, NotADirectoryError):
            raise FileNotFoundError(_missing_copy_source_message(layer, source)) from None
        requests.append(
            _staging_request(
                source=source,
                host_path=host_path,
                source_stat=source_stat,
                ignore=layer.ignore,
                source_hash=(
                    layer.src_hashes[source_index]
                    if layer.auto_hashed and source_index < len(layer.src_hashes)
                    else None
                ),
                content_hash=layer.content_hash,
                label="copy()",
                context_dir=layer.context_dir,
                walked_trees=walked_trees,
                parents=layer.parents,
            )
        )
    if layer.ignore:
        require_ignore_directory([request.source_stat for request in requests])
    return requests


def _bind_request(mount: BindMount, *, walked_trees: _WalkedTreeCache) -> _StagingRequest:
    """Resolve one host ``BindMount`` source into a staging request."""
    expected_hash = mount.require_content_hash()
    source = mount.source
    if source is None:  # pragma: no cover - construction requires a host source
        raise SpecValidationError("bind mount host source cannot be empty")
    try:
        host_path = resolve_copy_host_path(source, mount.context_dir, label="bind mount")
        source_stat = os.lstat(host_path)
    except (FileNotFoundError, NotADirectoryError):
        message = (
            f"BindMount source {source!r} does not exist at build time. build() "
            "stages every host bind source into the build context, so each one "
            "must exist locally."
        )
        if mount.auto_hashed:
            message = (
                f"{message} Pass content_hash= or construct the spec with "
                "hash_copies=False to render a Dockerfile without local sources."
            )
        raise FileNotFoundError(message) from None
    if mount.ignore:
        require_ignore_directory([source_stat], label="bind mount")
    return _staging_request(
        source=source,
        host_path=host_path,
        source_stat=source_stat,
        ignore=cast(tuple[str, ...], mount.ignore),
        source_hash=mount.src_hash,
        content_hash=expected_hash,
        label="bind mount",
        context_dir=mount.context_dir,
        walked_trees=walked_trees,
    )


def _staged_path(context_dir: str, disk_path: str) -> str:
    """Absolute path of a context-relative disk path, with ``""`` the context root."""
    return str(Path(context_dir) / disk_path) if disk_path else context_dir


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
    its transitive stages (a targeted build passes the selected stage's spec, so
    only stages it can render contribute, while the merged file-global ``ARG``
    prelude still includes declarations projected from sibling or downstream
    stages on a targeted build or ``DockerfileSpec`` handle), every
    ``build_args`` value, sensitive runtime target ``labels`` (``DockerTarget``
    and ``RegistryTarget``), and credential-shaped values in the Buildx CSV
    values this build passes: external cache specifications and string
    ``provenance`` / ``sbom`` attestation attributes.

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

    def _add_arg_redaction(arg: Arg, *, include_comment: bool) -> None:
        """Mask one ``ARG`` default in the directive and its diagnostic forms.

        ``include_comment`` is false for a file-global ``ARG``, which has no
        generated ``# arg(...)`` annotation, so no replacement is fabricated for
        a line the renderer never emits.
        """
        if not arg.default:
            return
        formatted = format_directive_value(arg.default, expand=arg.expand, quote_empty=True)
        _add_value("ARG", arg.name, arg.default, formatted=formatted)
        if SENSITIVE_KEY_MATCHER.is_sensitive(arg.name) or _should_redact_bare(
            arg.name, arg.default
        ):
            if include_comment:
                replacements[f'# arg("{arg.name}", {json.dumps(arg.default)})'] = (
                    f'# arg("{arg.name}", "<redacted>")'
                )
            _add_json_pair("default", arg.default)

    stages = _graph.collect_stages(spec)
    candidates = (*(stage.spec for stage in stages), spec)
    for arg in _graph.effective_global_args(spec, stages):
        _add_arg_redaction(arg, include_comment=False)

    for candidate in candidates:
        for layer in candidate.layers:
            if isinstance(layer, Env):
                for k, v in layer.vars.items():
                    if v:
                        formatted = format_directive_value(v, expand=layer.expand)
                        _add_value("ENV", k, v, formatted=formatted)
                        if SENSITIVE_KEY_MATCHER.is_sensitive(k) or _should_redact_bare(k, v):
                            _add_json_pair(k, v)
            elif isinstance(layer, Arg):
                _add_arg_redaction(layer, include_comment=True)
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
    embed_dockerfile: bool = True,
    target_stage: str | None = None,
) -> tuple[str, str]:
    """Stage local copy and host bind sources and render the build Dockerfile.

    Collects ``Copy`` layers and host ``BindMount`` mounts from the specs this
    build emits, copies their local sources into one temp context directory
    (preserving intra-tree symlinks so staged bytes match what was hashed),
    verifies auto-hashed sources, including the files each auto-hashed glob matched,
    have not changed since spec construction, and
    renders the build Dockerfile directly from the domain model with those staged
    context-relative source paths.

    ``target_stage`` selects one named stage of a multi-stage spec. Only that
    stage and its transitive upstream stages are staged and rendered: their
    ``Copy`` sources must exist on disk and are verified, while a downstream or
    sibling stage's sources are never read. The rendered Dockerfile's final stage
    is ``FROM ... AS <selected stage>``, so the emitted file is self-contained for
    the ``--target`` the caller forwards separately.

    A source given an explicit ``context_dir`` keeps its repository-relative path
    inside the staged context whenever every other source in the build agrees on
    what that path holds, so the emitted ``COPY`` and bind ``source=`` selectors
    match the ones a raw ``docker buildx build ... <repo>`` emits and BuildKit
    layer caches can be shared. Every conflict, and every source without a
    ``context_dir``, falls back to a synthetic ``ctx_<sha256>`` path.

    A ``Copy(parents=True)`` source keeps the same placement rules and then reads
    the repository-relative path it needs. A repository-relative placement
    selects the caller's spelling, so it shares staged bytes with a ``COPY .`` of
    the same root. A synthetic fallback stages the source's preserved relative
    path under its ``ctx_<sha256>`` prefix and selects
    ``ctx_<sha256>/./<relative path>``, which BuildKit resolves to the preserved
    path under the destination without ever writing the prefix into the image.
    Either way each preserved ancestor directory receives its own host mode in
    the staged context, because ``COPY --parents`` copies those modes into the
    image alongside the path.

    ``embed_dockerfile`` writes the rendered Dockerfile into the staged context
    and reserves the paths it occupies. A backend that receives the Dockerfile
    separately passes ``False`` so a context-root ``COPY .`` keeps its path.

    A build context can only be staged from real local paths, so every source
    must exist on disk. An explicit ``content_hash=`` skips construction-time
    hashing, never build-time staging.

    A spec with neither copies nor host bind mounts still receives an isolated
    empty temporary context directory: the host working directory may hold
    unrelated files and must never be sent to the builder.

    Returns ``(context_path, effective_dockerfile)``.
    """
    resolved = _graph.resolve_target_stage(spec, target_stage)
    all_specs = _graph.collected_specs(resolved.spec)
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
        for mount_idx, mount in enumerate(layer_mounts(layer))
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
            target_stage=target_stage,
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
    try:
        walked_trees: _WalkedTreeCache = {}
        requests: list[_StagingRequest] = []
        copy_groups: list[tuple[int, int, Copy, tuple[int, ...]]] = []
        for spec_idx, layer_idx, layer in copy_entries:
            layer_requests = _copy_requests(layer, walked_trees=walked_trees)
            start = len(requests)
            requests.extend(layer_requests)
            copy_groups.append((spec_idx, layer_idx, layer, tuple(range(start, len(requests)))))
        bind_groups: list[tuple[int, int, int, BindMount, int]] = []
        for spec_idx, layer_idx, mount_idx, mount in bind_entries:
            bind_groups.append((spec_idx, layer_idx, mount_idx, mount, len(requests)))
            requests.append(_bind_request(mount, walked_trees=walked_trees))

        layout = plan_context_layout(
            [request.context for request in requests], embed_dockerfile=embed_dockerfile
        )
        staged = _StagedSources(
            context_dir,
            reserved=[
                placement.destination
                for placement in layout.placements
                if placement.destination is not None
            ],
        )
        entries_by_index = {
            index: staged.stage(requests[index], placement)
            for index, placement in layout.staging_order()
        }
        staged_entries = [entries_by_index[index] for index in range(len(requests))]
        _apply_preserved_ancestor_modes(context_dir, requests, staged_entries)

        staged_by_spec: list[dict[int, tuple[str, ...]]] = [{} for _ in all_specs]
        staged_bind_by_spec: list[_StagedBindSources] = [{} for _ in all_specs]
        staged_hashes: dict[_StagedHashKey, str] = {}
        staged_bind_hashes: dict[tuple[str, str], str] = {}

        for spec_idx, layer_idx, layer, indices in copy_groups:
            staged_by_spec[spec_idx][layer_idx] = tuple(
                staged_entries[index].selector for index in indices
            )
            if not layer.auto_hashed:
                continue
            # Every staged byte is hashed again without re-filtering, so any
            # over-staged excluded file fails verification even when an ancestor
            # copy already placed this source. A ``COPY --parents`` layer frames
            # the preserved path exactly as construction-time hashing did.
            staged_pairs = tuple(
                (
                    requests[index].source,
                    Path(_staged_path(context_dir, staged_entries[index].disk_path)),
                )
                for index in indices
            )
            hash_key: _StagedHashKey = (staged_pairs, layer.parents, layer.ignore)
            staged_hash = staged_hashes.get(hash_key)
            if staged_hash is None:
                staged_hash = hash_staged_copy_sources(staged_pairs, parents=layer.parents)
                staged_hashes[hash_key] = staged_hash
            if staged_hash != layer.content_hash:
                raise ValueError(
                    f"copy() source {layer.src!r} changed after spec construction "
                    f"(expected {layer.content_hash[:16]}, got {staged_hash[:16]}). "
                    "Reconstruct the ImageSpec to include the updated files."
                )

        for spec_idx, layer_idx, mount_idx, mount, index in bind_groups:
            expected_hash = mount.require_content_hash()
            source = requests[index].source
            staged_bind_by_spec[spec_idx].setdefault(layer_idx, {})[mount_idx] = staged_entries[
                index
            ].selector
            if not mount.auto_hashed:
                continue
            staged_path = _staged_path(context_dir, staged_entries[index].disk_path)
            bind_hash_key = (source, staged_path)
            staged_hash = staged_bind_hashes.get(bind_hash_key)
            if staged_hash is None:
                staged_hash = hash_staged_copy_sources(
                    [(source, Path(staged_path))], label="bind mount"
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
            target_stage=target_stage,
            buildkit=buildkit,
            syntax=syntax,
            resolved_digests=resolved_digests,
            staged_copy_sources=staged_by_spec,
            staged_bind_sources=staged_bind_by_spec,
        )
        if embed_dockerfile:
            (Path(context_dir) / "Dockerfile").write_text(dockerfile, encoding="utf-8")
    except BaseException:
        remove_tree(context_dir)
        raise

    logger.debug(
        "containerspec.staging.complete",
        extra={
            "layer_count": staged_layer_count,
            "staged_count": len(staged),
            "relative_source_count": layout.relative_source_count,
            "fallback_source_count": layout.fallback_source_count,
            "fallback_reasons": ",".join(layout.fallback_reasons),
            "elapsed_seconds": round(time.monotonic() - started, 3),
        },
    )
    return context_dir, dockerfile


def _reject_secret_mounts_in_build(spec: ImageSpec) -> None:
    """Reject ``SecretMount`` layers in the caller's selected build projection.

    ``execute_build`` supplies ``resolved_stage.spec``, so a targeted build
    checks only the selected stage and its transitive upstream stages before
    opening clients or staging.
    """
    for candidate in _graph.collected_specs(spec):
        for layer in candidate.layers:
            for mount in layer_mounts(layer):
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

    A targeted build works strictly on the selected stage and its transitive
    upstream stages. Secret-mount, ``Copy(parents=True)``, digest completeness,
    registered-digest lookup, output-redaction, ``--pull``, staging, rendering,
    and result metadata all follow that projection, so a downstream or sibling
    stage's sources, references, and features are never read. ``no_cache_filter``
    is validated against the same reachable stage names: a filter naming a stage
    this build will not build fails closed before any I/O instead of being
    forwarded to a builder that never sees it. The full stage graph is still
    validated first, so a conflicting graph fails closed even when the selected
    stage is unrelated to the conflict.

    ``no_cache`` and ``no_cache_filter`` bypass ContainerSpec's local target
    cache and force a fresh export. A non-empty ``no_cache_filter`` also fails
    closed on a backend that cannot honour per-stage cache bypass, both before
    any Docker I/O when the backend is explicit and right after auto-detection
    otherwise. A spec that uses ``Copy(parents=True)`` fails closed the same way
    on ``BuildahBackend``, where parent-preserving copies are not enabled. A
    ``BuildKitBackend`` with ``provenance`` or ``sbom`` enabled bypasses the same
    target cache because attestations change the exported artifact, although the
    content hash and tag still describe only image content; disabling defaults
    with ``False`` preserves local target caching.
    Enabling attestations is supported only for ``RegistryTarget`` and
    ``OciTarget`` and fails closed before staging on ``DockerTarget`` and
    ``FirecrackerRootfsTarget``.

    A ``RegistryTarget`` build resolves its tag through ``resolve_tag()`` so an
    explicit registry tag wins, and rejects a built-in backend that cannot push
    before staging. The single-manifest rule (``oci_mediatypes=False`` requires
    disabled attestations) is checked in the same pre-staging window. Effective
    ``extra_tags`` are forwarded to the backend export as full references, so
    one push publishes every tag. The tags are reported on
    ``containerspec.build.pushed``, ``containerspec.build.complete``,
    ``containerspec.build.failed``, and ``containerspec.build.cancelled``
    without ever needing a Docker client. A ``DockerTarget`` build also resolves
    its tag through ``resolve_tag()``; an
    explicit local tag bypasses the local target cache for the same reason,
    because a cached image under a mutable reference would not describe this
    build. A content-hashed ``DockerTarget`` stays cacheable, and its cache lookup
    fails closed when the cached image's ``SPEC_LABEL`` does not match the
    target's ``attach_spec_label`` policy. A ``DockerTarget`` with effective
    ``extra_tags`` applies them to the image a cache hit returns, on a worker
    thread leasing the client, before the hit is reported; a tagging failure is a
    build failure. ``containerspec.build.cache_hit``,
    ``containerspec.build.complete``, ``containerspec.build.failed``, and
    ``containerspec.build.cancelled`` carry the extra aliases through output
    redaction only when the target declares effective ones.

    Blocking Docker client, digest lookup, cache check, and build-context
    staging operations are offloaded to leased worker threads so concurrent
    builds do not block the event loop, and a worker that fails after the
    caller stopped waiting still logs its failure instead of dropping it.
    Cancelling mid-build still removes a staged context: whichever of the caller
    and the staging worker finishes second owns that removal.

    Backend auto-detection and the detected backend's compatibility preflights
    run before any internal Docker client is opened, so a backend rejected at
    that point fails without touching the daemon. The built-in ``DockerTarget``
    with ``BuildKitBackend`` then defers client acquisition to the first daemon
    operation the build really needs: resolving tag-only registry references, a
    local cache lookup, or applying ``extra_tags``. A build with no digest
    resolution to perform (all references pinned or supplied, or
    ``pin_digest=False``), a bypassed local cache (an explicit tag, ``no_cache``,
    or ``no_cache_filter``), and no effective ``extra_tags`` never imports
    ``docker`` and reports ``BuiltImage(tag=..., digest=None)``.
    Custom targets and backends, and subclasses of either built-in type, keep
    the conservative ``needs_client`` contract instead.

    When no ``client`` is supplied, the client this function creates for a
    client-requiring target is closed on every exit path, after any in-flight
    Docker worker still leasing it has finished. A ``DockerBackend(client=...)``
    is reused instead of opening a second daemon connection, and a conflicting
    ``client`` plus ``DockerBackend(client=...)`` raises ``ValueError``.
    """
    resolved_target: BuildTarget = DockerTarget(name=target) if isinstance(target, str) else target
    # Resolve the selected stage first: it validates the full stage graph and
    # projects the reachable subgraph every later preflight reads.
    resolved_stage = _graph.resolve_target_stage(spec, target_stage)
    # The selected name is already validated and canonicalized. Re-supplying it
    # only asserts the projection contains the stage it stops at; the filter is
    # what gets validated against the reachable names.
    _, validated_no_cache, validated_no_cache_filter = validate_build_cache_controls(
        target_stage=resolved_stage.declared_name,
        no_cache=no_cache,
        no_cache_filter=no_cache_filter,
        available=_graph.reachable_stage_names(resolved_stage),
    )
    _reject_secret_mounts_in_build(resolved_stage.spec)
    copy_parents = _graph.has_copy_parents(_graph.collected_specs(resolved_stage.spec))
    validated_build_args, validated_platform, validated_syntax = validate_invocation_identity(
        build_args=build_args, platform=platform, syntax=syntax
    )
    validated_pull = validate_bool(pull, field="pull") if pull is not None else None
    cache_bypass_reasons: list[str] = []
    if validated_no_cache:
        cache_bypass_reasons.append("no_cache")
    elif validated_no_cache_filter:
        cache_bypass_reasons.append("no_cache_filter")
    if isinstance(resolved_target, DockerTarget) and resolved_target.tag is not None:
        # An explicit tag names a mutable reference the caller owns. Consulting the
        # local cache would return an image built for a different request, so every
        # explicit-tag build exports fresh.
        cache_bypass_reasons.append("explicit_tag")
    if backend is not None:
        # Fail before any Docker I/O when the caller named a backend that cannot
        # honour per-stage cache bypass, a registry push, or enabled attestations.
        ensure_no_cache_filter_supported(backend, validated_no_cache_filter)
        ensure_copy_parents_supported(backend, uses_copy_parents=copy_parents)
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
    if resolved_stage.declared_name is not None:
        invocation_options["target_stage"] = resolved_stage.declared_name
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
            resolved_stage.spec,
            build_args=validated_build_args,
            runtime_labels=runtime_labels,
            buildx_csv_values=buildx_csv_values,
        )
    ):
        client_owner: DockerClientOwner | None = None
        primary_failed = False

        async def _ensure_client() -> None:
            """Acquire the internal Docker client once, when a daemon operation needs it.

            A client the caller supplied is already present, and a
            ``DockerBackend``-held connection is reused instead of opening a second
            one. Any client opened here is owned and closed by the outer teardown.
            """
            nonlocal client, client_owner
            if client is not None:
                return
            if isinstance(backend, DockerBackend) and backend.client is not None:
                client = backend.client
            else:
                client = await open_docker_client()
                client_owner = DockerClientOwner(client)

        try:
            if backend is None:
                # Detection and its compatibility preflights are CLI-only for the
                # built-in backends, so they run before any client is opened and a
                # rejected backend fails without ever touching the daemon.
                backend = await run_with_lease(
                    None,
                    functools.partial(auto_detect_backend, target=resolved_target, client=client),
                    abandoned_extra={"operation": "detect_backend"},
                )
            if isinstance(backend, DockerBackend):
                ensure_compatible_docker_clients(backend.client, client)
            # Auto-detection may have selected a backend without per-stage cache
            # support, registry push support, or attestation support for this target;
            # reject before digest resolution or staging.
            ensure_no_cache_filter_supported(backend, validated_no_cache_filter)
            ensure_copy_parents_supported(backend, uses_copy_parents=copy_parents)
            _ensure_registry_push_supported(resolved_target, backend)
            _ensure_attestations_supported(resolved_target, backend)

            if isinstance(backend, BuildKitBackend) and enabled_attestation_options(backend):
                # Enabled attestations change the exported artifact, so a local artifact
                # cached under this content hash must not be returned for this build.
                cache_bypass_reasons.append("attestations")
            cache_bypass_reason = "+".join(cache_bypass_reasons) or None

            # The exact built-in pair opens a daemon connection only for a daemon
            # operation this build actually runs, so a Buildx export that resolves
            # nothing and has no aliases or cache to consult needs no ``docker``
            # package at all. Subclasses and custom backends keep the conservative
            # ``needs_client`` contract.
            defer_docker_client = (
                type(resolved_target) is DockerTarget and type(backend) is BuildKitBackend
            )
            use_buildkit = bool(getattr(backend, "supports_buildkit", True))
            if prevalidated_digests is not None:
                _digests.require_complete_resolved_digests(
                    resolved_stage, prevalidated_digests, buildkit=use_buildkit
                )
            if defer_docker_client:
                if (
                    client is None
                    and prevalidated_digests is None
                    and _digests.collect_unpinned_refs(
                        _graph.collected_specs(resolved_stage.spec), buildkit=use_buildkit
                    )
                ):
                    # Only a tag-only registry reference the caller did not pin
                    # itself needs a daemon lookup here.
                    await _ensure_client()
            elif resolved_target.needs_client:
                await _ensure_client()

            if prevalidated_digests is not None:
                effective_digests: dict[str, str] | None = prevalidated_digests
            else:
                effective_digests = (
                    await run_with_lease(
                        client_owner,
                        functools.partial(
                            _digests.resolve_all_digests,
                            resolved_stage,
                            client=client,
                            buildkit=use_buildkit,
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
                target_stage=resolved_stage.declared_name,
            )
            hash_str = _graph.hash_canonical_json(canonical)
            hash_16 = hash_str[:16]
            tag = (
                resolved_target.resolve_tag(hash_16)
                if isinstance(resolved_target, DockerTarget | RegistryTarget)
                else f"{resolved_target.name}:sha-{hash_16}"
            )
            docker_extra_tags: tuple[str, ...] = (
                # The target owns the one definition of primary-tag overlap; the
                # build reads it to decide whether a hit needs aliasing and what to
                # log, and to gate the daemon operations that aliasing needs.
                resolved_target._effective_extra_tags(tag)  # pyright: ignore[reportPrivateUsage]
                if isinstance(resolved_target, DockerTarget)
                else ()
            )
            effective_extra_tags: tuple[str, ...] = docker_extra_tags
            if isinstance(resolved_target, RegistryTarget):
                # A registry push publishes its extra tags through the backend
                # export rather than a daemon operation, so they never take part
                # in the client-acquisition decisions below.
                effective_extra_tags = resolved_target._effective_extra_tags(  # pyright: ignore[reportPrivateUsage]
                    tag
                )
            if (
                defer_docker_client
                and client is None
                and (cache_bypass_reason is None or bool(docker_extra_tags))
            ):
                # A local cache lookup and an extra-alias tag are the remaining
                # daemon operations; an advisory digest lookup alone never opens a
                # client, so a fresh export without aliases reports ``digest=None``.
                await _ensure_client()
            target_name = type(resolved_target).__name__

            logger.info(
                "containerspec.build.start",
                extra={
                    "target": target_name,
                    "hash": hash_16,
                    "base": resolved_stage.spec.base,
                    "backend": type(backend).__name__,
                    "buildkit": use_buildkit,
                    **({"platform": validated_platform} if validated_platform else {}),
                    **(
                        {"target_stage": resolved_stage.declared_name}
                        if resolved_stage.declared_name is not None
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
                    **extra_tag_log_fields(effective_extra_tags, repository=resolved_target.name),
                }
                if resolved_stage.declared_name is not None:
                    error_extra["target_stage"] = resolved_stage.declared_name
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
                    cached_docker_image: Any = None
                    if (
                        isinstance(resolved_target, DockerTarget)
                        and docker_extra_tags
                        and type(resolved_target).lookup_cache is _DEFAULT_DOCKER_LOOKUP_CACHE
                    ):
                        cache_hit = await run_with_lease(
                            client_owner,
                            functools.partial(
                                lookup_docker_cache_image,
                                resolved_target,
                                hash=hash_16,
                                client=client,
                            ),
                            abandoned_extra={"operation": "lookup_cache"},
                        )
                        if cache_hit is not None:
                            cached, cached_docker_image = cache_hit
                        else:
                            cached = None
                    else:
                        cached = await run_with_lease(
                            client_owner,
                            functools.partial(
                                resolved_target.lookup_cache, hash=hash_16, client=client
                            ),
                            abandoned_extra={"operation": "lookup_cache"},
                        )
                    if cached is not None:
                        if isinstance(resolved_target, DockerTarget) and docker_extra_tags:
                            if cached_docker_image is not None:
                                await run_with_lease(
                                    client_owner,
                                    functools.partial(
                                        apply_docker_extra_tags,
                                        resolved_target,
                                        image=cached_docker_image,
                                        primary_tag=tag,
                                    ),
                                    abandoned_extra={"operation": "apply_extra_tags"},
                                )
                            else:
                                expected_digest = (
                                    cached.digest if isinstance(cached, BuiltImage) else None
                                )
                                await run_with_lease(
                                    client_owner,
                                    functools.partial(
                                        ensure_docker_extra_tags,
                                        resolved_target,
                                        primary_tag=tag,
                                        client=client,
                                        expected_digest=expected_digest,
                                    ),
                                    abandoned_extra={"operation": "apply_extra_tags"},
                                )
                        logger.info(
                            "containerspec.build.cache_hit",
                            extra={
                                "hash": hash_16,
                                **extra_tag_log_fields(
                                    docker_extra_tags, repository=resolved_target.name
                                ),
                            },
                        )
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
                        resolved_stage, resolved_digests=effective_digests, buildkit=use_buildkit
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
                                # Only the classic builder reads the Dockerfile out of
                                # the context; BuildKit and Buildah receive it as their
                                # own temporary file, so reserving the root Dockerfile
                                # path would needlessly cost a context-root ``COPY .``.
                                embed_dockerfile=not isinstance(
                                    backend, BuildKitBackend | BuildahBackend
                                ),
                                # A targeted build stages and renders only the reachable
                                # subgraph. An untargeted build omits the option so a
                                # staged hook that predates stage targeting keeps its
                                # signature.
                                **(
                                    {"target_stage": resolved_stage.declared_name}
                                    if resolved_stage.declared_name is not None
                                    else {}
                                ),
                            ),
                        ),
                        abandoned_extra={"operation": "stage_build_context"},
                    )
                    try:
                        with (
                            bind_staging_handoff(staging),
                            bind_docker_client_owner(client_owner),
                            bind_staged_context_ignorefile_neutralization(),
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
                    except DockerAliasError as e:
                        raise _build_error(e) from e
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
                            **extra_tag_log_fields(
                                effective_extra_tags, repository=resolved_target.name
                            ),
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

        complete_extra: dict[str, Any] = {
            "hash": hash_16,
            "tag": redact_text(tag),
            **extra_tag_log_fields(effective_extra_tags, repository=resolved_target.name),
        }
        if isinstance(result, PushedImage):
            complete_extra["digest_ref"] = redact_text(result.digest_ref)
            if result.media_type is not None:
                complete_extra["media_type"] = redact_text(result.media_type)
        logger.info("containerspec.build.complete", extra=complete_extra)
        return result
