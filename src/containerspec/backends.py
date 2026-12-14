"""Build backends — BuildKitBackend (docker buildx), BuildahBackend (daemonless), DockerBackend (docker-py)."""

from __future__ import annotations

import asyncio
import contextlib
import csv
import io
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, cast, runtime_checkable

from containerspec._process import (
    MAX_CAPTURED_OUTPUT_BYTES,
    BoundedRedactingTail,
    RedactedText,
    observe_abandoned_task,
    redact_text,
    run_bounded_cleanup,
    run_cleanup_command,
    run_command,
)
from containerspec._process import BuildError as BuildError
from containerspec._staging import run_with_context_lease
from containerspec.validation import (
    SpecValidationError,
    require_single_manifest_attestations,
    validate_artifact_path,
    validate_bool,
    validate_build_args,
    validate_build_cache_controls,
    validate_buildx_attestation,
    validate_buildx_cache_spec,
    validate_platform,
    validate_tagged_image_ref,
    validate_tagged_image_refs,
    validate_tuple,
)

if TYPE_CHECKING:
    # Annotation-only: targets.py imports backends.py at module load, so
    # backends.py keeps this TYPE_CHECKING / Any stand-in to keep the import
    # graph acyclic.
    from containerspec.targets import BuildTarget
else:
    # Keep auto_detect_backend()'s annotation resolvable at runtime without a cycle.
    BuildTarget = Any

logger = logging.getLogger("containerspec")

_BUILDAH_CLEANUP_TIMEOUT_SECONDS: float = 30.0
_DOCKER_CLIENT_CLOSE_TIMEOUT_SECONDS: float = 30.0
# Go CLI cold start plus docker-buildx plugin discovery can exceed 5s on cold
# CI runners; match the module's other operational bounds.
_DOCKER_BUILDX_PROBE_TIMEOUT_SECONDS: Final[float] = 30.0
_BUILDAH_MISSING_CONTAINER_MARKERS = (
    "container not known",
    "no such container",
    "no container with",
)
_BUILDAH_MISSING_IMAGE_MARKERS = (
    "image not known",
    "image is not known",
    "no such image",
)
_BUILDAH_NOT_MOUNTED_MARKERS = ("not mounted",)
_DOCKER_BUILD_LOG_TRUNCATED_PREFIX = "... (build log truncated)\n"


def _format_docker_build_log(
    build_log: object,
    *,
    max_chars: int = MAX_CAPTURED_OUTPUT_BYTES,
) -> tuple[str | None, int | None]:
    """Consume a docker-py ``build_log`` iterable once into ``(log_text, returncode)``.

    Extracts ``stream``, ``error``, and ``errorDetail.message`` entries
    (suppressing only per-entry duplication when ``errorDetail.message == error``),
    captures an exact-``int`` ``errorDetail.code`` as ``returncode``, applies
    active output redaction before retaining the trailing ``max_chars``
    characters (so terminal failure diagnostics survive without leaking secret
    suffixes across truncation cuts), and tolerates broken iterators without
    masking the build error.
    """
    if (
        build_log is None
        or isinstance(build_log, str | bytes | bytearray)
        or not isinstance(build_log, Iterable)
    ):
        return None, None

    limit = max(0, max_chars)
    tail = BoundedRedactingTail(
        max_size=limit,
        truncated_prefix=_DOCKER_BUILD_LOG_TRUNCATED_PREFIX,
    )
    returncode: int | None = None

    try:
        for entry in cast(Iterable[object], build_log):
            if isinstance(entry, Mapping):
                entry_map = cast(Mapping[object, object], entry)
                stream = entry_map.get("stream")
                if isinstance(stream, str) and stream:
                    tail.feed(stream)

                raw_error = entry_map.get("error")
                error_str = raw_error if isinstance(raw_error, str) and raw_error else None

                detail_msg: str | None = None
                raw_detail = entry_map.get("errorDetail")
                if isinstance(raw_detail, Mapping):
                    detail_map = cast(Mapping[object, object], raw_detail)
                    raw_code = detail_map.get("code")
                    if type(raw_code) is int:
                        returncode = raw_code
                    raw_msg = detail_map.get("message")
                    if isinstance(raw_msg, str) and raw_msg:
                        detail_msg = raw_msg

                if error_str is not None:
                    tail.feed(error_str, ensure_newline=True)
                if detail_msg is not None and detail_msg != error_str:
                    tail.feed(detail_msg, ensure_newline=True)
            elif isinstance(entry, str) and entry:
                tail.feed(entry)
            elif isinstance(entry, bytes | bytearray) and entry:
                tail.feed(bytes(entry).decode(errors="replace"))
    except Exception as iter_err:
        raw_err = str(iter_err)
        safe_err = redact_text(raw_err)
        logger.debug(
            "containerspec.docker.build_log_error",
            extra={"error": safe_err},
        )
        if tail.has_input:
            # The tail owns redaction for its input; feeding the marked log value
            # through an f-string would drop that marker and transform it twice.
            tail.feed(f"(build log interrupted: {raw_err})", ensure_newline=True)

    if limit == 0 or not tail.has_input:
        return None, returncode

    finished = tail.finish()
    stripped = finished.rstrip("\n")
    if not stripped:
        return None, returncode
    text = RedactedText(stripped) if isinstance(finished, RedactedText) else stripped
    return text, returncode


@runtime_checkable
class BuildBackend(Protocol):
    """A build execution backend."""

    @property
    def supports_buildkit(self) -> bool: ...

    async def solve_and_export(
        self,
        *,
        dockerfile: str,
        tag: str,
        output_type: str,
        output_path: str | None,
        labels: dict[str, str],
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
        push: bool = False,
        oci_mediatypes: bool | None = None,
        metadata_file: str | None = None,
        extra_tags: Sequence[str] = (),
    ) -> None:
        """Build ``dockerfile`` and export the requested output.

        ``build_args``, ``platform``, ``target_stage``, ``no_cache``, and
        ``no_cache_filter`` are optional keyword-only invocation inputs. For
        runtime compatibility, built-in callers omit every one of them at its
        default (``None``, ``False``, or empty), so custom backends that predate
        them keep working at runtime; custom implementers using strict static
        type checking should add them to match the protocol.

        ``push``, ``oci_mediatypes``, and ``metadata_file`` are image-export
        options: only a BuildKit backend can push a tagged image with explicit
        media types or write Buildx's ``--metadata-file`` record. A backend that
        cannot honour a non-default value must reject it rather than silently
        dropping it.

        ``extra_tags`` holds further ``<repository>:<tag>`` references to publish
        alongside ``tag``, so a multi-tag push reaches every alias through one
        export. It is a full reference rather than a bare tag suffix because the
        builder receives references, not names. Built-in backends other than
        :class:`BuildKitBackend` cannot publish several references from one build
        and reject a non-empty value before touching the host.

        Implementations own the validation of their own capabilities: a backend
        that cannot honour ``no_cache_filter`` must reject a non-empty value
        rather than silently rebuilding more than the caller asked for.
        """
        ...


@dataclass(frozen=True)
class _SolveOptions:
    """The validated invocation inputs a backend turns into builder flags."""

    build_args: dict[str, str]
    platform: str | None
    target_stage: str | None
    no_cache: bool
    no_cache_filter: tuple[str, ...]


def _validated_solve_options(
    *,
    build_args: Mapping[str, str] | None,
    platform: str | None,
    target_stage: str | None,
    no_cache: bool,
    no_cache_filter: Sequence[str],
) -> _SolveOptions:
    """Revalidate caller build options at the backend's direct-call boundary.

    Stage names are checked for syntax only: a backend holds no ``ImageSpec``, so
    the target and ``build()`` boundaries own stage-existence checks and
    canonicalization.
    """
    validated_target, validated_no_cache, validated_filter = validate_build_cache_controls(
        target_stage=target_stage,
        no_cache=no_cache,
        no_cache_filter=no_cache_filter,
        available=None,
    )
    return _SolveOptions(
        build_args=validate_build_args(build_args) or {},
        platform=validate_platform(platform) if platform is not None else None,
        target_stage=validated_target,
        no_cache=validated_no_cache,
        no_cache_filter=validated_filter,
    )


def ensure_no_cache_filter_supported(backend: BuildBackend, no_cache_filter: Sequence[str]) -> None:
    """Fail closed when ``backend`` cannot honour a per-stage cache filter.

    Buildah needs ``--layers`` enabled for ``--no-cache-filter`` and docker-py's
    classic builder has no per-stage equivalent, so those built-ins reject the
    option instead of silently rebuilding more than the caller asked for. Custom
    backends validate their own capabilities when they implement the protocol.
    """
    if not no_cache_filter:
        return
    if isinstance(backend, BuildahBackend | DockerBackend):
        raise SpecValidationError(
            f"{type(backend).__name__} does not support no_cache_filter; per-stage cache "
            "bypass requires a layered builder such as BuildKitBackend. "
            "Use no_cache=True for a whole-build rebuild."
        )


def ensure_copy_parents_supported(backend: BuildBackend, *, uses_copy_parents: bool) -> None:
    """Fail closed when ``backend`` does not enable ``Copy(parents=True)``.

    ``Copy(parents=True)`` is not enabled on ``BuildahBackend`` because
    ContainerSpec does not probe Buildah CLI versions to gate ``COPY --parents``
    and ``/./`` pivot support. Custom backends validate their own capabilities;
    only the built-in Buildah backend is rejected here.
    """
    if not uses_copy_parents:
        return
    if isinstance(backend, BuildahBackend):
        raise SpecValidationError(
            "Copy(parents=True) is not enabled on BuildahBackend because ContainerSpec "
            "does not probe Buildah CLI versions; use BuildKitBackend or parents=False"
        )


def _validated_export_controls(*, push: object, oci_mediatypes: object) -> tuple[bool, bool | None]:
    """Require actual ``bool`` values for the image-export toggles.

    These select between a local export and a registry push, so a truthy string
    or int smuggled in by an unchecked caller must fail closed instead of being
    read as a preference the caller never expressed.
    """
    validated_push = validate_bool(push, field="push")
    validated_mediatypes = (
        None if oci_mediatypes is None else validate_bool(oci_mediatypes, field="oci_mediatypes")
    )
    return validated_push, validated_mediatypes


def _validated_metadata_file(value: object) -> str | None:
    """Validate a ``--metadata-file`` path and reject a flag-shaped value."""
    if value is None:
        return None
    path = validate_artifact_path(value, field="metadata_file")
    if path.startswith("-"):
        raise SpecValidationError(
            "Invalid metadata_file: a path cannot start with '-' because the builder "
            "would read it as a flag"
        )
    return path


def ensure_export_options_supported(
    backend: BuildBackend,
    *,
    push: bool,
    oci_mediatypes: bool | None,
    metadata_file: str | None,
    extra_tags: Sequence[str],
) -> None:
    """Fail closed when ``backend`` cannot honour image-export options.

    Only a BuildKit backend can push a tagged image with explicit media types,
    write Buildx's metadata record, or publish several references from one
    build. Buildah and the classic Docker builder have no equivalent, so they
    reject the options before any preflight, client, or subprocess work rather
    than silently ignoring them.
    """
    requested = [
        option
        for option, enabled in (
            ("push", push),
            ("oci_mediatypes", oci_mediatypes is not None),
            ("metadata_file", metadata_file is not None),
            ("extra_tags", bool(extra_tags)),
        )
        if enabled
    ]
    if not requested:
        return
    raise SpecValidationError(
        f"{type(backend).__name__} does not support {', '.join(requested)}; "
        "image export options require BuildKitBackend"
    )


def ensure_registry_push_backend(backend: BuildBackend) -> None:
    """Reject a built-in backend that cannot push an image reference to a registry.

    Custom backends validate their own capabilities; only the built-ins are
    rejected here, by type rather than through ``supports_buildkit``, so a
    third-party BuildKit backend keeps working.
    """
    if isinstance(backend, BuildahBackend | DockerBackend):
        raise SpecValidationError(
            f"{type(backend).__name__} cannot push a RegistryTarget; a registry push "
            "requires BuildKitBackend (docker buildx). Pass backend=BuildKitBackend() "
            "or omit backend to auto-detect one."
        )


_ATTESTATION_SUPPORTED_OUTPUT_TYPES: Final[frozenset[str]] = frozenset({"image", "oci"})


def enabled_attestation_options(backend: BuildKitBackend) -> tuple[str, ...]:
    """Return the attestation option names that ``backend`` explicitly enables.

    ``True`` and attribute strings enable an attestation. ``False`` disables
    Buildx's default and ``None`` omits the flag, so neither is treated as
    enabling an attestation.
    """
    return tuple(
        option
        for option, value in (("provenance", backend.provenance), ("sbom", backend.sbom))
        if value is True or isinstance(value, str)
    )


def ensure_attestations_supported_for_output(backend: BuildKitBackend, *, output_type: str) -> None:
    """Fail closed when ``backend`` enables attestations on an unsupported exporter.

    Only ``image`` and ``oci`` exporters can attach provenance and SBOM
    attestations. Other exporters such as ``docker``, ``local``, and ``tar``
    cannot carry attestations, so enabling them fails before writing temporary
    files or spawning Buildx.
    """
    enabled = enabled_attestation_options(backend)
    if not enabled or output_type in _ATTESTATION_SUPPORTED_OUTPUT_TYPES:
        return
    options_text = ", ".join(enabled)
    raise SpecValidationError(
        f"BuildKitBackend attestation option(s) ({options_text}) are not supported for "
        f"output_type={output_type!r}. Attestations require output_type='image' or "
        "output_type='oci'; pass provenance=False / sbom=False to disable BuildKit defaults."
    )


def ensure_single_manifest_compatibility(
    backend: BuildBackend, *, oci_mediatypes: bool | None
) -> None:
    """Enforce the single-manifest attestation rule for the backend's own policy.

    Only ``BuildKitBackend`` declares an attestation policy. A custom backend
    that pushes through its own machinery owns that policy, so the target cannot
    judge a combination it cannot observe.
    """
    if oci_mediatypes is not False:
        return
    if isinstance(backend, BuildKitBackend):
        require_single_manifest_attestations(
            oci_mediatypes=oci_mediatypes,
            provenance=backend.provenance,
            sbom=backend.sbom,
        )


_DOCKERFILE_TEMP_DIR_PREFIX: Final[str] = "containerspec-dockerfile-"
# Non-empty comment-only ignorefile: parsed as zero exclusions by BuildKit and
# Buildah across versions, including BuildKit versions that skip empty sidecars.
_NEUTRAL_IGNOREFILE_CONTENT: Final[str] = (
    "# containerspec: build context selection is applied during staging\n"
)

_neutralize_context_ignorefile: ContextVar[bool] = ContextVar(
    "containerspec_neutralize_context_ignorefile", default=False
)


@contextlib.contextmanager
def bind_staged_context_ignorefile_neutralization() -> Generator[None]:
    """Scope neutral ignorefile generation to staged ``ImageSpec.build()`` exports.

    Staging has already applied each layer's ``ignore=`` selection to the build
    context, so BuildKit and Buildah must not re-filter the staged tree through
    a ``.dockerignore`` file staged alongside a root ``COPY .``. Direct calls to
    ``BuildKitBackend.solve_and_export()`` and ``BuildahBackend.solve_and_export()``
    leave this unset and preserve normal builder ``.dockerignore`` /
    ``.containerignore`` handling.
    """
    token = _neutralize_context_ignorefile.set(True)
    try:
        yield
    finally:
        _neutralize_context_ignorefile.reset(token)


@contextlib.contextmanager
def _temp_dockerfile(
    dockerfile: str, *, neutralize_ignorefile: bool = False
) -> Generator[tuple[str, str | None]]:
    """Write ``dockerfile`` in a private temp directory, optionally with a neutral ignorefile.

    Yields ``(dockerfile_path, ignorefile_path)``. ``ignorefile_path`` is written
    and returned only when ``neutralize_ignorefile`` is true. The private
    directory and its contents are removed on every exit path.
    """
    with tempfile.TemporaryDirectory(
        prefix=_DOCKERFILE_TEMP_DIR_PREFIX, ignore_cleanup_errors=True
    ) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        dockerfile_path = temp_dir / "Dockerfile"
        dockerfile_path.write_text(dockerfile, encoding="utf-8")
        ignorefile_path: str | None = None
        if neutralize_ignorefile:
            sidecar_path = temp_dir / "Dockerfile.dockerignore"
            sidecar_path.write_text(_NEUTRAL_IGNOREFILE_CONTENT, encoding="utf-8")
            ignorefile_path = str(sidecar_path)
        path = str(dockerfile_path)
        logger.debug("containerspec.dockerfile.temp", extra={"path": path})
        yield path, ignorefile_path


def _parse_single_line_output(stdout: bytes, *, label: str) -> str:
    """Decode subprocess stdout expected to contain exactly one non-empty line."""
    text = stdout.decode(errors="replace").strip()
    lines = text.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise BuildError(f"{label} returned unexpected output: {text!r}")
    return lines[0].strip()


def _format_buildx_output(output_type: str, output_path: str | None) -> str:
    """Format a ``docker buildx build --output`` value as a CSV record.

    BuildKit parses the flag as CSV, so an unescaped comma in either field splits
    the record and an embedded quote truncates it. ``csv.writer`` produces the
    same quoting as BuildKit's ``go-csvvalue`` for these fields, and
    ``lineterminator=""`` leaves simple paths byte-identical.
    """
    if not output_type or any(character in output_type for character in ',"=\r\n\x00'):
        raise BuildError(
            f"Invalid buildx output_type: {output_type!r}. Must be non-empty and free of "
            "commas, quotes, equals signs, NUL, CR, and LF"
        )
    if not output_path:
        return f"type={output_type}"
    if any(character in output_path for character in "\x00\r\n"):
        raise BuildError(
            f"Invalid buildx output_path: {output_path!r}. NUL, CR, and LF are not allowed"
        )
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="").writerow([f"type={output_type}", f"dest={output_path}"])
    return buffer.getvalue()


def _format_buildx_image_output(
    *, tag: str, extra_tags: Sequence[str], push: bool, oci_mediatypes: bool | None
) -> str:
    """Format a ``type=image`` Buildx ``--output`` record for tagged references.

    The image references travel together in the ``name=`` attribute, so the
    caller must not also pass ``--tag``: Buildx merges that flag into the same
    attribute and would overwrite the validated references. ``tag`` comes first
    and ``extra_tags`` follow in first-seen order, so the record stays
    deterministic and a single reference emits the same bytes as before.

    Buildx parses the record as CSV, so several references share the attribute as
    a comma-separated list that ``csv.writer`` quotes as one field. That produces
    ``type=image,"name=<ref1>,<ref2>",push=true`` rather than an unquoted field
    Buildx would split into separate ones. ``push=true`` and ``oci-mediatypes``
    are emitted only when requested, leaving Buildx's defaults (push off, its
    native media types) intact.
    """
    names = tuple(dict.fromkeys((tag, *extra_tags)))
    attributes = ["type=image", f"name={','.join(names)}"]
    if push:
        attributes.append("push=true")
    if oci_mediatypes is not None:
        attributes.append(f"oci-mediatypes={'true' if oci_mediatypes else 'false'}")
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="").writerow(attributes)
    return buffer.getvalue()


def _format_buildx_attestation(value: bool | str) -> str:
    """Render an attestation toggle as the single-token value Buildx expects."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _close_client_in_worker(client: Any) -> None:
    """Best-effort close for a client whose caller already gave up waiting."""
    try:
        client.close()
    except Exception as close_err:
        logger.warning(
            "containerspec.docker.client_close_failed",
            extra={"error": redact_text(str(close_err))},
        )


class _DockerClientHandoff:
    """Single-owner handoff for a Docker client created on an uninterruptible worker thread.

    ``docker.from_env()`` cannot be interrupted, so a cancelled caller may give up
    while the worker is still creating the client. Whichever side arrives second
    closes it, so a late-returning client is never leaked.
    """

    def __init__(self, factory: Callable[[], Any]) -> None:
        self._factory = factory
        self._lock = threading.Lock()
        self._client: Any = None
        self._abandoned = False

    def acquire(self) -> Any:
        """Run on the worker thread: return the client, or close it if the caller gave up."""
        client = self._factory()
        with self._lock:
            if not self._abandoned:
                self._client = client
                return client
        # The caller already returned; this worker owns cleanup now.
        _close_client_in_worker(client)
        return None

    def abandon(self) -> Any:
        """Give up waiting: return an already-created client, or hand cleanup to the worker."""
        with self._lock:
            client, self._client = self._client, None
            if client is None:
                self._abandoned = True
            return client


async def open_docker_client() -> Any:
    """Create a Docker client on a worker thread, closing a late client if cancelled.

    Cancellation must not leak the client that ``docker.from_env()`` finishes
    creating after the caller stopped waiting, so ownership is handed over rather
    than dropped: the caller closes an already-created client and the worker
    closes one that arrives afterwards.
    """
    import docker

    handoff = _DockerClientHandoff(docker.from_env)
    worker = asyncio.create_task(asyncio.to_thread(handoff.acquire))
    try:
        return await asyncio.shield(worker)
    except BaseException as exc:
        # Observe acquisition failures whether the worker is still running or
        # finished in the same turn in which cancellation won delivery.
        observe_abandoned_task(
            worker,
            exc,
            event="containerspec.build.abandoned_worker_failed",
            extra={"operation": "docker.from_env"},
        )
        late_client = handoff.abandon()
        if late_client is not None:
            await close_docker_client(late_client, primary_failed=True)
        raise


async def close_docker_client(client: Any, *, primary_failed: bool) -> None:
    """Close a self-created Docker client under bounded, redacted teardown.

    Caller-supplied clients are never passed here. When ``primary_failed`` is true
    the build's own exception is already propagating, so a close failure is logged
    and suppressed instead of replacing it; otherwise the failure is raised so a
    leaked daemon connection cannot masquerade as a successful build.
    """
    timed_out, was_cancelled, close_err = await run_bounded_cleanup(
        asyncio.to_thread(client.close),
        timeout=_DOCKER_CLIENT_CLOSE_TIMEOUT_SECONDS,
        label="docker.client.close",
    )
    failure: Exception | None = close_err
    if timed_out and failure is None:
        failure = TimeoutError(
            f"docker client close timed out after {_DOCKER_CLIENT_CLOSE_TIMEOUT_SECONDS:g}s"
        )
    if failure is not None:
        logger.warning(
            "containerspec.docker.client_close_failed",
            extra={"error": redact_text(str(failure))},
        )
    if primary_failed:
        return
    if was_cancelled:
        raise asyncio.CancelledError
    if failure is not None:
        raise failure


class DockerClientOwner:
    """Deferred ownership of a self-created Docker client.

    Docker SDK calls are blocking and run on worker threads, so a cancelled caller
    can return while a worker is still using the client. Closing the client in the
    caller's teardown would then pull the connection out from under that worker;
    instead the caller relinquishes ownership and whichever of the caller and the
    in-flight workers finishes last closes it. Caller-supplied clients are never
    owned here and are never closed by this module.
    """

    def __init__(self, client: Any) -> None:
        self._client: Any = client
        self._lock = threading.Lock()
        self._workers = 0
        self._released = False

    def owns(self, client: Any) -> bool:
        """Whether ``client`` is the client this owner is responsible for."""
        return client is not None and self._client is client

    def acquire(self) -> bool:
        """Lease the client to a worker about to start.

        The owning build stops issuing client work before releasing, so acquiring
        afterwards is a programming error rather than a usable state.
        """
        with self._lock:
            if self._released:
                raise RuntimeError("Docker client lease acquired after release")
            self._workers += 1
            return True

    def release(self) -> None:
        """Release a worker lease, closing the client after the caller released it."""
        to_close: Any = None
        with self._lock:
            self._workers -= 1
            if self._workers == 0 and self._released:
                to_close, self._client = self._client, None
        if to_close is not None:
            _close_client_in_worker(to_close)

    def release_owner(self) -> Any | None:
        """Relinquish caller ownership, returning the client if no worker still uses it."""
        with self._lock:
            self._released = True
            if self._workers == 0:
                client, self._client = self._client, None
                return client
            return None


_current_client_owner: ContextVar[DockerClientOwner | None] = ContextVar(
    "containerspec_docker_client_owner", default=None
)


@contextlib.contextmanager
def bind_docker_client_owner(owner: DockerClientOwner | None) -> Generator[None]:
    """Bind the self-created client owner so nested backends and targets can lease it."""
    token = _current_client_owner.set(owner)
    try:
        yield
    finally:
        _current_client_owner.reset(token)


def docker_client_lease(client: Any) -> DockerClientOwner | None:
    """Return the bound lease for ``client`` when this build created it."""
    owner = _current_client_owner.get()
    return owner if owner is not None and owner.owns(client) else None


def _context_is_empty(context_path: str) -> bool:
    """Whether ``context_path`` is an existing directory with no entries."""
    with os.scandir(context_path) as entries:
        return next(entries, None) is None


def ensure_compatible_docker_clients(held_client: Any, forwarded_client: Any) -> None:
    """Reject two different caller-supplied Docker clients for one build.

    ``build()`` also calls this before staging so the conflict fails as the
    ``ValueError`` it is, rather than wrapped in a build failure with a saved
    Dockerfile.
    """
    if (
        held_client is not None
        and forwarded_client is not None
        and held_client is not forwarded_client
    ):
        raise SpecValidationError("Conflicting Docker clients passed to DockerBackend and build()")


@dataclass(frozen=True)
class BuildKitBackend:
    """Build via ``docker buildx build`` CLI. Supports all output types.

    Dockerfile is written to a temp file and passed via ``-f`` — more robust
    than stdin piping. The temp file is removed after the build.

    To target a remote BuildKit daemon, configure a named ``docker buildx``
    builder and pass ``builder="<name>"``; ``url`` is not implemented and
    raises ``NotImplementedError`` on construction.

    ``cache_from`` and ``cache_to`` accept Buildx cache specifications (a
    shorthand registry reference or a ``type=...`` CSV record) and are emitted as
    repeated ``--cache-from`` / ``--cache-to`` flags. They are build transport,
    not image content, so they never affect the content hash. Exporting caches
    with ``cache_to`` requires a ``docker-container`` or ``remote`` buildx
    driver rather than the stock ``docker`` driver.

    ``provenance`` and ``sbom`` are Buildx attestation policies. ``None`` omits
    the flag and keeps Buildx's default, ``False`` emits
    ``--provenance=false`` / ``--sbom=false`` to disable Buildx's default
    without bypassing local target caching, and ``True`` or a CSV attribute
    string enables attestations. Enabling attestations is supported only for
    ``RegistryTarget`` (``output_type="image"``) and ``OciTarget``
    (``output_type="oci"``) and bypasses ContainerSpec's local target cache
    without changing ``content_hash()`` or ``tag()``.
    """

    url: str | None = None
    builder: str | None = None
    cache_from: tuple[str, ...] = ()
    cache_to: tuple[str, ...] = ()
    provenance: bool | str | None = None
    sbom: bool | str | None = None

    def __post_init__(self) -> None:
        if self.url is not None:
            raise NotImplementedError(
                "BuildKitBackend(url=...) is not implemented; "
                "configure a remote docker buildx builder and pass builder=<name> instead."
            )
        validate_tuple(self.cache_from, field="BuildKitBackend cache_from")
        validate_tuple(self.cache_to, field="BuildKitBackend cache_to")
        validate_buildx_attestation(self.provenance, field="provenance")
        validate_buildx_attestation(self.sbom, field="sbom")
        for entry in self.cache_from:
            validate_buildx_cache_spec(entry, field="cache_from entry")
        for entry in self.cache_to:
            validate_buildx_cache_spec(entry, field="cache_to entry")

    @property
    def supports_buildkit(self) -> bool:
        return True

    async def solve_and_export(
        self,
        *,
        dockerfile: str,
        tag: str,
        output_type: str,
        output_path: str | None,
        labels: dict[str, str],
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
        push: bool = False,
        oci_mediatypes: bool | None = None,
        metadata_file: str | None = None,
        extra_tags: Sequence[str] = (),
    ) -> None:
        """Build ``dockerfile`` with ``docker buildx build``.

        ``output_type="image"`` places the references named by ``tag`` and
        ``extra_tags`` in the output record, honouring ``push`` and
        ``oci_mediatypes``, and therefore omits ``--tag``; every other output type
        keeps the local export form. ``extra_tags`` holds further
        ``<repository>:<tag>`` references to publish from the same build, so all
        of them resolve to the same image manifest or image index. Buildx exports
        a multi-tag record at finalize time and publishes the references one after
        another, so a failed or cancelled push can leave a subset of the tags updated;
        this backend performs no rollback. Nothing else can consume a second
        reference, so a non-empty value is rejected for any other output type
        before a temporary Dockerfile is written or Buildx runs.

        A ``metadata_file`` writes Buildx's JSON build record to a caller-owned
        path. ``extra_tags`` entries are validated up front alongside every other
        invocation input, so a malformed reference fails before any host work.
        """
        options = _validated_solve_options(
            build_args=build_args,
            platform=platform,
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
        )
        validated_push, validated_oci_mediatypes = _validated_export_controls(
            push=push, oci_mediatypes=oci_mediatypes
        )
        validated_metadata_file = _validated_metadata_file(metadata_file)
        validated_extra_tags = validate_tagged_image_refs(extra_tags)
        if output_type == "image":
            if output_path is not None:
                raise SpecValidationError(
                    "BuildKitBackend output_type='image' does not accept output_path; "
                    "the destination travels in the output record's name attribute"
                )
            validate_tagged_image_ref(tag, field="tag")
            require_single_manifest_attestations(
                oci_mediatypes=validated_oci_mediatypes,
                provenance=self.provenance,
                sbom=self.sbom,
            )
            output_val = _format_buildx_image_output(
                tag=tag,
                extra_tags=validated_extra_tags,
                push=validated_push,
                oci_mediatypes=validated_oci_mediatypes,
            )
        else:
            if validated_extra_tags:
                raise SpecValidationError(
                    f"BuildKitBackend extra_tags requires output_type='image', got {output_type!r}"
                )
            if validated_push:
                raise SpecValidationError(
                    f"BuildKitBackend push=True requires output_type='image', got {output_type!r}"
                )
            if validated_oci_mediatypes is not None:
                raise SpecValidationError(
                    "BuildKitBackend oci_mediatypes requires output_type='image', "
                    f"got {output_type!r}"
                )
            output_val = _format_buildx_output(output_type, output_path)
        ensure_attestations_supported_for_output(self, output_type=output_type)
        dockerfile_bytes = len(dockerfile.encode("utf-8"))
        with _temp_dockerfile(
            dockerfile, neutralize_ignorefile=_neutralize_context_ignorefile.get()
        ) as (dockerfile_path, _ignorefile_path):
            cmd: list[str] = ["docker", "buildx", "build"]
            if self.builder:
                cmd.extend(["--builder", self.builder])
            if options.platform is not None:
                cmd.extend(["--platform", options.platform])
            if options.target_stage is not None:
                cmd.extend(["--target", options.target_stage])
            if options.no_cache:
                cmd.append("--no-cache")
            for stage in options.no_cache_filter:
                cmd.extend(["--no-cache-filter", stage])
            cmd.extend(["--output", output_val])
            if output_type != "image":
                # An image output's reference already travels in the output record.
                cmd.extend(["--tag", tag])
            cmd.extend(["-f", dockerfile_path])
            if validated_metadata_file is not None:
                cmd.extend(["--metadata-file", validated_metadata_file])
            if pull:
                cmd.append("--pull")
            for entry in self.cache_from:
                cmd.extend(["--cache-from", entry])
            for entry in self.cache_to:
                cmd.extend(["--cache-to", entry])
            if self.provenance is not None:
                cmd.append(f"--provenance={_format_buildx_attestation(self.provenance)}")
            if self.sbom is not None:
                cmd.append(f"--sbom={_format_buildx_attestation(self.sbom)}")
            for k, v in labels.items():
                cmd.extend(["--label", f"{k}={v}"])
            for k, v in options.build_args.items():
                cmd.extend(["--build-arg", f"{k}={v}"])
            cmd.append(context_path)
            logger.debug(
                "containerspec.buildx.dockerfile",
                extra={
                    "dockerfile_path": dockerfile_path,
                    "dockerfile_bytes": dockerfile_bytes,
                },
            )
            try:
                await run_command(cmd, label="buildx")
            except BuildError:
                logger.debug(
                    "containerspec.buildx.dockerfile_failed",
                    extra={
                        "dockerfile_path": dockerfile_path,
                        "dockerfile_bytes": dockerfile_bytes,
                        "tag": redact_text(tag),
                    },
                )
                raise


@dataclass(frozen=True)
class BuildahBackend:
    """Build via ``buildah bud`` CLI. Daemonless — no Docker daemon needed.

    Default for FirecrackerRootfsTarget and OciTarget. Does NOT support
    ``output_type="docker"`` (use BuildKitBackend or DockerBackend for that).
    Linux-only — ``MissingToolError`` if buildah is not on PATH.
    """

    @property
    def supports_buildkit(self) -> bool:
        return True

    @property
    def requires_unshare(self) -> bool:
        """Whether Buildah needs an explicit user namespace (rootless Linux)."""
        return sys.platform == "linux" and os.geteuid() != 0

    def preflight(self) -> None:
        """Fail before staging when the ``buildah`` CLI is not on PATH."""
        from containerspec.rootfs import check_buildah

        check_buildah()

    async def solve_and_export(
        self,
        *,
        dockerfile: str,
        tag: str,
        output_type: str,
        output_path: str | None,
        labels: dict[str, str],
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
        push: bool = False,
        oci_mediatypes: bool | None = None,
        metadata_file: str | None = None,
        extra_tags: Sequence[str] = (),
    ) -> None:
        """Build ``dockerfile`` and export it through ``buildah``.

        On rootless Linux, ``output_type="local"`` exports inside a Buildah
        user namespace, so container UIDs/GIDs are preserved as subordinate
        host IDs and ``0600``/``0700`` files stay container-owned. Direct
        callers of a rootless local export must remove the destination with
        ``buildah unshare -- rm -rf -- <dest>``; host-side removal can fail on
        subordinate-UID files and directories. ``FirecrackerRootfsTarget``
        performs that cleanup itself.

        ``target_stage`` becomes ``--target`` and ``no_cache`` becomes
        ``--no-cache``. A non-empty ``no_cache_filter`` is rejected with
        :class:`SpecValidationError` before ``buildah`` is probed: this backend
        does not enable ``--layers``, which Buildah's per-stage filter requires.
        Image export options (``push``, ``oci_mediatypes``, ``metadata_file``,
        ``extra_tags``) are rejected the same way because Buildah has no
        equivalent.
        """
        options = _validated_solve_options(
            build_args=build_args,
            platform=platform,
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
        )
        validated_push, validated_oci_mediatypes = _validated_export_controls(
            push=push, oci_mediatypes=oci_mediatypes
        )
        validated_extra_tags = validate_tagged_image_refs(extra_tags)
        ensure_export_options_supported(
            self,
            push=validated_push,
            oci_mediatypes=validated_oci_mediatypes,
            metadata_file=metadata_file,
            extra_tags=validated_extra_tags,
        )
        ensure_no_cache_filter_supported(self, options.no_cache_filter)

        from containerspec.rootfs import check_buildah

        check_buildah()

        if output_type not in ("oci", "local"):
            raise BuildError(
                f"BuildahBackend does not support output_type={output_type!r}. "
                "Use BuildKitBackend or DockerBackend for Docker targets."
            )
        if not output_path:
            raise BuildError(f"BuildahBackend requires output_path for output_type={output_type!r}")

        # The oci-archive: transport parses path[:reference] at the first
        # colon, so a colon in the path would be silently mis-split. Reject
        # up front, before spending time on the build.
        if output_type == "oci" and ":" in str(output_path):
            raise BuildError(
                f"OCI output_path must not contain a colon "
                f"(the oci-archive transport reserves ':'): {output_path!r}"
            )

        temp_tag = f"localhost/containerspec-build:{uuid.uuid4().hex[:12]}"
        bud_attempted = False
        bud_completed = False
        primary_failed = False
        try:
            with _temp_dockerfile(
                dockerfile, neutralize_ignorefile=_neutralize_context_ignorefile.get()
            ) as (dockerfile_path, ignorefile_path):
                build_cmd: list[str] = [
                    "buildah",
                    "bud",
                    "-f",
                    dockerfile_path,
                ]
                if ignorefile_path is not None:
                    build_cmd.extend(["--ignorefile", ignorefile_path])
                build_cmd.extend(["-t", temp_tag])
                if pull:
                    build_cmd.append("--pull")
                if options.platform is not None:
                    build_cmd.extend(["--platform", options.platform])
                if options.target_stage is not None:
                    build_cmd.extend(["--target", options.target_stage])
                if options.no_cache:
                    build_cmd.append("--no-cache")
                for k, v in labels.items():
                    build_cmd.extend(["--label", f"{k}={v}"])
                for k, v in options.build_args.items():
                    build_cmd.extend(["--build-arg", f"{k}={v}"])
                build_cmd.append(context_path)
                bud_attempted = True
                await run_command(build_cmd, label="buildah.bud")
                bud_completed = True

            if output_type == "oci":
                # -f takes a manifest type (oci|v2s2|v2s1); the destination needs
                # the oci-archive: transport prefix or buildah pushes to a registry.
                push_cmd = ["buildah", "push", "-f", "oci", temp_tag, f"oci-archive:{output_path}"]
                await run_command(push_cmd, label="buildah.push.oci")
            else:
                await self._export_filesystem(tag=temp_tag, dest=output_path)
        except BaseException:
            primary_failed = True
            raise
        finally:
            rmi_err: Exception | None = None
            cancelled_during_cleanup = False
            if bud_attempted:
                _, cancelled_during_cleanup, rmi_err = await run_cleanup_command(
                    ["buildah", "rmi", "-f", temp_tag],
                    label="buildah.rmi",
                    timeout=_BUILDAH_CLEANUP_TIMEOUT_SECONDS,
                    ignore_stderr_markers=() if bud_completed else _BUILDAH_MISSING_IMAGE_MARKERS,
                )
            if not primary_failed:
                if cancelled_during_cleanup:
                    raise asyncio.CancelledError
                if rmi_err is not None:
                    raise rmi_err

    async def _export_filesystem(self, *, tag: str, dest: str) -> None:
        """Export the working container's filesystem to ``dest``.

        Rootless Linux mounts and copies inside one ``buildah unshare``
        invocation, because a host-side ``buildah mount`` cannot read the
        subordinate-UID files of a rootless container. Rootful Linux and
        non-Linux hosts keep the direct ``buildah mount`` + ``cp -a`` path.
        """
        container_name = f"containerspec-export-{uuid.uuid4().hex[:12]}"
        use_unshare = self.requires_unshare
        from_attempted = False
        from_completed = False
        mount_attempted = False
        mount_completed = False
        primary_failed = False
        try:
            # Record acquisition intent before awaiting so cancellation or
            # invalid stdout after buildah creates the container still cleans up.
            from_attempted = True
            from_cmd = ["buildah", "from", "--name", container_name, tag]
            _, stdout, _ = await run_command(from_cmd, label="buildah.from")
            # Validate single-line output; container_name remains the teardown handle.
            _parse_single_line_output(stdout, label="buildah.from")
            from_completed = True

            if use_unshare:
                # ``dest`` is positional ``$1`` (never shell-interpolated) and
                # ``exec`` avoids an extra shell process, so cancellation reaches
                # ``cp`` itself across ``buildah unshare`` via process-group
                # termination rather than a wrapper that outlives the signal.
                unshare_cmd = [
                    "buildah",
                    "unshare",
                    "--mount",
                    f"root={container_name}",
                    "--",
                    "/bin/sh",
                    "-c",
                    'exec cp -a -- "$root/." "$1/"',
                    "--",
                    dest,
                ]
                await run_command(unshare_cmd, label="buildah.copy")
            else:
                # Record mount intent before awaiting so cancellation after buildah
                # mounts in its store still unmounts during teardown.
                mount_attempted = True
                mount_cmd = ["buildah", "mount", container_name]
                _, stdout, _ = await run_command(mount_cmd, label="buildah.mount")
                mount_completed = True
                mountpoint = _parse_single_line_output(stdout, label="buildah.mount")

                copy_cmd = ["cp", "-a", f"{mountpoint}/.", dest + "/"]
                await run_command(copy_cmd, label="buildah.copy")
        except BaseException:
            primary_failed = True
            raise
        finally:
            umount_err: Exception | None = None
            rm_err: Exception | None = None
            cancelled_during_cleanup = False
            # Rootless export mounts through ``buildah unshare`` rather than a
            # host ``buildah mount``, but the container may still be mounted, so
            # tear it down once the container exists.
            if mount_attempted or (use_unshare and from_completed):
                _, umount_cancelled, umount_err = await run_cleanup_command(
                    ["buildah", "umount", container_name],
                    label="buildah.umount",
                    timeout=_BUILDAH_CLEANUP_TIMEOUT_SECONDS,
                    ignore_stderr_markers=(() if mount_completed else _BUILDAH_NOT_MOUNTED_MARKERS),
                )
                cancelled_during_cleanup = cancelled_during_cleanup or umount_cancelled
            if from_attempted:
                _, rm_cancelled, rm_err = await run_cleanup_command(
                    ["buildah", "rm", container_name],
                    label="buildah.rm",
                    timeout=_BUILDAH_CLEANUP_TIMEOUT_SECONDS,
                    ignore_stderr_markers=(
                        () if from_completed else _BUILDAH_MISSING_CONTAINER_MARKERS
                    ),
                )
                cancelled_during_cleanup = cancelled_during_cleanup or rm_cancelled

            if not primary_failed:
                if cancelled_during_cleanup:
                    raise asyncio.CancelledError
                cleanup_err = umount_err or rm_err
                if cleanup_err is not None:
                    raise cleanup_err


@dataclass(frozen=True)
class DockerBackend:
    """Build via docker-py. Docker target only (fallback when buildx unavailable).

    ``build()`` reuses ``client`` when one is supplied here, and
    ``DockerTarget.export()`` forwards its build client so a fallback build never
    opens a second daemon connection. Only a client this backend creates itself is
    closed, and only after every worker still leasing it has exited.
    """

    client: Any = None

    @property
    def supports_buildkit(self) -> bool:
        return False

    async def solve_and_export(
        self,
        *,
        dockerfile: str,
        tag: str,
        output_type: str,
        output_path: str | None,
        labels: dict[str, str],
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
        push: bool = False,
        oci_mediatypes: bool | None = None,
        metadata_file: str | None = None,
        extra_tags: Sequence[str] = (),
        client: Any = None,
    ) -> None:
        """Build ``dockerfile`` with docker-py's classic builder.

        ``target_stage`` becomes ``target=<stage>`` and ``no_cache=True`` becomes
        ``nocache=True``. A non-empty ``no_cache_filter`` is rejected with
        :class:`SpecValidationError` before any Docker client is opened: the
        classic builder has no per-stage cache equivalent. Image export options
        (``push``, ``oci_mediatypes``, ``metadata_file``, ``extra_tags``) are
        rejected the same way because the classic builder cannot honour them.
        """
        options = _validated_solve_options(
            build_args=build_args,
            platform=platform,
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
        )
        validated_push, validated_oci_mediatypes = _validated_export_controls(
            push=push, oci_mediatypes=oci_mediatypes
        )
        validated_extra_tags = validate_tagged_image_refs(extra_tags)
        ensure_export_options_supported(
            self,
            push=validated_push,
            oci_mediatypes=validated_oci_mediatypes,
            metadata_file=metadata_file,
            extra_tags=validated_extra_tags,
        )
        ensure_no_cache_filter_supported(self, options.no_cache_filter)
        if output_type != "docker":
            raise BuildError(
                f"DockerBackend does not support output_type='{output_type}'. "
                "Use BuildKitBackend or BuildahBackend for non-Docker targets."
            )
        ensure_compatible_docker_clients(self.client, client)

        active_client = self.client if self.client is not None else client
        local_owner: DockerClientOwner | None = None
        if active_client is None:
            active_client = await open_docker_client()
            local_owner = DockerClientOwner(active_client)
        client_owner = (
            local_owner if local_owner is not None else docker_client_lease(active_client)
        )

        primary_failed = False
        try:
            logger.info("containerspec.docker.build", extra={"tag": redact_text(tag)})
            docker_build_errors: tuple[type[Exception], ...]
            try:
                from docker.errors import BuildError as DockerBuildError
            except ImportError:
                docker_build_errors = ()
            else:
                docker_build_errors = (DockerBuildError,)

            def _run_docker_build() -> None:
                build_kwargs: dict[str, Any] = {
                    "tag": tag,
                    "pull": pull,
                    "rm": True,
                    "labels": labels,
                }
                if options.build_args:
                    build_kwargs["buildargs"] = dict(options.build_args)
                if options.platform is not None:
                    build_kwargs["platform"] = options.platform
                if options.target_stage is not None:
                    build_kwargs["target"] = options.target_stage
                if options.no_cache:
                    build_kwargs["nocache"] = True
                if context_path and context_path != "." and not _context_is_empty(context_path):
                    # The staged context is self-contained: _prepare_build_context wrote
                    # the rewritten Dockerfile into it. ``dockerfile`` must stay a
                    # context-relative name — the daemon resolves it inside the uploaded
                    # context, so an absolute host path would not be found.
                    build_kwargs["dockerfile"] = "Dockerfile"
                    build_kwargs["path"] = context_path
                else:
                    build_kwargs["fileobj"] = io.BytesIO(dockerfile.encode())
                try:
                    active_client.images.build(**build_kwargs)
                except docker_build_errors as exc:
                    raw_msg = getattr(exc, "msg", None)
                    if isinstance(raw_msg, str) and raw_msg.strip():
                        reason = raw_msg.strip()
                    elif str(exc).strip():
                        reason = str(exc).strip()
                    else:
                        reason = "unknown error"
                    log_text, returncode = _format_docker_build_log(getattr(exc, "build_log", None))
                    raise BuildError(
                        f"docker build failed: {reason}",
                        stderr=log_text or reason,
                        returncode=returncode,
                    ) from exc

            await run_with_context_lease(
                context_path,
                _run_docker_build,
                operation="docker_build",
                additional_leases=() if client_owner is None else (client_owner,),
            )
            logger.info("containerspec.docker.complete", extra={"tag": redact_text(tag)})
        except BaseException:
            primary_failed = True
            raise
        finally:
            if local_owner is not None:
                deferred_client = local_owner.release_owner()
                if deferred_client is not None:
                    await close_docker_client(deferred_client, primary_failed=primary_failed)


def _probe_docker_buildx(*, allow_docker_fallback: bool = True) -> tuple[bool, str | None]:
    """Return whether the ``docker`` CLI can build with buildx, and why not.

    ``allow_docker_fallback`` controls whether probe failures recommend the
    classic builder; registry pushes set it to false because they cannot fall back.

    Capability absences (``docker`` missing from PATH, or ``docker buildx version``
    exiting non-zero) return ``(False, reason)`` as a low-cardinality token for
    structured logging. Liveness or execution failures (timeout or ``OSError``)
    raise ``BuildError`` rather than silently downgrading to classic builds.
    """
    if shutil.which("docker") is None:
        return False, "docker_not_on_path"
    probe_cmd = ["docker", "buildx", "version"]
    fallback_advice = (
        "pass backend=DockerBackend() to opt into the classic builder explicitly"
        if allow_docker_fallback
        else "RegistryTarget requires docker buildx; install the Buildx plugin or run "
        "`docker buildx version` to diagnose it. Registry pushes never fall back to "
        "Buildah or the classic Docker builder"
    )
    try:
        proc = subprocess.run(  # noqa: S603 -- fixed docker CLI probe verified on PATH above
            probe_cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=_DOCKER_BUILDX_PROBE_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise BuildError(
            f"docker buildx version probe timed out after {_DOCKER_BUILDX_PROBE_TIMEOUT_SECONDS:g}s; "
            f"{fallback_advice}",
            cmd=probe_cmd,
        ) from exc
    except OSError as exc:
        raise BuildError(
            f"docker buildx version probe failed ({exc}); {fallback_advice}",
            cmd=probe_cmd,
        ) from exc
    if proc.returncode != 0:
        return False, "nonzero_exit"
    return True, None


def auto_detect_backend(*, target: BuildTarget | None = None, client: Any = None) -> BuildBackend:
    """Pick the best backend for the given target.

    ``client`` is a Docker client the caller already created; it is handed to a
    ``DockerBackend`` so a fallback build reuses that connection instead of
    negotiating a second one.

    - RegistryTarget: BuildKitBackend when buildx is available, else an
      actionable ``BuildError``. A registry push has no Buildah or classic
      Docker equivalent, so it never falls back.
    - DockerTarget: BuildKitBackend if buildx is available, else DockerBackend.
    - FirecrackerRootfsTarget / OciTarget: BuildahBackend if available (daemonless),
      else BuildKitBackend if buildx is available, else DockerBackend (will error
      for non-Docker output types).
    """
    from containerspec.targets import DockerTarget, RegistryTarget

    if isinstance(target, RegistryTarget):
        has_buildx, reason = _probe_docker_buildx(allow_docker_fallback=False)
        if has_buildx:
            return BuildKitBackend()
        logger.warning(
            "containerspec.backend.buildx_unavailable",
            extra={
                "reason": reason,
                "fallback_backend": "none",
                "target": type(target).__name__,
            },
        )
        raise BuildError(
            "RegistryTarget requires docker buildx to push an image, but it is "
            f"unavailable ({reason}). Install the Buildx plugin or run "
            "`docker buildx version` to diagnose it; registry pushes never fall "
            "back to Buildah or the classic Docker builder."
        )

    is_docker_target = isinstance(target, DockerTarget) if target else True

    if is_docker_target:
        has_buildx, reason = _probe_docker_buildx()
        if has_buildx:
            return BuildKitBackend()
        logger.warning(
            "containerspec.backend.buildx_unavailable",
            extra={
                "reason": reason,
                "fallback_backend": "DockerBackend",
                "target": type(target).__name__,
            },
        )
        return DockerBackend(client=client)

    if shutil.which("buildah") is not None:
        return BuildahBackend()
    has_buildx, reason = _probe_docker_buildx()
    if has_buildx:
        return BuildKitBackend()
    logger.warning(
        "containerspec.backend.buildx_unavailable",
        extra={
            "reason": reason,
            "fallback_backend": "none",
            "target": type(target).__name__,
        },
    )
    return DockerBackend(client=client)
