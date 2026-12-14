"""Build targets — output formats for ImageSpec.build()."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import os
import stat
import tempfile
from collections.abc import Awaitable, Callable, Generator, Mapping, Sequence, Set
from dataclasses import KW_ONLY, dataclass
from pathlib import Path
from typing import Any, Final, Literal, Protocol, cast, get_args, runtime_checkable

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows
    _fcntl = None

from containerspec._graph import hash_canonical_json
from containerspec._process import (
    BuildError,
    current_clock,
    observe_abandoned_task,
    redact_text,
    run_cleanup_command,
    track_abandoned_task,
    wait_absorbing_cancel,
)
from containerspec._staging import (
    file_sha256,
    remove_tree_async,
    run_with_lease,
    validate_and_hash_artifact,
)
from containerspec.backends import BuildBackend, ensure_single_manifest_compatibility
from containerspec.rootfs import (
    check_mke2fs,
    convert_oci_to_rootfs,
    create_ext4,
    write_sidecar,
)
from containerspec.validation import (
    SPEC_LABEL,
    SpecValidationError,
    frozen_mapping,
    validate_artifact_path,
    validate_bool,
    validate_build_args,
    validate_build_cache_controls,
    validate_image_ref,
    validate_image_tag,
    validate_image_tags,
    validate_label_mapping,
    validate_oci_digest,
    validate_oci_media_type,
    validate_platform,
    validate_repo_name,
)

logger = logging.getLogger("containerspec")

ARTIFACT_FINALIZATION_TIMEOUT_SECONDS: float = 60.0
_SLOW_VERIFY_SECONDS: float = 5.0
_BUILDAH_ROOTFS_CLEANUP_TIMEOUT_SECONDS: float = 30.0
_METADATA_FILE_PREFIX: Final[str] = "containerspec-metadata-"
_MAX_METADATA_FILE_BYTES: Final[int] = 16 * 1024 * 1024
_PUSH_MAY_HAVE_COMPLETED: Final[str] = (
    "The image may have been pushed to the registry even though its digest could not be verified"
)
_PUBLISH_LOCK_UNAVAILABLE_MSG: Final[str] = (
    "File-target publication locking requires POSIX fcntl.flock"
)


@dataclass(frozen=True)
class BuiltImage:
    """Result of building a Docker target.

    ``digest`` is the built image's ID in the local Docker daemon (``sha256:...``),
    not a registry digest; it is ``None`` when the daemon did not report one,
    including a build that opened no docker-py client and therefore never asked
    for the ID through docker-py.

    ``hf_home`` and ``uid`` are resolved from the spec when the image is built
    through ``ImageSpec.build()``; both are ``None`` when not enriched. ``hf_home``
    is also ``None`` when the active non-root user's home is not statically known
    (for example ``switch_user("1000:1000")`` without ``home=``), never root's
    ``/root/.cache/huggingface``. ``uid`` is ``None`` when the active user's numeric
    uid is not statically known.

    ``cached`` reports whether the build was served from an existing image
    (``True``) or exported fresh (``False``).
    """

    tag: str
    digest: str | None = None
    hf_home: str | None = None
    uid: int | None = None
    cached: bool = False


@dataclass(frozen=True)
class PushedImage:
    """Result of pushing an image to a registry.

    ``tag`` is the full primary pushed reference (``<name>:<tag>``). ``digest``
    is the OCI manifest or image-index digest Buildx reported for the push, and
    ``digest_ref`` pins that digest as ``<name>@<digest>``. ``spec_hash`` is the
    16-character canonical spec hash the image was built from, so a pushed
    artifact can be correlated with ``content_hash()``. A push that published
    ``RegistryTarget.extra_tags`` reports only the primary reference here; every
    extra tag resolves to the same ``digest``, ``digest_ref``, and
    ``media_type``.

    ``hf_home`` and ``uid`` are resolved from the spec when the image is pushed
    through ``ImageSpec.build()``; both are ``None`` when not enriched and keep
    the same ``None`` semantics as ``BuiltImage``.

    ``media_type`` is the manifest media type the builder reported for the push,
    or ``None`` when it reported none (older Buildx releases and custom backends
    may omit it). It keeps the builder's spelling and is validated as an ASCII
    RFC 6838 media type, so a caller can tell a single image manifest from an
    image index without querying the registry. A present but malformed descriptor
    or media type fails the build instead of being treated as ``None``.

    ``cached`` reports whether the result was served from an existing artifact
    (``True``) or exported fresh (``False``). A registry push is never served
    from ContainerSpec's local target cache, so built-in flows always report
    ``False``.
    """

    tag: str
    digest: str
    digest_ref: str
    spec_hash: str
    hf_home: str | None = None
    uid: int | None = None
    cached: bool = False
    media_type: str | None = None

    def __post_init__(self) -> None:
        validate_oci_digest(self.digest, field="PushedImage digest")
        if self.media_type is not None:
            validate_oci_media_type(self.media_type, field="PushedImage media_type")


@dataclass(frozen=True)
class FirecrackerRootfs:
    """Result of building a Firecracker rootfs target."""

    path: str
    hash: str
    size_mb: int
    cached: bool = False


@dataclass(frozen=True)
class OciArtifact:
    """Result of building an OCI tarball target."""

    path: str
    hash: str
    cached: bool = False


@runtime_checkable
class BuildTarget(Protocol):
    """A build output target. Implement to add new output formats."""

    @property
    def name(self) -> str: ...

    @property
    def needs_client(self) -> bool: ...

    def exists(self, *, hash: str, client: Any | None) -> bool: ...

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: BuildBackend,
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> Any:
        """Export the built artifact on a cache miss.

        ``build_args``, ``platform``, ``target_stage``, ``no_cache``, and
        ``no_cache_filter`` are optional keyword-only invocation inputs. For
        runtime compatibility, ``ImageSpec.build()`` omits each of them at its
        default (``None``, ``False``, or empty), so custom targets that predate
        them keep working at runtime; custom implementers using strict static
        type checking should add them to match the protocol.
        """
        ...

    def result_from_cache(self, *, hash: str, client: Any | None) -> Any: ...


@runtime_checkable
class AtomicCacheTarget(BuildTarget, Protocol):
    """A ``BuildTarget`` that validates cache state and builds its result in one ``lookup_cache()`` call.

    ``DockerTarget`` reads the local image ID in a single daemon request, and
    file targets verify artifact/sidecar stability before returning a hit
    (returning ``None`` on ambiguous concurrent replacement). File targets still
    point at a mutable filesystem path whose bytes are not made immutable after
    return.
    """

    def lookup_cache(self, *, hash: str, client: Any | None) -> Any | None: ...


@runtime_checkable
class PreflightTarget(Protocol):
    """Internal protocol for targets that validate host export prerequisites before staging."""

    def preflight_export(self) -> None: ...


def _sidecar_path(artifact_path: str) -> Path:
    return Path(f"{artifact_path}.containerspec.json")


def _file_identity(st: os.stat_result) -> tuple[int, int, int, int, int]:
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _require_publish_lock_support() -> Any:
    if _fcntl is None:
        raise RuntimeError(_PUBLISH_LOCK_UNAVAILABLE_MSG)
    return _fcntl


@contextlib.contextmanager
def _publish_lock(final_path: Path) -> Generator[None]:
    """Serialize artifact and sidecar publication for ``final_path`` across threads and processes."""
    fcntl_mod = _require_publish_lock_support()
    lock_path = final_path.parent / f".{final_path.name}.containerspec.lock"
    # Never unlink lock_path: removing an flock target breaks exclusion across inode swaps.
    with lock_path.open("a+b") as lock_file:
        fcntl_mod.flock(lock_file.fileno(), fcntl_mod.LOCK_EX)
        try:
            yield
        finally:
            fcntl_mod.flock(lock_file.fileno(), fcntl_mod.LOCK_UN)


def _publish_staged_artifact(
    staged: Path,
    final_path: Path,
    *,
    hash_16: str,
    spec_json: str,
    artifact_size: int,
    artifact_sha256: str,
    target_params: dict[str, Any] | None,
) -> None:
    """Replace ``final_path`` with a pre-hashed staged artifact and record its sidecar.

    Unlinking any pre-existing sidecar before ``os.replace`` ensures lock-free
    concurrent readers observe a routine ``sidecar_missing`` miss rather than a
    newly replaced artifact paired with an old sidecar, and a failure during
    ``os.replace`` safely forces a rebuild on the next lookup. Holding
    ``_publish_lock`` serializes concurrent publishers so each publication
    produces a coherent artifact/sidecar pair (without guaranteeing lock
    acquisition order or recency across concurrent writers).
    """
    sidecar_path = _sidecar_path(str(final_path))
    with _publish_lock(final_path):
        sidecar_path.unlink(missing_ok=True)
        os.replace(staged, final_path)
        write_sidecar(
            str(sidecar_path),
            hash_16=hash_16,
            spec_json=spec_json,
            artifact_size=artifact_size,
            artifact_sha256=artifact_sha256,
            target_params=target_params,
        )


async def _export_and_publish(
    final_path: Path,
    *,
    hash_16: str,
    canonical_json: str,
    produce: Callable[[Path], Awaitable[None]],
    target_params: dict[str, Any] | None = None,
) -> None:
    """Run ``produce`` against a private staging path and publish its artifact atomically.

    The staged file keeps the final basename inside a same-parent directory, so
    publication is a single ``os.replace`` on one filesystem. Validation and
    content hashing run off-thread before the fixed finalization deadline starts
    so large artifacts do not exhaust the publication budget. Nothing at
    ``final_path`` or in its sidecar is touched unless ``produce`` leaves a
    non-empty regular file behind.
    """
    _require_publish_lock_support()
    final_path.parent.mkdir(parents=True, exist_ok=True)
    export_dir = Path(tempfile.mkdtemp(dir=final_path.parent, prefix=".containerspec-export-"))
    staged = export_dir / final_path.name
    primary_failed = False
    hashing_abandoned = False
    finalization_abandoned = False

    async def _run_hashing() -> tuple[int, str]:
        try:
            if hashing_abandoned:
                raise asyncio.CancelledError
            return await asyncio.to_thread(validate_and_hash_artifact, staged)
        finally:
            if hashing_abandoned:
                await remove_tree_async(str(export_dir), event_prefix="containerspec.export")

    async def _run_finalization(artifact_size: int, artifact_sha256: str) -> None:
        try:
            await asyncio.to_thread(
                _publish_staged_artifact,
                staged,
                final_path,
                hash_16=hash_16,
                spec_json=canonical_json,
                artifact_size=artifact_size,
                artifact_sha256=artifact_sha256,
                target_params=target_params,
            )
        finally:
            if finalization_abandoned:
                await remove_tree_async(str(export_dir), event_prefix="containerspec.export")

    try:
        await produce(staged)
        hash_task = asyncio.create_task(_run_hashing())
        try:
            artifact_size, artifact_sha256 = await asyncio.shield(hash_task)
        except BaseException as exc:
            # An unfinished worker transfers ``export_dir`` cleanup to its own
            # finally; a settled one leaves it with the outer finally.
            hashing_abandoned = observe_abandoned_task(
                hash_task,
                exc,
                event="containerspec.export.hashing_failed",
                extra={"path": str(final_path), "export_dir": str(export_dir)},
            )
            raise

        clock = current_clock()
        started = clock.now()
        finalization = asyncio.create_task(_run_finalization(artifact_size, artifact_sha256))
        try:
            completed, was_cancelled = await wait_absorbing_cancel(
                finalization, timeout=ARTIFACT_FINALIZATION_TIMEOUT_SECONDS
            )
        except BaseException as exc:
            finalization_abandoned = observe_abandoned_task(
                finalization,
                exc,
                event="containerspec.export.finalization_failed",
                extra={"path": str(final_path), "export_dir": str(export_dir)},
            )
            raise
        if completed:
            finalization.result()
            if was_cancelled:
                raise asyncio.CancelledError
        else:
            finalization_abandoned = True
            elapsed = round(clock.now() - started, 3)
            logger.warning(
                "containerspec.export.finalization_slow",
                extra={
                    "operation": "publish_artifact",
                    "path": str(final_path),
                    "export_dir": str(export_dir),
                    "elapsed_seconds": elapsed,
                },
            )
            track_abandoned_task(
                finalization,
                event="containerspec.export.finalization_failed",
                extra={"path": str(final_path), "export_dir": str(export_dir)},
            )
            if was_cancelled:
                raise asyncio.CancelledError
            raise TimeoutError(
                f"Artifact finalization for {final_path} did not finish within "
                f"{ARTIFACT_FINALIZATION_TIMEOUT_SECONDS:g}s"
            )
    except BaseException:
        primary_failed = True
        raise
    finally:
        # Only remove export_dir once background workers have settled; if a
        # hashing or publication worker is still running, its own finally block
        # reclaims export_dir after the worker thread exits.
        if not hashing_abandoned and not finalization_abandoned:
            try:
                await remove_tree_async(str(export_dir), event_prefix="containerspec.export")
            except asyncio.CancelledError:
                if not primary_failed:
                    raise


def _sidecar_exists(
    artifact_path: str,
    hash_16: str,
    *,
    expected_params: dict[str, Any] | None = None,
) -> bool:
    """Check if an artifact and its sidecar exist and pass integrity checks."""
    artifact = Path(artifact_path)
    sidecar = _sidecar_path(artifact_path)

    if not os.path.lexists(artifact) and not os.path.lexists(sidecar):
        return False

    def _miss(reason: str) -> bool:
        # Routine invalidation: the artifact is intact, this build just does not match.
        logger.debug(
            "containerspec.cache.miss",
            extra={"artifact": artifact_path, "hash": hash_16, "reason": reason},
        )
        return False

    def _integrity_failure(reason: str, *, exc: BaseException | None = None) -> bool:
        # The artifact or its metadata is missing, unreadable, or does not match its record.
        extra: dict[str, object] = {"artifact": artifact_path, "hash": hash_16, "reason": reason}
        if exc is not None:
            extra["error"] = redact_text(str(exc))
            if isinstance(exc, OSError) and exc.errno is not None:
                extra["errno"] = exc.errno
        logger.warning("containerspec.cache.integrity_failed", extra=extra)
        return False

    try:
        artifact_st_before = os.stat(artifact)
    except FileNotFoundError:
        if not os.path.lexists(sidecar):
            return _miss("concurrent_update")
        return _integrity_failure("artifact_missing_or_not_file")
    except OSError as exc:
        return _integrity_failure("artifact_read_error", exc=exc)
    if not stat.S_ISREG(artifact_st_before.st_mode):
        return _integrity_failure("artifact_missing_or_not_file")
    artifact_size = artifact_st_before.st_size
    if artifact_size == 0:
        return _integrity_failure("artifact_empty")

    try:
        with sidecar.open("rb") as f:
            sidecar_st_before = os.fstat(f.fileno())
            sidecar_bytes = f.read()
        raw: object = json.loads(sidecar_bytes.decode("utf-8"))
    except FileNotFoundError:
        return _miss("sidecar_missing")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return _integrity_failure("sidecar_corrupt", exc=exc)
    except OSError as exc:
        return _integrity_failure("sidecar_read_error", exc=exc)
    if not isinstance(raw, dict):
        return _integrity_failure("sidecar_corrupt")
    data = cast(dict[str, object], raw)

    artifact_id_before = _file_identity(artifact_st_before)
    sidecar_id_before = _file_identity(sidecar_st_before)

    def _changed_concurrently() -> bool:
        try:
            artifact_st_after = os.stat(artifact)
            sidecar_st_after = os.stat(sidecar)
        except FileNotFoundError:
            return True
        return (
            _file_identity(artifact_st_after) != artifact_id_before
            or _file_identity(sidecar_st_after) != sidecar_id_before
        )

    def _mismatch(reason: str, *, exc: BaseException | None = None) -> bool:
        try:
            if _changed_concurrently():
                return _miss("concurrent_update")
        except OSError as stat_exc:
            if exc is None:
                exc = stat_exc
        return _integrity_failure(reason, exc=exc)

    if data.get("hash") != hash_16:
        return _miss("hash_mismatch")

    if expected_params is not None:
        if "target_params" not in data:
            return _miss("missing_target_params")
        if data["target_params"] != expected_params:
            return _miss("target_params_mismatch")

    if "artifact_size" not in data:
        return _miss("missing_artifact_size")
    recorded_size = data["artifact_size"]
    if type(recorded_size) is not int:
        return _integrity_failure("artifact_size_mismatch")
    if artifact_size != recorded_size:
        return _mismatch("artifact_size_mismatch")

    if "artifact_sha256" not in data:
        return _miss("missing_artifact_sha256")
    recorded_sha256 = data["artifact_sha256"]
    if not isinstance(recorded_sha256, str):
        return _integrity_failure("artifact_sha256_mismatch")
    logger.debug(
        "containerspec.cache.verify_start",
        extra={"artifact": str(artifact), "hash": hash_16, "size": recorded_size},
    )
    clock = current_clock()
    verify_started = clock.now()
    try:
        actual_sha256 = file_sha256(artifact)
    except FileNotFoundError:
        return _miss("concurrent_update")
    except OSError as exc:
        return _mismatch("artifact_read_error", exc=exc)
    elapsed_seconds = clock.now() - verify_started
    matched = actual_sha256 == recorded_sha256
    logger.debug(
        "containerspec.cache.verify_complete",
        extra={
            "artifact": str(artifact),
            "hash": hash_16,
            "size": artifact_size,
            "elapsed_seconds": round(elapsed_seconds, 3),
            "matched": matched,
        },
    )
    if elapsed_seconds >= _SLOW_VERIFY_SECONDS:
        logger.warning(
            "containerspec.cache.verify_slow",
            extra={
                "artifact": str(artifact),
                "hash": hash_16,
                "size": artifact_size,
                "elapsed_seconds": round(elapsed_seconds, 3),
            },
        )
    if not matched:
        return _mismatch("artifact_sha256_mismatch")
    try:
        if _changed_concurrently():
            return _miss("concurrent_update")
    except OSError as exc:
        return _integrity_failure("artifact_read_error", exc=exc)
    return True


def _extract_image_id(image: Any) -> str | None:
    image_id = getattr(image, "id", None)
    if isinstance(image_id, str) and image_id:
        return image_id
    return None


def _resolve_local_image_digest(client: Any, tag: str) -> str | None:
    """Return the local daemon's image ID for ``tag``, or ``None`` when unavailable."""
    if client is None:
        return None
    try:
        image = client.images.get(tag)
    except Exception as exc:
        # The digest is advisory on the post-build export path: a completed
        # build must not fail because the daemon could not report its ID.
        logger.warning(
            "containerspec.docker.digest_unavailable",
            extra={"tag": redact_text(tag), "error": redact_text(str(exc))},
        )
        return None
    return _extract_image_id(image)


def _invocation_options(
    *,
    build_args: Mapping[str, str] | None,
    platform: str | None,
    target_stage: str | None,
    no_cache: bool,
    no_cache_filter: Sequence[str],
) -> dict[str, Any]:
    """Validate invocation options and omit those with no value.

    Defaults are omitted rather than forwarded so backends that predate these
    options keep working on default builds. Stage names are checked for syntax
    only, because a target has no ``ImageSpec`` to resolve a stage universe from;
    ``build()`` owns stage existence and canonicalization. Validation
    distinguishes an empty mapping from a falsey invalid container.
    """
    validated_target, validated_no_cache, validated_filter = validate_build_cache_controls(
        target_stage=target_stage,
        no_cache=no_cache,
        no_cache_filter=no_cache_filter,
        available=None,
    )
    options: dict[str, Any] = {}
    validated_build_args = validate_build_args(build_args)
    if validated_build_args is not None:
        options["build_args"] = validated_build_args
    if platform is not None:
        options["platform"] = validate_platform(platform)
    if validated_target is not None:
        options["target_stage"] = validated_target
    if validated_no_cache:
        options["no_cache"] = True
    if validated_filter:
        options["no_cache_filter"] = validated_filter
    return options


def _freeze_runtime_labels(labels: Mapping[str, str] | None) -> Mapping[str, str] | None:
    """Validate, sort, and freeze runtime labels, normalizing an empty set to ``None``."""
    if labels is None:
        return None
    validated = validate_label_mapping(labels, allow_empty=True)
    return frozen_mapping(validated) if validated else None


def _resolve_image_tag(name: str, tag: str | None, hash_16: str) -> str:
    """Return ``{name}:{tag}`` when a tag is explicit, else ``{name}:sha-{hash_16}``."""
    suffix = tag if tag is not None else f"sha-{hash_16}"
    return f"{name}:{suffix}"


def _build_export_labels(
    runtime_labels: Mapping[str, str] | None,
    *,
    attach_spec_label: bool,
    canonical_json: str,
) -> dict[str, str]:
    """Merge runtime labels with the canonical spec label attached last.

    Runtime labels keep their validated sorted order and are written first, so an
    attached ``SPEC_LABEL`` cannot be overridden. Omitting it exports only the
    caller's runtime labels and leaves labels inherited from a parent image in
    place.
    """
    labels = dict(runtime_labels or {})
    if attach_spec_label:
        labels[SPEC_LABEL] = canonical_json
    return labels


def _image_carries_matching_spec_label(image: Any, hash_16: str) -> bool:
    """Return whether ``image`` declares a ``SPEC_LABEL`` for this build's content hash.

    A label inherited from a parent image names that parent's content hash, so it
    never matches this build's own label. Missing, non-string, or non-mapping
    label data is treated as absent rather than trusted.
    """
    labels = getattr(image, "labels", None)
    if not isinstance(labels, Mapping):
        return False
    spec_label = cast(Mapping[object, object], labels).get(SPEC_LABEL)
    if not isinstance(spec_label, str):
        return False
    return hash_canonical_json(spec_label)[:16] == hash_16


def _image_tag_refs(image: Any) -> set[str]:
    """Return the local references ``image`` already carries.

    docker-py exposes ``Image.tags`` from the daemon's ``RepoTags``, which can be
    absent. Anything that is not a sequence or set of strings counts as unknown,
    so the caller tags rather than assuming an alias is already in place.
    """
    tags = getattr(image, "tags", None)
    if isinstance(tags, str | bytes | bytearray) or not isinstance(tags, Sequence | Set):
        return set()
    return {tag for tag in cast(Sequence[object] | Set[object], tags) if isinstance(tag, str)}


def _filter_effective_extra_tags(
    name: str, extra_tags: Sequence[str], primary_tag: str
) -> tuple[str, ...]:
    """Return the extra tags that differ from the resolved ``primary_tag``.

    Filtering here rather than at construction handles both a static overlap
    (``tag="dev", extra_tags=("dev",)``) and a dynamic one where the tag
    happens to spell the content hash (``extra_tags=(f"sha-{hash_16}",)``).
    """
    return tuple(tag for tag in extra_tags if f"{name}:{tag}" != primary_tag)


def extra_tag_log_fields(extra_tags: Sequence[str], *, repository: str) -> dict[str, Any]:
    """Return the full references for a target's effective extra tags, redacted as text.

    Empty when nothing applies, so callers spread the result into a log record
    without emitting an empty ``extra_tags`` field. Values are substituted only
    when the build already treats them as sensitive, so the references stay
    readable as the audit trail of which tags a push published.
    """
    if not extra_tags:
        return {}
    return {"extra_tags": [redact_text(f"{repository}:{tag}") for tag in extra_tags]}


class DockerAliasError(BuildError):
    """Raised when local ``DockerTarget.extra_tags`` cannot be applied to an image.

    A subclass of ``BuildError`` so callers catch ``BuildError`` as documented,
    while ``execute_build()`` can distinguish an alias failure from a failed
    Dockerfile build and skip saving a misleading debug Dockerfile.
    """


def _apply_extra_tags_to_image(
    image: Any,
    *,
    repository: str,
    primary_tag: str,
    extra_tags: Sequence[str],
) -> None:
    """Tag ``image`` with each additional local alias it does not already carry.

    ``image.tag`` addresses the image by its immutable ID and performs an
    idempotent Engine overwrite, so a stale alias moves to this image in one
    request without an extra ``images.get`` lookup. A failure leaves the
    requested alias set incomplete and is reported rather than retried: earlier
    aliases may already point here, so the image cannot be treated as fully
    published.
    """
    existing_tags = _image_tag_refs(image)
    for extra_tag in extra_tags:
        full_ref = f"{repository}:{extra_tag}"
        if full_ref in existing_tags:
            continue
        try:
            tagged = image.tag(repository=repository, tag=extra_tag)
        except Exception as exc:
            raise DockerAliasError(
                f"Could not tag {primary_tag} as {full_ref}; any earlier extra_tags "
                "aliases may already have been applied"
            ) from exc
        if tagged is not True:
            raise DockerAliasError(
                f"Docker did not confirm tagging {primary_tag} as {full_ref}; any earlier "
                "extra_tags aliases may already have been applied"
            )


def apply_docker_extra_tags(target: DockerTarget, *, image: Any, primary_tag: str) -> None:
    """Apply ``target``'s extra local aliases directly to an already-validated ``image``.

    Tagging the validated docker-py ``Image`` addresses it by its immutable ID
    instead of re-resolving ``primary_tag``, so a concurrent retag between cache
    validation and alias application cannot receive aliases meant for this image.

    Blocking: call from a worker thread that leases the image's client.
    """
    # The target keeps the one definition of primary-tag overlap, so this helper
    # reads it rather than restating the filter on a different code path.
    extra_tags = target._effective_extra_tags(  # pyright: ignore[reportPrivateUsage]
        primary_tag
    )
    if not extra_tags:
        return
    _apply_extra_tags_to_image(
        image,
        repository=target.name,
        primary_tag=primary_tag,
        extra_tags=extra_tags,
    )


def ensure_docker_extra_tags(
    target: DockerTarget,
    *,
    primary_tag: str,
    client: Any,
    expected_digest: str | None = None,
) -> str | None:
    """Apply ``target``'s extra local aliases to the image at ``primary_tag``.

    Returns the image ID the daemon reported so a fresh export can reuse this
    single ``images.get`` as its digest lookup. When ``expected_digest`` is
    supplied, verifies the resolved image ID still matches it before tagging so
    a mutable primary tag that moved cannot receive unvalidated aliases. A
    failed lookup, mismatch, or tag fails closed with ``DockerAliasError`` (a
    ``BuildError`` subclass): a requested alias is part of the published state,
    so a partially tagged image must never look like a successful build.

    Blocking: call from a worker thread that leases ``client``.
    """
    # The target keeps the one definition of primary-tag overlap, so this helper
    # reads it rather than restating the filter on a different code path.
    extra_tags = target._effective_extra_tags(  # pyright: ignore[reportPrivateUsage]
        primary_tag
    )
    if not extra_tags:
        return None
    try:
        image = client.images.get(primary_tag)
    except Exception as exc:
        raise DockerAliasError(
            f"Could not read {primary_tag} from the Docker daemon to apply extra_tags"
        ) from exc
    image_id = _extract_image_id(image)
    if expected_digest is not None and image_id != expected_digest:
        raise DockerAliasError(
            f"Local image at {primary_tag} changed after cache validation "
            f"(expected {expected_digest}, found {image_id}); refusing to apply extra_tags"
        )
    _apply_extra_tags_to_image(
        image,
        repository=target.name,
        primary_tag=primary_tag,
        extra_tags=extra_tags,
    )
    return image_id


def lookup_docker_cache_image(
    target: DockerTarget, *, hash: str, client: Any | None
) -> tuple[BuiltImage, Any] | None:
    """Return the validated ``(BuiltImage, image)`` pair for a local cache hit, or ``None``.

    Retaining the validated docker-py ``Image`` lets ``execute_build()`` apply
    ``extra_tags`` directly to that exact image (by its immutable ID) without a
    second ``images.get`` lookup against the primary tag.
    """
    if target.tag is not None or client is None:
        return None
    from docker.errors import ImageNotFound

    tag = target.resolve_tag(hash)
    try:
        image = client.images.get(tag)
    except ImageNotFound:
        return None
    if _image_carries_matching_spec_label(image, hash) != target.attach_spec_label:
        return None
    return BuiltImage(tag=tag, digest=_extract_image_id(image), cached=True), image


@dataclass(frozen=True)
class DockerTarget:
    """Build and load into a Docker daemon.

    ``name`` is an untagged repository name. With ``tag=None`` the local image is
    tagged ``sha-<content hash prefix>`` and reused from the local cache when it
    already exists; an explicit ``tag`` is a mutable reference the caller owns, so
    every build exports fresh and never reads or writes that cache.

    ``extra_tags`` adds further local aliases, applied as ``{name}:{extra_tag}``
    both on a fresh export and on a cache hit, so a mutable alias such as
    ``latest`` or ``dev`` can follow a content-hashed image without making the
    primary tag mutable or bypassing the cache. An alias equal to the resolved
    primary tag is dropped so one ``extra_tags`` tuple can be shared across
    targets. Aliases already pointing at the image cost no tag request; a
    failed tag fails the build instead of returning a partly tagged image.

    ``labels`` attach runtime-only image labels such as CI metadata. They are
    applied when an image is exported but never enter ``content_hash()`` or
    ``tag()``, so changing them alone reuses the cached image without relabeling
    it. ``attach_spec_label`` decides whether the canonical spec label is merged
    last and made unoverridable; ``False`` exports only ``labels`` and leaves
    labels inherited from a parent image in place.

    The local cache follows the ``(tag, attach_spec_label)`` state: an explicit
    tag bypasses the cache and exports fresh on every build;
    ``tag=None, attach_spec_label=True`` hits only an image whose own
    ``SPEC_LABEL`` matches this build's content hash;
    ``tag=None, attach_spec_label=False`` hits an image without that self label
    and misses one left by an attached build. Switching ``attach_spec_label`` in
    either direction therefore exports exactly once instead of reusing an image
    with the wrong label state. ``extra_tags`` never changes these decisions; it
    only decides which aliases the resulting image carries.

    A Docker image export needs ``BuildKitBackend`` or ``DockerBackend``;
    ``BuildahBackend`` does not support ``output_type="docker"``.

    ``needs_client`` stays ``True`` for every Docker target, because a daemon
    connection is what its cache and alias operations need and subclasses may
    depend on it. ``ImageSpec.build()`` still defers that acquisition for the
    exact built-in ``DockerTarget`` + ``BuildKitBackend`` pair, opening a client
    only for a daemon operation the build performs: resolving tag-only registry
    references, a local cache lookup, or applying ``extra_tags``. A build with no
    digest resolution to perform (all references pinned or supplied, or
    ``pin_digest=False``), that bypasses the local cache, and that has no
    effective aliases returns ``BuiltImage(tag=..., digest=None)`` without
    importing ``docker``.
    """

    name: str
    labels: Mapping[str, str] | None = None
    _: KW_ONLY
    tag: str | None = None
    extra_tags: Sequence[str] = ()
    attach_spec_label: bool = True

    def __post_init__(self) -> None:
        validate_repo_name(self.name, field="DockerTarget name")
        if self.tag is not None:
            validate_image_tag(self.tag, field="DockerTarget tag")
        object.__setattr__(
            self,
            "extra_tags",
            validate_image_tags(self.extra_tags, field="DockerTarget extra_tags"),
        )
        validate_bool(self.attach_spec_label, field="DockerTarget attach_spec_label")
        object.__setattr__(self, "labels", _freeze_runtime_labels(self.labels))

    def __hash__(self) -> int:
        # Preserve the original dataclass hash shapes for the legacy default state.
        if self.tag is None and not self.extra_tags and self.attach_spec_label:
            if self.labels is None:
                return hash((self.name,))
            # ``MappingProxyType`` is unhashable, so hash the frozen labels as pairs.
            return hash((self.name, tuple(self.labels.items())))
        labels = () if self.labels is None else tuple(self.labels.items())
        return hash((self.name, labels, self.tag, self.extra_tags, self.attach_spec_label))

    @property
    def needs_client(self) -> bool:
        """Whether a build may need a Docker daemon connection.

        Kept conservative at ``True`` so subclasses and custom backends never run
        without the client they may rely on; ``ImageSpec.build()`` defers the
        actual acquisition of a daemon connection for the exact built-in
        ``DockerTarget`` + ``BuildKitBackend`` pair.
        """
        return True

    def _effective_extra_tags(self, primary_tag: str) -> tuple[str, ...]:
        """Return the extra aliases that differ from the resolved ``primary_tag``."""
        return _filter_effective_extra_tags(self.name, self.extra_tags, primary_tag)

    def resolve_tag(self, hash_16: str) -> str:
        """Return the local image reference for content-hash prefix ``hash_16``.

        An explicit ``tag`` always wins; otherwise the tag follows the
        ``sha-<hash>`` convention shared with ``RegistryTarget``.
        """
        return _resolve_image_tag(self.name, self.tag, hash_16)

    def lookup_cache(self, *, hash: str, client: Any | None) -> BuiltImage | None:
        """Check whether ``hash`` is cached locally and return its ``BuiltImage`` in one lookup.

        An explicit ``tag`` is never served from the local cache and performs no
        daemon I/O. With a content-hashed tag the cached image's own ``SPEC_LABEL``
        decides the hit: ``attach_spec_label=True`` requires the label this build
        would attach, and ``attach_spec_label=False`` requires its absence, so
        switching the option exports once instead of reusing an image whose label
        state contradicts the target. Cache lookup never applies ``extra_tags``;
        that happens on the build path so a read-only probe cannot mutate aliases.

        Returns ``None`` on a cache miss (``ImageNotFound`` or no client). Other
        daemon or transport errors propagate instead of masquerading as a miss.
        """
        hit = lookup_docker_cache_image(self, hash=hash, client=client)
        return None if hit is None else hit[0]

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return self.lookup_cache(hash=hash, client=client) is not None

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: BuildBackend,
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> BuiltImage:
        """Export the image and then apply any additional local aliases.

        ``extra_tags`` are applied after ``backend.solve_and_export`` through one
        leased daemon lookup, so backends stay unaware of them. When ``client``
        is ``None`` and ``backend`` is a ``DockerBackend``, ``export()`` uses
        ``backend.client`` for alias tagging and advisory local-digest lookup.
        Without a client there is nothing to look the image up with, so the
        result reports ``digest=None`` without a worker hop. Without effective
        extras that lookup stays advisory: a daemon that cannot report the image
        ID yields ``digest=None`` instead of failing a completed build. With
        extras it is part of the export contract and fails closed.
        """
        from containerspec.backends import DockerBackend, docker_client_lease

        effective_extra_tags = self._effective_extra_tags(tag)
        effective_client = client
        if effective_client is None and isinstance(backend, DockerBackend):
            # The fallback backend may hold the only daemon connection this call
            # can use, so both alias tagging and the advisory digest lookup must
            # not report a missing client for it.
            effective_client = backend.client
        if effective_extra_tags and effective_client is None:
            raise DockerAliasError(
                f"Applying DockerTarget extra_tags to {tag} requires a Docker client"
            )
        solve_kwargs: dict[str, Any] = {
            "dockerfile": dockerfile,
            "tag": tag,
            "output_type": "docker",
            "output_path": None,
            "labels": _build_export_labels(
                self.labels,
                attach_spec_label=self.attach_spec_label,
                canonical_json=canonical_json,
            ),
            "pull": pull,
            "context_path": context_path,
            **_invocation_options(
                build_args=build_args,
                platform=platform,
                target_stage=target_stage,
                no_cache=no_cache,
                no_cache_filter=no_cache_filter,
            ),
        }
        if isinstance(backend, DockerBackend):
            # Forward the build's client so the fallback build reuses its daemon
            # connection instead of opening another one.
            solve_kwargs["client"] = client
        await backend.solve_and_export(**solve_kwargs)
        if effective_extra_tags:
            digest = await run_with_lease(
                docker_client_lease(effective_client),
                functools.partial(
                    ensure_docker_extra_tags,
                    self,
                    primary_tag=tag,
                    client=effective_client,
                ),
                abandoned_extra={"operation": "apply_extra_tags"},
            )
        elif effective_client is not None:
            digest = await run_with_lease(
                docker_client_lease(effective_client),
                functools.partial(_resolve_local_image_digest, effective_client, tag),
                abandoned_extra={"operation": "resolve_local_digest"},
            )
        else:
            # No client and no aliases: the local image ID is unknowable, so a
            # worker hop could only return ``None``.
            digest = None
        return BuiltImage(tag=tag, digest=digest)

    def result_from_cache(self, *, hash: str, client: Any | None) -> BuiltImage:
        """Describe the cached image for ``hash``, inspecting the daemon for its ID.

        An explicit ``tag`` is never served from the local cache, so it raises
        ``RuntimeError`` even when no client is available.
        """
        if self.tag is not None:
            raise RuntimeError(
                "DockerTarget with an explicit tag does not support local cache lookup"
            )
        tag = self.resolve_tag(hash)
        if client is None:
            return BuiltImage(tag=tag, digest=None, cached=True)
        image = client.images.get(tag)
        return BuiltImage(tag=tag, digest=_extract_image_id(image), cached=True)


def _metadata_verification_error(reason: str) -> BuildError:
    """Build the failure a registry push reports when its digest cannot be verified."""
    return BuildError(
        f"Could not verify the pushed image digest: {reason}. {_PUSH_MAY_HAVE_COMPLETED}"
    )


def _metadata_descriptor_error(reason: str) -> BuildError:
    """Build the failure a push reports when its descriptor metadata is unusable.

    The digest is already verified on this path, so the message names the
    metadata and makes no claim about the digest. Nothing read from the file is
    included.
    """
    return BuildError(
        f"Could not verify the pushed image metadata: {reason}. "
        "The image may have been pushed to the registry"
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _PushedImageMetadata:
    """The manifest digest and optional media type Buildx reported for one push."""

    digest: str
    media_type: str | None = None


def _read_pushed_image_metadata(meta_path: Path) -> _PushedImageMetadata:
    """Read the manifest digest and media type Buildx reported in ``meta_path``.

    The file is builder-written, so it is parsed as untrusted input: the read is
    bounded before parsing, the root must be a JSON object carrying a string
    ``containerimage.digest``, and that value must be an OCI digest. The config
    digest is deliberately not a fallback because it identifies the image
    configuration rather than the pushed manifest.

    ``containerimage.descriptor`` is optional because older Buildx releases and
    custom backends may omit it, and its ``mediaType`` is optional within it. An
    absent descriptor or absent ``mediaType`` yields ``media_type=None``, while a
    present descriptor that is not a JSON object or a ``mediaType`` that is not a
    valid media type string fails closed before the push result is returned.
    Nothing read from the file is included in an error message or its cause.
    """
    try:
        with meta_path.open("rb") as metadata_file:
            payload = metadata_file.read(_MAX_METADATA_FILE_BYTES + 1)
    except OSError as exc:
        raise _metadata_verification_error("the build metadata file could not be read") from exc
    if len(payload) > _MAX_METADATA_FILE_BYTES:
        raise _metadata_verification_error(
            f"the build metadata file exceeds the {_MAX_METADATA_FILE_BYTES} byte limit"
        )
    try:
        raw: object = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # JSONDecodeError retains the document and UnicodeDecodeError quotes the
        # offending byte, so chain only a fixed validation error at this boundary.
        safe_cause = SpecValidationError("build metadata file is not valid JSON")
        raise _metadata_verification_error(
            "the build metadata file is not valid JSON"
        ) from safe_cause
    if not isinstance(raw, dict):
        raise _metadata_verification_error("the build metadata file does not contain a JSON object")
    metadata = cast(dict[str, object], raw)
    digest = metadata.get("containerimage.digest")
    if not isinstance(digest, str):
        raise _metadata_verification_error(
            "the build metadata file has no string 'containerimage.digest'"
        )
    try:
        validated_digest = validate_oci_digest(digest, field="containerimage.digest")
    except SpecValidationError:
        # The validator's own message quotes the invalid value. Keep a useful
        # exception chain without exposing builder-controlled metadata in tracebacks.
        safe_cause = SpecValidationError("containerimage.digest is not a valid OCI digest")
        raise _metadata_verification_error(
            "the build metadata file's 'containerimage.digest' is not a valid OCI digest"
        ) from safe_cause

    if "containerimage.descriptor" not in metadata:
        return _PushedImageMetadata(digest=validated_digest)
    descriptor = metadata["containerimage.descriptor"]
    if not isinstance(descriptor, dict):
        raise _metadata_descriptor_error(
            "the build metadata file's 'containerimage.descriptor' is not a JSON object"
        )
    descriptor_fields = cast(dict[str, object], descriptor)
    if "mediaType" not in descriptor_fields:
        return _PushedImageMetadata(digest=validated_digest)
    media_type = descriptor_fields["mediaType"]
    if not isinstance(media_type, str):
        raise _metadata_descriptor_error(
            "the build metadata file's 'containerimage.descriptor.mediaType' is not a string"
        )
    try:
        validated_media_type = validate_oci_media_type(
            media_type, field="containerimage.descriptor.mediaType"
        )
    except SpecValidationError:
        raise _metadata_descriptor_error(
            "the build metadata file's 'containerimage.descriptor.mediaType' is not a valid "
            "OCI media type"
        ) from SpecValidationError(
            "containerimage.descriptor.mediaType is not a valid OCI media type"
        )
    return _PushedImageMetadata(digest=validated_digest, media_type=validated_media_type)


# Media types that identify an image index rather than a single image manifest.
# These are the canonical closed-set spellings the single-manifest guard quotes.
_IMAGE_INDEX_MEDIA_TYPES: Final[frozenset[str]] = frozenset(
    {
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
    }
)


def _require_single_manifest_media_type(media_type: str) -> None:
    """Fail a ``oci_mediatypes=False`` push that published an image index.

    Media types are case-insensitive, so the reported spelling is folded before
    the closed-set check, and only the closed-set literal is quoted: the builder's
    raw spelling never reaches the message.
    """
    canonical = media_type.lower()
    if canonical not in _IMAGE_INDEX_MEDIA_TYPES:
        return
    raise BuildError(
        "oci_mediatypes=False requires a single manifest, but the push published the image "
        f"as {canonical}; the image may already have been pushed to the registry as an "
        "image index instead of a single manifest"
    )


@dataclass(frozen=True)
class RegistryTarget:
    """Push a single image to an OCI registry without loading it into a local daemon.

    ``name`` is an untagged repository name and ``tag`` is an optional OCI tag.
    When ``tag`` is ``None`` the build is tagged ``sha-<content hash prefix>``,
    so a zero-config push behaves like ``DockerTarget`` but publishes to the
    registry instead of the local daemon.

    ``extra_tags`` publishes further OCI tags beside the primary reference from
    the same Buildx image export, as ``{name}:{extra_tag}``, so one push can
    publish a content-hashed reference together with a mutable alias such as
    ``latest`` or a release tag. Every effective tag resolves to the same
    manifest or image index, so ``PushedImage`` reports the shared digest and
    media type once for the primary reference. A tag that spells the resolved
    primary tag is skipped, so one ``extra_tags`` tuple can be shared across
    targets. Buildx publishes the names one after another at the end of the build, so a failed
    or cancelled push can leave a subset of the tags updated; ContainerSpec
    performs no rollback. ``extra_tags`` never enters ``content_hash()``,
    ``spec_hash``, or the resolved tag.

    ``oci_mediatypes`` controls Buildx's ``oci-mediatypes`` output attribute:
    ``None`` keeps Buildx's native media types, ``True`` forces OCI media types,
    and ``False`` forces one Docker v2 manifest. A single manifest cannot carry
    attestations, so ``False`` requires ``BuildKitBackend(provenance=False,
    sbom=False)``. ``False`` also fails closed after the push when the builder
    reports ``application/vnd.oci.image.index.v1+json`` or
    ``application/vnd.docker.distribution.manifest.list.v2+json``, because the
    export asked for one manifest and cannot undo a push that published an index.

    ``labels`` attach runtime-only image labels such as CI metadata. They are
    applied to the pushed image config and never enter ``content_hash()``,
    ``spec_hash``, or the resolved tag, though changing them changes the pushed
    image config and manifest digest. ``attach_spec_label`` decides whether the
    canonical spec label is attached last and made unoverridable; ``False``
    publishes only ``labels``.

    The pushed manifest digest and media type are read from an isolated Buildx
    ``--metadata-file`` that is removed on success, error, and cancellation, and
    malformed builder metadata fails the push closed. A push is never served from
    ContainerSpec's local target cache.
    """

    name: str
    tag: str | None = None
    oci_mediatypes: bool | None = None
    labels: Mapping[str, str] | None = None
    attach_spec_label: bool = True
    _: KW_ONLY
    extra_tags: Sequence[str] = ()

    def __post_init__(self) -> None:
        validate_repo_name(self.name, field="RegistryTarget name")
        if self.tag is not None:
            validate_image_tag(self.tag, field="RegistryTarget tag")
        if self.oci_mediatypes is not None:
            validate_bool(self.oci_mediatypes, field="RegistryTarget oci_mediatypes")
        validate_bool(self.attach_spec_label, field="RegistryTarget attach_spec_label")
        object.__setattr__(
            self,
            "extra_tags",
            validate_image_tags(self.extra_tags, field="RegistryTarget extra_tags"),
        )
        object.__setattr__(self, "labels", _freeze_runtime_labels(self.labels))

    def __hash__(self) -> int:
        # ``MappingProxyType`` is unhashable, so hash the frozen labels as pairs.
        labels = () if self.labels is None else tuple(self.labels.items())
        legacy = (self.name, self.tag, self.oci_mediatypes, labels, self.attach_spec_label)
        if not self.extra_tags:
            return hash(legacy)
        return hash((*legacy, self.extra_tags))

    @property
    def needs_client(self) -> bool:
        return False

    def resolve_tag(self, hash_16: str) -> str:
        """Return the pushed reference for content-hash prefix ``hash_16``.

        An explicit ``tag`` always wins; otherwise the tag follows the same
        ``sha-<hash>`` convention as ``DockerTarget``.
        """
        return _resolve_image_tag(self.name, self.tag, hash_16)

    def _effective_extra_tags(self, primary_tag: str) -> tuple[str, ...]:
        """Return the extra tags that differ from the resolved ``primary_tag``."""
        return _filter_effective_extra_tags(self.name, self.extra_tags, primary_tag)

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return False

    def result_from_cache(self, *, hash: str, client: Any | None) -> Any:
        raise RuntimeError("RegistryTarget does not support local cache lookup")

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: BuildBackend,
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> PushedImage:
        """Publish the image and verify the digest Buildx reported for the push.

        ``extra_tags`` are forwarded as full ``{name}:{tag}`` references beside
        ``tag`` when at least one survives primary-tag filtering, so a single
        export publishes every reference; the option is omitted when nothing
        remains so a custom backend written before multi-tag pushes keeps
        working. ``containerspec.build.pushed`` is emitted before the digest is
        read back, so either the metadata read or the single-manifest index guard
        failing after the push still leaves an audit record of the references
        the registry received. Buildx publishes the names one after another at
        finalize time, so a failed or cancelled push can leave a subset of the
        tags updated; no rollback is attempted.
        """
        ensure_single_manifest_compatibility(backend, oci_mediatypes=self.oci_mediatypes)
        labels = _build_export_labels(
            self.labels,
            attach_spec_label=self.attach_spec_label,
            canonical_json=canonical_json,
        )
        effective_extra_tags = self._effective_extra_tags(tag)
        export_options: dict[str, Any] = {"push": True}
        if self.oci_mediatypes is not None:
            export_options["oci_mediatypes"] = self.oci_mediatypes
        if effective_extra_tags:
            # Omitted when empty so a custom backend written before multi-tag
            # exports keeps working on every default push.
            export_options["extra_tags"] = tuple(
                f"{self.name}:{extra_tag}" for extra_tag in effective_extra_tags
            )
        spec_hash = hash_canonical_json(canonical_json)[:16]
        meta_dir = tempfile.mkdtemp(prefix=_METADATA_FILE_PREFIX)
        meta_path = Path(meta_dir) / "metadata.json"
        primary_failed = False
        metadata_read_abandoned = False

        async def _read_metadata() -> _PushedImageMetadata:
            try:
                return await asyncio.to_thread(_read_pushed_image_metadata, meta_path)
            finally:
                if metadata_read_abandoned:
                    await remove_tree_async(meta_dir, event_prefix="containerspec.metadata")

        try:
            await backend.solve_and_export(
                dockerfile=dockerfile,
                tag=tag,
                output_type="image",
                output_path=None,
                labels=labels,
                pull=pull,
                context_path=context_path,
                metadata_file=str(meta_path),
                **export_options,
                **_invocation_options(
                    build_args=build_args,
                    platform=platform,
                    target_stage=target_stage,
                    no_cache=no_cache,
                    no_cache_filter=no_cache_filter,
                ),
            )
            # Emitted before the digest is read back so a post-push verification
            # failure keeps the audit trail of the references already published.
            logger.info(
                "containerspec.build.pushed",
                extra={
                    "hash": spec_hash,
                    "tag": redact_text(tag),
                    **extra_tag_log_fields(effective_extra_tags, repository=self.name),
                },
            )
            read_task = asyncio.create_task(_read_metadata())
            try:
                metadata = await asyncio.shield(read_task)
            except BaseException as exc:
                # A cancelled caller cannot stop the reader thread. Whichever side
                # finishes second removes the directory, so cleanup never races an
                # open metadata file (which Windows would refuse to unlink).
                metadata_read_abandoned = observe_abandoned_task(
                    read_task,
                    exc,
                    event="containerspec.metadata.read_failed",
                    extra={"path": str(meta_path)},
                )
                raise
            if self.oci_mediatypes is False and metadata.media_type is not None:
                _require_single_manifest_media_type(metadata.media_type)
            return PushedImage(
                tag=tag,
                digest=metadata.digest,
                digest_ref=f"{self.name}@{metadata.digest}",
                spec_hash=spec_hash,
                media_type=metadata.media_type,
            )
        except BaseException:
            primary_failed = True
            raise
        finally:
            # The builder's metadata is ephemeral verification material: remove it on
            # every path, but never mask the build's own failure with a cleanup one.
            # An abandoned reader owns deferred cleanup in its own finally block.
            if not metadata_read_abandoned:
                try:
                    await remove_tree_async(meta_dir, event_prefix="containerspec.metadata")
                except asyncio.CancelledError:
                    if not primary_failed:
                        raise


# Closed set of Firecracker rootfs conversion modes; runtime validation in
# ``FirecrackerRootfsTarget.__post_init__`` derives its allowlist directly from
# this alias so static and runtime contracts stay in sync.
type RootfsConverter = Literal["mke2fs", "oci2rootfs"]
_ROOTFS_CONVERTERS: Final[tuple[str, ...]] = get_args(RootfsConverter.__value__)


@dataclass(frozen=True)
class FirecrackerRootfsTarget:
    """Build a Firecracker rootfs ext4 image. No Docker daemon needed (mke2fs mode).

    converter:
        - "mke2fs" (default): uses host mke2fs -d, no Docker daemon needed, requires e2fsprogs
        - "oci2rootfs": uses oci2rootfs in a container, requires Docker daemon, no host e2fsprogs.
          Handles full OCI whiteout semantics. converter_image specifies the container image.
    """

    path: str
    size_mb: int = 1024
    converter: RootfsConverter = "mke2fs"
    converter_image: str = "oci2rootfs:latest"

    def __post_init__(self) -> None:
        if self.converter not in _ROOTFS_CONVERTERS:
            allowed = " or ".join(repr(mode) for mode in _ROOTFS_CONVERTERS)
            raise SpecValidationError(
                f"FirecrackerRootfsTarget converter must be {allowed}, got {self.converter!r}"
            )
        if type(self.size_mb) is not int or self.size_mb <= 0:
            raise SpecValidationError(
                f"FirecrackerRootfsTarget size_mb must be a positive integer, got {self.size_mb!r}"
            )
        validate_artifact_path(self.path, field="FirecrackerRootfsTarget path")
        validate_image_ref(self.converter_image, field="converter_image")

    @property
    def name(self) -> str:
        return "containerspec-rootfs"

    @property
    def needs_client(self) -> bool:
        return self.converter == "oci2rootfs"

    def _target_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {"size_mb": self.size_mb, "converter": self.converter}
        if self.converter == "oci2rootfs":
            params["converter_image"] = self.converter_image
        return params

    def lookup_cache(self, *, hash: str, client: Any | None) -> FirecrackerRootfs | None:
        if _sidecar_exists(self.path, hash, expected_params=self._target_params()):
            return FirecrackerRootfs(path=self.path, hash=hash, size_mb=self.size_mb, cached=True)
        return None

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return _sidecar_exists(self.path, hash, expected_params=self._target_params())

    def preflight_export(self) -> None:
        _require_publish_lock_support()
        if self.converter == "mke2fs":
            check_mke2fs()

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: BuildBackend,
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> FirecrackerRootfs:
        hash_16 = tag.split("sha-")[-1]
        invocation_options = _invocation_options(
            build_args=build_args,
            platform=platform,
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
        )

        async def produce(staged: Path) -> None:
            labels = {SPEC_LABEL: canonical_json}
            if self.converter == "oci2rootfs":
                oci_tar_path = staged.parent / f"{staged.name}.oci.tar"
                await backend.solve_and_export(
                    dockerfile=dockerfile,
                    tag=tag,
                    output_type="oci",
                    output_path=str(oci_tar_path),
                    labels=labels,
                    pull=pull,
                    context_path=context_path,
                    **invocation_options,
                )
                await convert_oci_to_rootfs(
                    oci_tar_path=str(oci_tar_path),
                    dest=str(staged),
                    size_mb=self.size_mb,
                    converter_image=self.converter_image,
                )
            else:
                from containerspec.backends import BuildahBackend

                check_mke2fs()
                # The filesystem tree needs its own directory so the ext4 image is
                # not packed into the image it is producing.
                rootfs_dir = staged.parent / "rootfs"
                rootfs_dir.mkdir()
                use_buildah_unshare = (
                    isinstance(backend, BuildahBackend) and backend.requires_unshare
                )
                primary_failed = False
                try:
                    await backend.solve_and_export(
                        dockerfile=dockerfile,
                        tag=tag,
                        output_type="local",
                        output_path=str(rootfs_dir),
                        labels=labels,
                        pull=pull,
                        context_path=context_path,
                        **invocation_options,
                    )
                    await create_ext4(
                        rootfs_dir=str(rootfs_dir),
                        dest=str(staged),
                        size_mb=self.size_mb,
                        buildah_unshare=use_buildah_unshare,
                    )
                except BaseException:
                    primary_failed = True
                    raise
                finally:
                    if use_buildah_unshare:
                        # The exported tree is owned by subordinate host IDs, so only
                        # a removal inside the Buildah user namespace can unlink it.
                        # This runs before _export_and_publish removes the staging
                        # directory from the host.
                        _, was_cancelled, cleanup_err = await run_cleanup_command(
                            [
                                "buildah",
                                "unshare",
                                "--",
                                "rm",
                                "-rf",
                                "--",
                                str(rootfs_dir),
                            ],
                            label="buildah.rootfs_cleanup",
                            timeout=_BUILDAH_ROOTFS_CLEANUP_TIMEOUT_SECONDS,
                        )
                        if not primary_failed:
                            if was_cancelled:
                                raise asyncio.CancelledError
                            if cleanup_err is not None:
                                raise cleanup_err

        await _export_and_publish(
            Path(self.path),
            hash_16=hash_16,
            canonical_json=canonical_json,
            produce=produce,
            target_params=self._target_params(),
        )
        return FirecrackerRootfs(path=self.path, hash=hash_16, size_mb=self.size_mb)

    def result_from_cache(self, *, hash: str, client: Any | None) -> FirecrackerRootfs:
        return FirecrackerRootfs(path=self.path, hash=hash, size_mb=self.size_mb, cached=True)


@dataclass(frozen=True)
class OciTarget:
    """Build an OCI tarball. No Docker daemon needed."""

    path: str

    def __post_init__(self) -> None:
        validate_artifact_path(self.path, field="OciTarget path")

    @property
    def name(self) -> str:
        return "containerspec-oci"

    @property
    def needs_client(self) -> bool:
        return False

    def lookup_cache(self, *, hash: str, client: Any | None) -> OciArtifact | None:
        if _sidecar_exists(self.path, hash):
            return OciArtifact(path=self.path, hash=hash, cached=True)
        return None

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return _sidecar_exists(self.path, hash)

    def preflight_export(self) -> None:
        _require_publish_lock_support()

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: BuildBackend,
        pull: bool,
        context_path: str = ".",
        build_args: Mapping[str, str] | None = None,
        platform: str | None = None,
        target_stage: str | None = None,
        no_cache: bool = False,
        no_cache_filter: Sequence[str] = (),
    ) -> OciArtifact:
        hash_16 = tag.split("sha-")[-1]
        invocation_options = _invocation_options(
            build_args=build_args,
            platform=platform,
            target_stage=target_stage,
            no_cache=no_cache,
            no_cache_filter=no_cache_filter,
        )

        async def produce(staged: Path) -> None:
            await backend.solve_and_export(
                dockerfile=dockerfile,
                tag=tag,
                output_type="oci",
                output_path=str(staged),
                labels={SPEC_LABEL: canonical_json},
                pull=pull,
                context_path=context_path,
                **invocation_options,
            )

        await _export_and_publish(
            Path(self.path),
            hash_16=hash_16,
            canonical_json=canonical_json,
            produce=produce,
        )
        return OciArtifact(path=self.path, hash=hash_16)

    def result_from_cache(self, *, hash: str, client: Any | None) -> OciArtifact:
        return OciArtifact(path=self.path, hash=hash, cached=True)
