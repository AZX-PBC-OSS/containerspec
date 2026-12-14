"""Shared infrastructure for the real Docker integration suite.

Availability gates and per-process digest pinning, the Docker and buildx CLI
seams, ephemeral private-registry provisioning with reclaim-on-failure, and the
OCI/ext4 archive readers the Docker modules assert against.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, NamedTuple, cast

import pytest

if TYPE_CHECKING:
    from containerspec import BuildBackend, BuildError, ImageSpec


_DOCKER_CHECK_TIMEOUT_SECONDS = 15
_BUILDAH_CHECK_TIMEOUT_SECONDS = 15
_E2E_DOCKERFILE_SYNTAX = "docker/dockerfile:1.7"
_DOCKER_IMAGE_INSPECT_TIMEOUT_SECONDS = 15
# A nondeterministic value written by a RUN layer. A cached layer replays the
# first build's value, so an equal marker across two builders proves the layer
# came from the exported cache instead of being rebuilt.
_CACHE_MARKER_COMMAND = "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/cache-marker"
_PIN_DIGEST_TIMEOUT_SECONDS = 30
_PIN_DIGEST_ATTEMPTS = 3
_SHA256_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}")
_RATE_LIMITED_REGISTRY_ERROR_RE = re.compile(
    r"\b429\b|too many requests|toomanyrequests", re.IGNORECASE
)
_TRANSIENT_REGISTRY_ERROR_RE = re.compile(
    r"(?:"
    r"\b(?:502|503|504)\b"
    r"|bad gateway"
    r"|service unavailable"
    r"|gateway timeout"
    r"|timed? ?out"
    r"|connection reset"
    r"|temporary failure"
    r"|unexpected eof"
    r")",
    re.IGNORECASE,
)
_PINNED_E2E_IMAGES: dict[str, str] = {}


def _repository_name(ref: str) -> str:
    """Name the repository a reference points at, dropping any tag or digest."""
    path, _, last = ref.partition("@")[0].rpartition("/")
    name = f"{path}/{last.rsplit(':', 1)[0]}" if path else last.rsplit(":", 1)[0]
    # The daemon records Docker Hub images under their familiar ``python`` name.
    return name.removeprefix("docker.io/").removeprefix("library/")


def _local_manifest_digest(ref: str) -> str | None:
    """Return the manifest digest the local daemon already records for ``ref``.

    A pulled tag records the digest it resolved in ``RepoDigests``, so the
    common warm-image case needs no registry round trip and anonymous registry
    rate limits cannot fail the suite. Locally built images record no repository
    digest, and unknown references have no image at all; both return ``None`` so
    the caller can ask the registry instead.
    """
    try:
        result = subprocess.run(  # noqa: S603
            ["docker", "image", "inspect", ref, "--format", "{{json .RepoDigests}}"],  # noqa: S607
            capture_output=True,
            timeout=_DOCKER_IMAGE_INSPECT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None

    raw = result.stdout.decode(errors="replace").strip()
    if not raw:
        return None
    try:
        repo_digests = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(repo_digests, list):
        return None

    wanted = _repository_name(ref)
    for entry in repo_digests:
        if not isinstance(entry, str):
            continue
        repository, _, digest = entry.partition("@")
        if _repository_name(repository) == wanted and _SHA256_DIGEST_RE.fullmatch(digest):
            return digest
    return None


def _registry_manifest_digest(ref: str) -> str:
    """Resolve an unpinned reference's manifest digest through the registry.

    Retries genuine transient registry/network failures. Anonymous registry
    rate limits are not transient within a test run, so they fail immediately
    with the remediation instead of sleeping through retries that cannot help.
    """
    cmd = [
        "docker",
        "buildx",
        "imagetools",
        "inspect",
        ref,
        "--format",
        "{{json .Manifest.Digest}}",
    ]
    last_error = ""
    for attempt in range(1, _PIN_DIGEST_ATTEMPTS + 1):
        try:
            result = subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                timeout=_PIN_DIGEST_TIMEOUT_SECONDS,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            last_error = f"timed out after {_PIN_DIGEST_TIMEOUT_SECONDS}s: {exc}"
            if attempt < _PIN_DIGEST_ATTEMPTS:
                time.sleep(attempt)
                continue
            pytest.fail(
                f"Could not resolve manifest digest for {ref!r} after "
                f"{_PIN_DIGEST_ATTEMPTS} attempts: {last_error}"
            )
        except OSError as exc:
            pytest.fail(f"`docker buildx imagetools inspect` could not run for {ref!r}: {exc}")

        if result.returncode == 0:
            raw_stdout = result.stdout.decode(errors="replace").strip()
            try:
                digest = json.loads(raw_stdout)
            except json.JSONDecodeError as exc:
                pytest.fail(
                    f"`docker buildx imagetools inspect {ref}` returned invalid JSON "
                    f"{raw_stdout!r}: {exc}"
                )
            if not isinstance(digest, str) or not _SHA256_DIGEST_RE.fullmatch(digest):
                pytest.fail(
                    f"`docker buildx imagetools inspect {ref}` returned invalid digest {digest!r}"
                )
            return digest

        detail = result.stderr.decode(errors="replace").strip()
        last_error = f"exited {result.returncode}: {detail}"
        if _RATE_LIMITED_REGISTRY_ERROR_RE.search(detail):
            pytest.fail(
                f"`docker buildx imagetools inspect {ref}` was rate limited by the registry: "
                f"{detail}\nPull {ref!r} while authenticated (`docker login`) or raise the "
                "registry's rate limit, then rerun."
            )
        if attempt < _PIN_DIGEST_ATTEMPTS and _TRANSIENT_REGISTRY_ERROR_RE.search(detail):
            time.sleep(attempt)
            continue
        pytest.fail(
            f"`docker buildx imagetools inspect {ref}` failed "
            f"(attempt {attempt}/{_PIN_DIGEST_ATTEMPTS}): {last_error}"
        )

    pytest.fail(f"Could not resolve manifest digest for {ref!r}: {last_error}")


def _pin_e2e_image(ref: str) -> str:
    """Resolve and cache a digest-pinned image ref once per pytest process.

    Pinning each E2E base image and BuildKit syntax frontend by manifest-list
    digest lets containerspec omit ``--pull`` and lets BuildKit serve repeated
    builds from local content-addressed cache without per-build registry
    ``HEAD`` requests. Digests the daemon already holds are used directly, so a
    warm image store needs no registry access at all.
    """
    if "@" in ref:
        return ref
    cached = _PINNED_E2E_IMAGES.get(ref)
    if cached is not None:
        return cached

    digest = _local_manifest_digest(ref) or _registry_manifest_digest(ref)
    pinned = f"{ref}@{digest}"
    _PINNED_E2E_IMAGES[ref] = pinned
    return pinned


def _pin_e2e_syntax() -> str:
    """Resolve and cache the digest-pinned BuildKit Dockerfile syntax frontend."""
    return _pin_e2e_image(_E2E_DOCKERFILE_SYNTAX)


def _ensure_docker_available() -> None:
    """Skip when the suite is not opted in; fail when it is but Docker is unusable."""
    if os.environ.get("CONTAINERSPEC_E2E") != "1":
        pytest.skip("set CONTAINERSPEC_E2E=1 to run integration tests")
    try:
        result = subprocess.run(
            ["docker", "info"],  # noqa: S607
            capture_output=True,
            timeout=_DOCKER_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"CONTAINERSPEC_E2E=1 but `docker info` could not run: {exc}")
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"CONTAINERSPEC_E2E=1 but `docker info` exited {result.returncode}: {detail}")


def _xdist_worker_count(config: pytest.Config) -> int:
    """Return the active xdist worker count for ``config``, or ``1`` when serial."""
    worker_input = getattr(config, "workerinput", None)
    if isinstance(worker_input, Mapping):
        worker_count = worker_input.get("workercount")
        if isinstance(worker_count, int) and not isinstance(worker_count, bool):
            return worker_count
    return 1


def _ensure_buildah_available(*, worker_count: int = 1) -> None:
    """Skip when Buildah E2E is not opted in; fail closed on parallel workers or missing Buildah."""
    if os.environ.get("CONTAINERSPEC_BUILDAH_E2E") != "1":
        pytest.skip("Set CONTAINERSPEC_BUILDAH_E2E=1 to run Buildah integration tests")
    if worker_count > 1:
        pytest.fail(
            f"CONTAINERSPEC_BUILDAH_E2E=1 requires serial execution (`-n 0` or `-n 1`), "
            f"not {worker_count} xdist workers, because Buildah tests inspect global Buildah "
            "inventories"
        )
    if shutil.which("buildah") is None:
        pytest.fail("CONTAINERSPEC_BUILDAH_E2E=1 but `buildah` is not on PATH")
    try:
        result = subprocess.run(
            ["buildah", "--version"],  # noqa: S607
            capture_output=True,
            timeout=_BUILDAH_CHECK_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"CONTAINERSPEC_BUILDAH_E2E=1 but `buildah --version` could not run: {exc}")
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(
            f"CONTAINERSPEC_BUILDAH_E2E=1 but `buildah --version` exited {result.returncode}: {detail}"
        )


def _docker_run(
    tag: str, *cmd: str, timeout: int = 60, user: str | None = None
) -> subprocess.CompletedProcess[bytes]:
    user_args = ["--user", user] if user is not None else []
    return subprocess.run(  # noqa: S603
        ["docker", "run", "--rm", *user_args, tag, *cmd],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _docker_run_with_entrypoint(
    tag: str, entrypoint: str, *cmd: str, timeout: int = 60
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(  # noqa: S603
        ["docker", "run", "--rm", "--entrypoint", entrypoint, tag, *cmd],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _docker_inspect(tag: str, *, timeout: int = 30) -> list[dict[str, object]]:
    result = subprocess.run(  # noqa: S603
        ["docker", "inspect", tag],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()
    return json.loads(result.stdout.decode())


def _docker_image_exists(tag: str, *, timeout: int = 30) -> bool:
    """Whether the daemon holds an image under ``tag``."""
    result = _docker("image", "inspect", tag, timeout=timeout)
    if result.returncode == 0:
        return True
    detail = result.stderr.decode(errors="replace").strip()
    if "No such image" in detail or "No such object" in detail:
        return False
    pytest.fail(f"`docker image inspect {tag}` failed: {detail}")


def _local_image_id(ref: str) -> str:
    """Return the daemon image ID a local reference currently resolves to."""
    (inspected,) = _docker_inspect(ref)
    return cast("str", inspected["Id"])


def _local_image_labels(ref: str) -> dict[str, str]:
    """Return the labels recorded on a local image, including inherited parent labels."""
    (inspected,) = _docker_inspect(ref)
    config = cast("dict[str, object]", inspected["Config"])
    labels = cast("dict[str, object]", config["Labels"] or {})
    return {str(key): str(value) for key, value in labels.items()}


def _buildx_build_rendered_dockerfile(
    *,
    context: Path,
    dockerfile: Path,
    tag: str,
    builder: str | None = None,
    target: str | None = None,
    cache_from: Path | None = None,
    cache_to: Path | None = None,
    build_args: Mapping[str, str] | None = None,
    progress: str | None = None,
    timeout: int = 300,
) -> subprocess.CompletedProcess[bytes]:
    """Build a rendered Dockerfile against ``context`` with the real BuildKit CLI.

    ``target`` selects one stage of a multi-target file, so each sibling target
    is built from the same Dockerfile the way a team ships it. ``cache_from`` and
    ``cache_to`` export or import a Buildx ``type=local`` cache directory, which
    is how a build shares layers with another isolated builder. ``build_args``
    forwards ``--build-arg`` values and ``progress`` selects the Buildx progress
    mode, whose plain text output names each step's cache outcome.
    """
    cmd = ["docker", "buildx", "build"]
    selected_builder = builder or os.environ.get("BUILDX_BUILDER")
    if selected_builder:
        cmd.extend(["--builder", selected_builder])
    cmd.extend(["--load", "--tag", tag])
    if target is not None:
        cmd.extend(["--target", target])
    if progress is not None:
        cmd.extend(["--progress", progress])
    if cache_from is not None:
        cmd.extend(["--cache-from", f"type=local,src={cache_from}"])
    if cache_to is not None:
        cmd.extend(["--cache-to", f"type=local,dest={cache_to},mode=max"])
    for name, value in (build_args or {}).items():
        cmd.extend(["--build-arg", f"{name}={value}"])
    cmd.extend(["--file", str(dockerfile), str(context)])
    return subprocess.run(  # noqa: S603  # fixed argv list, never a shell string
        cmd, capture_output=True, timeout=timeout, check=False
    )


def _native_docker_platform() -> str:
    """Return the daemon's own platform in OCI ``os/arch`` spelling."""
    result = subprocess.run(
        ["docker", "version", "--format", "{{.Server.Os}}/{{.Server.Arch}}"],  # noqa: S607
        capture_output=True,
        timeout=_DOCKER_CHECK_TIMEOUT_SECONDS,
        check=False,
    )
    assert result.returncode == 0, result.stderr.decode()
    return result.stdout.decode().strip()


def _debugfs_cat(rootfs_path: Path, container_path: str) -> bytes:
    cat_result = subprocess.run(  # noqa: S603
        [_find_debugfs(), "-R", f"cat {container_path}", str(rootfs_path)],
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert cat_result.returncode == 0, cat_result.stderr.decode(errors="replace")
    return cat_result.stdout


def _debugfs_stat(rootfs_path: Path, container_path: str) -> tuple[int, int, int]:
    """Return ``(uid, gid, mode)`` recorded for ``container_path`` inside the ext4 image."""
    stat_result = subprocess.run(  # noqa: S603
        [_find_debugfs(), "-R", f"stat {container_path}", str(rootfs_path)],
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert stat_result.returncode == 0, stat_result.stderr.decode(errors="replace")
    text = stat_result.stdout.decode(errors="replace")
    mode_match = re.search(r"\bMode:\s*([0-7]+)", text)
    owner_match = re.search(r"\bUser:\s*(\d+)\s+Group:\s*(\d+)", text)
    assert mode_match is not None, text
    assert owner_match is not None, text
    return (
        int(owner_match.group(1)),
        int(owner_match.group(2)),
        int(mode_match.group(1), 8) & 0o7777,
    )


def _unlink_if_present(path: str | None) -> None:
    if path is not None:
        Path(path).unlink(missing_ok=True)


def _docker_rmi(tag: str) -> None:
    subprocess.run(  # noqa: S603
        ["docker", "rmi", "-f", tag],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


class _FailOnRebuildBackend:
    """Backend double that fails immediately if a warm cache triggers a rebuild."""

    def __init__(self, *, supports_buildkit: bool = True) -> None:
        self._supports_buildkit = supports_buildkit

    @property
    def supports_buildkit(self) -> bool:
        return self._supports_buildkit

    async def solve_and_export(self, **kwargs: object) -> None:
        pytest.fail(f"Expected cache hit, but solve_and_export was invoked with {kwargs!r}")


def _default_buildkit_backend() -> BuildBackend:
    from containerspec import BuildKitBackend

    return BuildKitBackend(builder=os.environ.get("BUILDX_BUILDER") or None)


@contextlib.contextmanager
def _temporary_buildx_container_builder(
    *, network: str | None = None, config_path: Path | None = None
) -> Iterator[str]:
    """Create and bootstrap an isolated ``docker-container`` buildx builder.

    ``network`` attaches the builder container to a private bridge network so it
    can reach services there by name, and ``config_path`` installs a buildkitd
    configuration file, which is how a plain-HTTP registry is declared.
    """
    name = f"containerspec-e2e-{uuid.uuid4().hex[:8]}"
    command = ["buildx", "create", "--driver", "docker-container", "--bootstrap", "--name", name]
    if network is not None:
        command.extend(["--driver-opt", f"network={network}"])
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    unreclaimed: list[str] = []
    try:
        _require_docker_ok(_docker(*command, timeout=120), action="`docker buildx create`")
        yield name
    finally:
        _reclaim_builder(unreclaimed, name)
        _report_reclaim_failures(unreclaimed, context="the ephemeral buildx builder")


def _make_backend(backend_name: str) -> BuildBackend:
    from containerspec import DockerBackend

    if backend_name == "buildkit":
        return _default_buildkit_backend()
    if backend_name == "docker":
        return DockerBackend()
    raise ValueError(f"Unknown backend_name: {backend_name!r}")


def _e2e_syntax_for_backend(backend_name: str) -> str | None:
    if backend_name == "buildkit":
        return _pin_e2e_syntax()
    if backend_name == "docker":
        return None
    raise ValueError(f"Unknown backend_name: {backend_name!r}")


async def _build_failing(spec: ImageSpec, tag: str) -> BuildError:
    """Build ``spec`` through BuildKit expecting ``BuildError``, removing its Dockerfile."""
    from containerspec import BuildError

    saved_path: str | None = None
    try:
        with pytest.raises(BuildError) as exc_info:
            await spec.build(tag, backend=_default_buildkit_backend(), syntax=_pin_e2e_syntax())
        saved_path = exc_info.value.dockerfile_path
        return exc_info.value
    finally:
        _unlink_if_present(saved_path)


def _normalize_tar_path(name: str) -> str:
    return PurePosixPath(name).as_posix().lstrip("/")


def _read_file_from_oci_tar(oci_path: Path, container_path: str) -> bytes | None:
    """Extract a file's bytes from an OCI image layout tarball's layer tars."""
    target = _normalize_tar_path(container_path)
    with tarfile.open(oci_path, "r:*") as outer:
        members = {_normalize_tar_path(m.name): m for m in outer.getmembers() if m.isfile()}

        def _read_blob(rel_path: str) -> bytes:
            member = members.get(rel_path)
            if member is None:
                pytest.fail(f"OCI tarball {oci_path} missing expected entry {rel_path!r}")
            extracted = outer.extractfile(member)
            if extracted is None:
                pytest.fail(f"OCI tarball {oci_path} entry {rel_path!r} is not readable")
            with extracted:
                return extracted.read()

        index = json.loads(_read_blob("index.json"))
        pending: list[dict[str, object]] = list(index.get("manifests", []))
        seen_digests: set[str] = set()

        while pending:
            desc = pending.pop(0)
            annotations = desc.get("annotations")
            if (
                isinstance(annotations, dict)
                and annotations.get("vnd.docker.reference.type") == "attestation-manifest"
            ):
                continue
            digest = desc.get("digest")
            if not isinstance(digest, str) or ":" not in digest or digest in seen_digests:
                continue
            seen_digests.add(digest)
            algo, hex_digest = digest.split(":", 1)
            doc = json.loads(_read_blob(f"blobs/{algo}/{hex_digest}"))

            if isinstance(doc.get("manifests"), list):
                pending.extend(m for m in doc["manifests"] if isinstance(m, dict))
                continue

            layers = doc.get("layers")
            if not isinstance(layers, list):
                continue
            for layer in reversed(layers):
                if not isinstance(layer, dict):
                    continue
                media_type = str(layer.get("mediaType", ""))
                if "tar" not in media_type:
                    continue
                layer_digest = layer.get("digest")
                if not isinstance(layer_digest, str) or ":" not in layer_digest:
                    continue
                layer_algo, layer_hex = layer_digest.split(":", 1)
                layer_bytes = _read_blob(f"blobs/{layer_algo}/{layer_hex}")
                with tarfile.open(fileobj=io.BytesIO(layer_bytes), mode="r:*") as layer_tar:
                    for entry in layer_tar.getmembers():
                        if entry.isfile() and _normalize_tar_path(entry.name) == target:
                            file_obj = layer_tar.extractfile(entry)
                            if file_obj is not None:
                                with file_obj:
                                    return file_obj.read()
    return None


def _find_debugfs() -> str:
    debugfs = shutil.which("debugfs")
    if debugfs is not None:
        return debugfs
    mke2fs = shutil.which("mke2fs")
    if mke2fs is not None:
        sibling = Path(mke2fs).with_name("debugfs")
        if sibling.is_file():
            return str(sibling)
    pytest.fail("debugfs not found on PATH (install e2fsprogs)")


_REGISTRY_IMAGE = "registry:2"
_REGISTRY_PORT = 5000
_REGISTRY_NETWORK_ALIAS = "registry"
_REGISTRY_READY_TIMEOUT_SECONDS = 60
_DOCKER_V2_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
_DOCKER_MANIFEST_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
_OCI_IMAGE_INDEX = "application/vnd.oci.image.index.v1+json"
_MANIFEST_ACCEPT = (
    _OCI_IMAGE_INDEX,
    "application/vnd.oci.image.manifest.v1+json",
    _DOCKER_V2_MANIFEST,
    _DOCKER_MANIFEST_LIST,
)


class _ManifestResponse(NamedTuple):
    """The manifest a registry served, with its content type and digest header."""

    content_type: str
    body: bytes
    digest: str


@dataclass(frozen=True)
class _EphemeralRegistry:
    """A private ``registry:2`` plus the builder reference and HTTP inspection API.

    The builder reaches the registry by its in-network alias, while inspection
    talks to the registry's ephemeral loopback port. Every pushed reference is
    built from ``registry_ref``, so the API paths are derived from it rather
    than from a hardcoded host or port.
    """

    host_port: int
    builder: str
    registry_ref: str

    def image_ref(self, repository: str) -> str:
        """Return the untagged push reference for ``repository``."""
        return f"{self.registry_ref}/{repository}"

    def manifest(self, image_ref: str) -> _ManifestResponse:
        """Fetch the manifest document the registry serves for ``image_ref``."""
        repository, tag = self._split_reference(image_ref)
        return self._manifest_response(repository, tag)

    def manifest_by_digest(self, image_ref: str, digest: str) -> _ManifestResponse:
        """Fetch the manifest stored under ``digest`` in ``image_ref``'s repository."""
        return self._manifest_response(self._split_reference(image_ref)[0], digest)

    def blob(self, image_ref: str, digest: str) -> bytes:
        """Fetch one blob of the pushed repository by digest."""
        repository = self._split_reference(image_ref)[0]
        _content_type, body, _digest = self._get(f"/v2/{repository}/blobs/{digest}")
        return body

    def _manifest_response(self, repository: str, reference: str) -> _ManifestResponse:
        content_type, body, digest = self._get(
            f"/v2/{repository}/manifests/{reference}", accept=_MANIFEST_ACCEPT
        )
        return _ManifestResponse(content_type=content_type, body=body, digest=digest)

    def _split_reference(self, image_ref: str) -> tuple[str, str]:
        prefix = f"{self.registry_ref}/"
        assert image_ref.startswith(prefix), f"{image_ref!r} is not in {self.registry_ref}"
        repository, separator, tag = image_ref[len(prefix) :].rpartition(":")
        assert separator, f"{image_ref!r} is not a tagged reference"
        return repository, tag

    def _get(self, path: str, *, accept: Sequence[str] = ()) -> tuple[str, bytes, str]:
        """Return ``(content type, body, digest header)`` for a registry API path."""
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.host_port}{path}",
            headers={"Accept": ", ".join(accept)} if accept else {},
        )
        try:
            # The URL is a fixed loopback address on the plain HTTP scheme.
            with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310
                return (
                    response.headers.get_content_type(),
                    response.read(),
                    response.headers.get("Docker-Content-Digest", ""),
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace").strip()
            exc.close()
            pytest.fail(f"registry {path} returned HTTP {exc.code}: {detail}")


def _docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[bytes]:
    """Run a ``docker`` command and return its completed process."""
    return subprocess.run(  # noqa: S603
        ["docker", *args],  # noqa: S607
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _require_docker_ok(result: subprocess.CompletedProcess[bytes], *, action: str) -> None:
    """Fail the test with the daemon's own message when ``action`` failed."""
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"{action} exited {result.returncode}: {detail}")


def _run_reclaim_command(
    failures: list[str], command: Sequence[str]
) -> subprocess.CompletedProcess[bytes] | None:
    """Run one inventory or removal command, recording every way it can fail."""
    rendered = f"`docker {' '.join(command)}`"
    try:
        result = _docker(*command)
    except (OSError, subprocess.TimeoutExpired) as exc:
        failures.append(f"{rendered} could not complete: {exc}")
        return None
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        failures.append(f"{rendered} exited {result.returncode}: {detail}")
        return None
    return result


def _remove_and_record_failure(failures: list[str], remove: Sequence[str]) -> None:
    """Run a reclaim command, recording the daemon's own diagnostic when it fails."""
    _run_reclaim_command(failures, remove)


def _reclaim_network(failures: list[str], network: str) -> None:
    """Remove the private bridge network, leaving nothing behind when it is already gone."""
    command = ("network", "ls", "--quiet", "--filter", f"name=^{network}$")
    listed = _run_reclaim_command(failures, command)
    if listed is not None and listed.stdout.strip():
        _remove_and_record_failure(failures, ("network", "rm", network))


def _reclaim_container(failures: list[str], container: str) -> None:
    """Force-remove the registry container, leaving nothing behind when it is already gone."""
    command = ("ps", "--all", "--quiet", "--filter", f"name=^{container}$")
    listed = _run_reclaim_command(failures, command)
    if listed is not None and listed.stdout.strip():
        _remove_and_record_failure(failures, ("rm", "--force", container))


def _reclaim_builder(failures: list[str], name: str) -> None:
    """Remove the isolated buildx builder, leaving nothing behind when it is already gone."""
    listed = _run_reclaim_command(failures, ("buildx", "ls", "--format", "{{.Name}}"))
    if listed is not None and name in listed.stdout.decode(errors="replace").splitlines():
        _remove_and_record_failure(failures, ("buildx", "rm", "--force", name))


def _report_reclaim_failures(failures: Sequence[str], *, context: str) -> None:
    """Fail on resources that could not be reclaimed after a test.

    A failure the test already raised stays the reported one: the reclaim
    problems are attached to it as a note instead of replacing it.
    """
    if not failures:
        return
    message = f"Could not remove {context}: " + "; ".join(failures)
    in_flight = sys.exception()
    if in_flight is None:
        pytest.fail(message)
    else:
        in_flight.add_note(message)


def _published_host_port(port_output: bytes) -> int:
    """Return the host port Docker published for the registry's container port."""
    lines = port_output.decode().splitlines()
    if not lines:
        pytest.fail("`docker port` published no host port for the registry")
    _host, separator, port = lines[0].strip().rpartition(":")
    if not separator or not port.isdigit():
        pytest.fail(f"unexpected `docker port` output for the registry: {lines[0]!r}")
    return int(port)


def _wait_for_registry(host_port: int) -> None:
    """Block until the registry answers its API version probe, or fail on the deadline."""
    deadline = time.monotonic() + _REGISTRY_READY_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        try:
            # The URL is a fixed loopback address on the plain HTTP scheme.
            with urllib.request.urlopen(f"http://127.0.0.1:{host_port}/v2/", timeout=5) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.2)
    pytest.fail(f"registry on 127.0.0.1:{host_port} did not become ready")


@contextlib.contextmanager
def _provisioned_registry(tmp_path: Path) -> Iterator[_EphemeralRegistry]:
    """Provision a private registry and a network-attached buildx builder for a test scope.

    Every resource gets a per-run name and is registered with the ``ExitStack``
    before the command that creates it, so a failure at any point still reclaims
    it, in reverse creation order. Reclaim failures are raised once the body has
    unwound, so a teardown that leaves a resource behind cannot pass for success.
    """
    suffix = uuid.uuid4().hex[:8]
    network = f"containerspec-e2e-registry-{suffix}"
    container = f"containerspec-e2e-registry-{suffix}"
    registry_ref = f"{_REGISTRY_NETWORK_ALIAS}:{_REGISTRY_PORT}"
    unreclaimed: list[str] = []
    try:
        with contextlib.ExitStack() as stack:
            # Record acquisition intent before the CLI call: a daemon may create the
            # network even when the client reports a failure or times out.
            stack.callback(_reclaim_network, unreclaimed, network)
            _require_docker_ok(
                _docker("network", "create", network), action="`docker network create`"
            )
            registry_image = _pin_e2e_image(_REGISTRY_IMAGE)
            # The network callback was registered first, so the container is removed first.
            stack.callback(_reclaim_container, unreclaimed, container)
            _require_docker_ok(
                _docker(
                    "run",
                    "--detach",
                    "--name",
                    container,
                    "--network",
                    network,
                    "--network-alias",
                    _REGISTRY_NETWORK_ALIAS,
                    "--publish",
                    f"127.0.0.1::{_REGISTRY_PORT}",
                    registry_image,
                    timeout=180,
                ),
                action=f"`docker run {registry_image}`",
            )
            published = _docker("port", container, f"{_REGISTRY_PORT}/tcp", timeout=30)
            _require_docker_ok(published, action="`docker port`")
            host_port = _published_host_port(published.stdout)
            _wait_for_registry(host_port)
            # A plain-HTTP registry is a buildkitd configuration concern; without
            # this rule the builder would require TLS on the registry's port.
            buildkitd_config = tmp_path / "buildkitd.toml"

            def _reclaim_buildkitd_config() -> None:
                try:
                    buildkitd_config.unlink(missing_ok=True)
                except OSError as exc:
                    unreclaimed.append(f"could not remove {buildkitd_config}: {exc}")

            stack.callback(_reclaim_buildkitd_config)
            buildkitd_config.write_text(
                f'[registry."{registry_ref}"]\n  http = true\n', encoding="utf-8"
            )
            builder = stack.enter_context(
                _temporary_buildx_container_builder(network=network, config_path=buildkitd_config)
            )
            yield _EphemeralRegistry(
                host_port=host_port, builder=builder, registry_ref=registry_ref
            )
    finally:
        _report_reclaim_failures(unreclaimed, context="the ephemeral registry")
