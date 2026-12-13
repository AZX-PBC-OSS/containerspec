"""Real integration tests.

- ``CONTAINERSPEC_E2E=1`` exercises real Docker builds (``BuildKitBackend`` via
  ``docker buildx`` and ``DockerBackend`` via ``docker-py``) for images,
  Firecracker ext4 rootfs, and OCI tarballs.
- ``CONTAINERSPEC_BUILDAH_E2E=1`` exercises real daemonless ``BuildahBackend``
  builds (``TestBuildahIntegration``) for OCI tarballs and Firecracker ext4
  rootfs images without requiring a Docker daemon.

Image builds are not mocked — they verify the real build pipelines end-to-end.
Docker OCI and rootfs tests pin ``BuildKitBackend`` so they exercise the buildx
exporters even on hosts where Buildah is also installed.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import json
import logging
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, ClassVar, NamedTuple, cast

import pytest

from tests.conftest import assert_no_secret_in_logs, export_staging_dirs, log_records

if TYPE_CHECKING:
    from containerspec import BuildBackend, BuildError, BuiltImage, DockerfileSpec, ImageSpec
    from containerspec.distros import DistroName

pytestmark = pytest.mark.e2e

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


def _ensure_buildah_available() -> None:
    """Skip when Buildah E2E is not opted in; fail closed when it is but Buildah is unusable."""
    if os.environ.get("CONTAINERSPEC_BUILDAH_E2E") != "1":
        pytest.skip("Set CONTAINERSPEC_BUILDAH_E2E=1 to run Buildah integration tests")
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


@pytest.fixture(autouse=True)
def _require_docker() -> None:
    """Gate every test in this module on the shared Docker availability check."""
    _ensure_docker_available()


@pytest.fixture
def docker_tag_factory() -> Iterator[Callable[[str], str]]:
    """Generate unique per-test image repository prefixes and remove built tags on teardown."""
    created_prefixes: list[str] = []

    def _make(prefix: str) -> str:
        name = f"{prefix}-{uuid.uuid4().hex[:8]}"
        created_prefixes.append(name)
        return name

    try:
        yield _make
    finally:
        for name in created_prefixes:
            listed = subprocess.run(  # noqa: S603
                ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", name],  # noqa: S607
                capture_output=True,
                timeout=30,
                check=False,
            )
            if listed.returncode == 0:
                for line in listed.stdout.decode(errors="replace").splitlines():
                    tag = line.strip()
                    if tag and tag != "<none>:<none>":
                        _docker_rmi(tag)


def _buildah_rmi(tag: str) -> None:
    subprocess.run(  # noqa: S603
        ["buildah", "rmi", "-f", tag],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


def _list_buildah_temp_images() -> set[str]:
    result = subprocess.run(
        ["buildah", "images", "--format", "{{.Name}}:{{.Tag}}"],  # noqa: S607
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah images` exited {result.returncode}: {detail}")
    return {
        line.strip()
        for line in result.stdout.decode(errors="replace").splitlines()
        if "containerspec-build:" in line
    }


def _buildah_container_names() -> set[str]:
    result = subprocess.run(
        ["buildah", "containers", "--format", "{{.ContainerName}}"],  # noqa: S607
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah containers` exited {result.returncode}: {detail}")
    return {
        line.strip() for line in result.stdout.decode(errors="replace").splitlines() if line.strip()
    }


def _buildah_cleanup_container(name: str) -> None:
    subprocess.run(  # noqa: S603
        ["buildah", "umount", name],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )
    subprocess.run(  # noqa: S603
        ["buildah", "rm", name],  # noqa: S607
        capture_output=True,
        check=False,
        timeout=30,
    )


def _buildah_mount_entries() -> set[str]:
    """Return Buildah's mounted-container entries, entering a user namespace when rootless."""
    cmd = ["buildah", "mount"]
    if os.geteuid() != 0:
        cmd = ["buildah", "unshare", "--", *cmd]
    result = subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip()
        pytest.fail(f"`buildah mount` exited {result.returncode}: {detail}")
    return {
        line.strip() for line in result.stdout.decode(errors="replace").splitlines() if line.strip()
    }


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
    timeout: int = 300,
) -> subprocess.CompletedProcess[bytes]:
    """Build a rendered Dockerfile against ``context`` with the real BuildKit CLI.

    ``target`` selects one stage of a multi-target file, so each sibling target
    is built from the same Dockerfile the way a team ships it. ``cache_from`` and
    ``cache_to`` export or import a Buildx ``type=local`` cache directory, which
    is how a build shares layers with another isolated builder.
    """
    cmd = ["docker", "buildx", "build"]
    selected_builder = builder or os.environ.get("BUILDX_BUILDER")
    if selected_builder:
        cmd.extend(["--builder", selected_builder])
    cmd.extend(["--load", "--tag", tag])
    if target is not None:
        cmd.extend(["--target", target])
    if cache_from is not None:
        cmd.extend(["--cache-from", f"type=local,src={cache_from}"])
    if cache_to is not None:
        cmd.extend(["--cache-to", f"type=local,dest={cache_to},mode=max"])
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


def _native_buildah_platform() -> str:
    """Return the host platform in the ``os/arch`` spelling Buildah accepts."""
    machine = platform.machine().lower()
    architecture = {"x86_64": "amd64", "aarch64": "arm64", "armv7l": "arm/v7"}.get(machine, machine)
    return f"linux/{architecture}"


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


def _write_minimal_wheel(
    directory: Path,
    *,
    distribution: str,
    version: str,
    module: str,
    requires_dist: Sequence[str] = (),
) -> Path:
    """Write a minimal pure-Python wheel with stdlib ``zipfile``.

    Building the wheel on the host lets the container install run through pip's
    and uv's real local-wheel path without network access or a build backend.
    """
    dist_info = f"{distribution}-{version}.dist-info"
    wheel_path = directory / f"{distribution}-{version}-py3-none-any.whl"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {distribution.replace('_', '-')}",
        f"Version: {version}",
        "Summary: containerspec local wheel install fixture",
        *(f"Requires-Dist: {req}" for req in requires_dist),
    ]
    metadata = "\n".join(metadata_lines) + "\n"
    wheel_metadata = (
        "Wheel-Version: 1.0\n"
        "Generator: containerspec-tests\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    # Hash and size fields may be empty in RECORD; pip and uv accept an
    # unhashed RECORD for a wheel installed from a local file.
    record = "\n".join(
        (
            f"{module}.py,,",
            f"{dist_info}/METADATA,,",
            f"{dist_info}/WHEEL,,",
            f"{dist_info}/RECORD,,",
        )
    )
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(f"{module}.py", f'__version__ = "{version}"\n')
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", wheel_metadata)
        archive.writestr(f"{dist_info}/RECORD", f"{record}\n")
    return wheel_path


_REGISTRY_IMAGE = "registry:2"
_REGISTRY_PORT = 5000
_REGISTRY_NETWORK_ALIAS = "registry"
_REGISTRY_READY_TIMEOUT_SECONDS = 60
_DOCKER_V2_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
_OCI_IMAGE_INDEX = "application/vnd.oci.image.index.v1+json"
_MANIFEST_ACCEPT = (
    _OCI_IMAGE_INDEX,
    "application/vnd.oci.image.manifest.v1+json",
    _DOCKER_V2_MANIFEST,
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
    """Provision a private registry and a network-attached buildx builder for one push test.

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


@pytest.fixture
def ephemeral_registry(tmp_path: Path) -> Iterator[_EphemeralRegistry]:
    """Provide a private registry and a network-attached builder for one registry push test."""
    with _provisioned_registry(tmp_path) as registry:
        yield registry


def _json_object(payload: bytes, *, context: str) -> dict[str, object]:
    """Parse a JSON object from a registry response, naming it when it is not one."""
    document = json.loads(payload)
    assert isinstance(document, dict), f"{context} is not a JSON object"
    return cast("dict[str, object]", document)


def _descriptor_digest(descriptor: dict[str, object], *, context: str) -> str:
    """Return the digest a manifest descriptor points at."""
    digest = descriptor.get("digest")
    assert isinstance(digest, str), f"{context} has no string digest"
    return digest


def _image_config_labels(
    registry: _EphemeralRegistry, image_ref: str, image_manifest: dict[str, object]
) -> dict[str, object]:
    """Return the labels baked into a pushed image's config blob."""
    config_descriptor = image_manifest.get("config")
    assert isinstance(config_descriptor, dict), "image manifest has no config descriptor"
    config_digest = _descriptor_digest(
        cast("dict[str, object]", config_descriptor), context="config descriptor"
    )
    image_config = _json_object(
        registry.blob(image_ref, config_digest), context=f"image config {config_digest}"
    )
    config = image_config.get("config")
    assert isinstance(config, dict), "image config has no config object"
    labels = cast("dict[str, object]", config).get("Labels")
    assert isinstance(labels, dict), "image config has no Labels object"
    return cast("dict[str, object]", labels)


async def _build_spec_labeled_parent(
    ephemeral_registry: _EphemeralRegistry, *, syntax: str | None
) -> tuple[str, str]:
    """Push a minimal parent image carrying its own canonical spec label.

    Publishing the parent into ``ephemeral_registry`` and building child images
    with ``ephemeral_registry.builder`` keeps the ``FROM`` reference reachable
    regardless of the host's default Buildx driver (a ``docker-container``
    builder cannot pull daemon-local images). Returns ``(digest_ref, label)``.
    """
    from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

    parent_spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
    parent_target = RegistryTarget(
        name=ephemeral_registry.image_ref("labeled-parent"),
        oci_mediatypes=False,
        attach_spec_label=True,
    )
    pushed = await parent_spec.build(
        parent_target,
        backend=BuildKitBackend(builder=ephemeral_registry.builder, provenance=False, sbom=False),
        syntax=syntax,
    )
    manifest = ephemeral_registry.manifest(pushed.tag)
    document = _json_object(manifest.body, context="pushed parent manifest")
    parent_spec_label = _image_config_labels(ephemeral_registry, pushed.tag, document).get(
        SPEC_LABEL
    )
    assert isinstance(parent_spec_label, str), "pushed parent image is missing SPEC_LABEL"
    return pushed.digest_ref, parent_spec_label


def _is_attestation_descriptor(descriptor: dict[str, object]) -> bool:
    """Whether an index descriptor points at a Buildx attestation manifest."""
    annotations = descriptor.get("annotations")
    return isinstance(annotations, dict) and (
        cast("dict[str, object]", annotations).get("vnd.docker.reference.type")
        == "attestation-manifest"
    )


def _image_manifest_descriptor(index: dict[str, object]) -> dict[str, object]:
    """Return the single image manifest descriptor from a pushed OCI image index.

    A Buildx index also lists the attestation manifest, which carries the
    ``attestation-manifest`` reference annotation rather than the image itself.
    """
    entries = index.get("manifests")
    assert isinstance(entries, list), "image index has no manifests list"
    image_entries: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        descriptor = cast("dict[str, object]", entry)
        if not _is_attestation_descriptor(descriptor):
            image_entries.append(descriptor)
    assert len(image_entries) == 1, f"expected one image manifest, found {len(image_entries)}"
    return image_entries[0]


def _local_docker_tags() -> set[str]:
    """Return every ``repository:tag`` reference loaded in the local Docker daemon."""
    listing = _docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}", timeout=30)
    _require_docker_ok(listing, action="`docker image ls`")
    return set(listing.stdout.decode().splitlines())


class TestDockerTargetBuild:
    @pytest.mark.asyncio
    async def test_python_pip_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-pip")
        syntax = _pin_e2e_syntax()
        built = await spec.build(name, syntax=syntax)
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "python", "-c", "import httpx; print('ok')")
        assert result.returncode == 0, result.stderr.decode()
        assert b"ok" in result.stdout

        built_again = await spec.build(
            name,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert built_again.tag == built.tag

    @pytest.mark.asyncio
    async def test_python_uv_pip_build_and_run(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .uv_pip_install("httpx")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-uv")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "python", "-c", "import httpx; print('uv-ok')")
        assert result.returncode == 0, result.stderr.decode()
        assert b"uv-ok" in result.stdout

    @pytest.mark.asyncio
    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"])
    async def test_pip_installs_a_local_wheel_with_find_links_and_no_deps(
        self,
        tmp_path: Path,
        installer: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        wheel_dir = tmp_path / "wheels"
        wheel_dir.mkdir()
        _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_wheel_fixture",
            version="1.2.3",
            module="containerspec_wheel_fixture",
            requires_dist=("containerspec-dep-fixture==0.1.0",),
        )
        _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_dep_fixture",
            version="0.1.0",
            module="containerspec_dep_fixture",
        )
        direct_wheel = _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_direct_wheel",
            version="2.0.0",
            module="containerspec_direct_wheel",
        )
        spec = ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
        if installer == "uv_pip_install":
            spec = spec.add_python("3.12")
        install = getattr(spec.copy(str(wheel_dir), "/app/wheels/"), installer)
        spec = install(
            "containerspec-wheel-fixture==1.2.3",
            f"/app/wheels/{direct_wheel.name}",
            find_links=["/app/wheels"],
            no_deps=True,
        ).entrypoint([])

        built = await spec.build(
            docker_tag_factory(f"containerspec-test-{installer}-wheel"),
            syntax=_pin_e2e_syntax(),
        )

        check = (
            "import importlib\n"
            "import containerspec_wheel_fixture as wheel_pkg\n"
            "import containerspec_direct_wheel as direct_pkg\n"
            "assert wheel_pkg.__version__ == '1.2.3', wheel_pkg.__version__\n"
            "assert direct_pkg.__version__ == '2.0.0', direct_pkg.__version__\n"
            "try:\n"
            "    importlib.import_module('containerspec_dep_fixture')\n"
            "except ModuleNotFoundError:\n"
            "    print('ok')\n"
            "else:\n"
            "    raise AssertionError('containerspec_dep_fixture must not be installed')\n"
        )
        result = _docker_run(built.tag, "python", "-c", check)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "ok"

    @pytest.mark.asyncio
    async def test_node_nvm_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-nvm")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

        result_ts = _docker_run(built.tag, "tsc", "--version", timeout=60)
        assert result_ts.returncode == 0, result_ts.stderr.decode()

    @pytest.mark.asyncio
    async def test_rust_cargo_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates", "build-essential")
            .rust_install()
            .cargo_install("ripgrep")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-rust")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "rg", "--version", timeout=180)
        assert result.returncode == 0, result.stderr.decode()
        assert b"ripgrep" in result.stdout

    @pytest.mark.asyncio
    async def test_expose_and_cmd(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .expose(8000)
            .cmd(["python", "-c", "print('cmd-works')"])
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-cmd"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"cmd-works" in result.stdout

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_tag_exports_fresh_and_omits_spec_label(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """An explicit tag exports fresh, carries runtime labels, and skips the spec label."""
        from containerspec import SPEC_LABEL, DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        name = docker_tag_factory("containerspec-test-explicit-tag")
        target = DockerTarget(
            name=name,
            labels={"com.example.env": "dev"},
            tag="dev",
            attach_spec_label=False,
        )
        backend = _make_backend(backend_name)
        syntax = _e2e_syntax_for_backend(backend_name)

        first_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo first > /etc/content.txt")
            .entrypoint([])
        )
        first = await first_spec.build(target, backend=backend, syntax=syntax)
        assert first.tag == f"{name}:dev"
        assert first.cached is False
        first_labels = _local_image_labels(first.tag)
        assert first_labels["com.example.env"] == "dev"
        assert SPEC_LABEL not in first_labels
        first_id = _local_image_id(first.tag)

        # An explicit tag is mutable and caller owned: updated content moves the
        # same reference to a freshly exported image instead of being cached.
        updated_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo second > /etc/content.txt")
            .entrypoint([])
        )
        second = await updated_spec.build(target, backend=backend, syntax=syntax)
        assert second.tag == f"{name}:dev"
        assert second.cached is False
        assert _local_image_id(f"{name}:dev") != first_id

    @pytest.mark.asyncio
    async def test_explicit_tag_bypasses_cache_and_attaches_spec_label(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """With an explicit tag, an identical rebuild exports fresh even when the tag exists."""
        from containerspec import SPEC_LABEL, DockerTarget, ImageSpec

        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-explicit-tag-cache")
        target = DockerTarget(name=name, tag="dev")
        syntax = _pin_e2e_syntax()

        first = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        assert first.tag == f"{name}:dev"
        assert first.cached is False
        assert SPEC_LABEL in _local_image_labels(first.tag)

        second = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        assert second.cached is False
        assert second.tag == f"{name}:dev"

    @pytest.mark.asyncio
    async def test_attach_spec_label_true_to_false_misses_then_hits_cache(
        self,
        docker_tag_factory: Callable[[str], str],
        ephemeral_registry: _EphemeralRegistry,
    ) -> None:
        """Dropping the spec label misses once, then caches despite an inherited parent label."""
        from containerspec import SPEC_LABEL, BuildKitBackend, DockerTarget, ImageSpec

        syntax = _pin_e2e_syntax()
        backend = BuildKitBackend(builder=ephemeral_registry.builder)
        parent_ref, parent_spec_label = await _build_spec_labeled_parent(
            ephemeral_registry, syntax=syntax
        )

        child_spec = (
            ImageSpec.from_registry(parent_ref).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-label-toggle")
        attached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=backend,
            syntax=syntax,
        )
        assert attached.cached is False
        # The child overwrites the inherited label with its own canonical payload.
        attached_labels = _local_image_labels(attached.tag)
        assert SPEC_LABEL in attached_labels
        assert attached_labels[SPEC_LABEL] != parent_spec_label

        detached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=backend,
            syntax=syntax,
        )
        assert detached.cached is False
        detached_labels = _local_image_labels(detached.tag)
        assert detached_labels.get(SPEC_LABEL) == parent_spec_label

        cached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == detached.tag

    @pytest.mark.asyncio
    async def test_attach_spec_label_false_to_true_restores_matching_spec_label(
        self,
        docker_tag_factory: Callable[[str], str],
        ephemeral_registry: _EphemeralRegistry,
    ) -> None:
        """Re-attaching the spec label misses an inherited parent label, then caches warm."""
        from containerspec import SPEC_LABEL, BuildKitBackend, DockerTarget, ImageSpec

        syntax = _pin_e2e_syntax()
        backend = BuildKitBackend(builder=ephemeral_registry.builder)
        parent_ref, parent_spec_label = await _build_spec_labeled_parent(
            ephemeral_registry, syntax=syntax
        )

        child_spec = (
            ImageSpec.from_registry(parent_ref).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-label-restore")
        detached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=backend,
            syntax=syntax,
        )
        assert detached.cached is False
        # Only the inherited parent label is present; the image has no self label.
        assert _local_image_labels(detached.tag).get(SPEC_LABEL) == parent_spec_label

        restored = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=backend,
            syntax=syntax,
        )
        assert restored.cached is False
        restored_labels = _local_image_labels(restored.tag)
        assert SPEC_LABEL in restored_labels
        assert restored_labels[SPEC_LABEL] != parent_spec_label
        # The restored label hashes to this build's own content hash, which the
        # content-hashed tag already spells out.
        restored_hash = hashlib.sha256(restored_labels[SPEC_LABEL].encode()).hexdigest()[:16]
        assert restored.tag.endswith(f":sha-{restored_hash}")

        cached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == restored.tag

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_extra_tags_follow_fresh_stale_and_cached_builds(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Extra aliases track the primary tag on fresh exports, re-pointing, and cache hits."""
        from containerspec import DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        name = docker_tag_factory("containerspec-test-extra-tags")
        extra_tags = ("latest", "dev")
        backend = _make_backend(backend_name)
        syntax = _e2e_syntax_for_backend(backend_name)

        first_spec = (
            ImageSpec.from_registry(base).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        first = await first_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags), backend=backend, syntax=syntax
        )
        assert first.cached is False
        first_id = _local_image_id(first.tag)
        assert _local_image_id(f"{name}:latest") == first_id
        assert _local_image_id(f"{name}:dev") == first_id

        # Newer content must pull both aliases off the older image onto the new one.
        second_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo repointed > /etc/alias-check")
            .entrypoint([])
        )
        second = await second_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags), backend=backend, syntax=syntax
        )
        assert second.cached is False
        second_id = _local_image_id(second.tag)
        assert second_id != first_id
        assert _local_image_id(f"{name}:latest") == second_id
        assert _local_image_id(f"{name}:dev") == second_id

        # Point both aliases back at the older image. The identical spec is cached
        # under the content-hashed primary tag, and the cache-hit path must repair
        # both stale aliases without exporting again.
        for extra_tag in extra_tags:
            alias = f"{name}:{extra_tag}"
            _require_docker_ok(
                _docker("tag", first_id, alias),
                action=f"`docker tag {first_id} {alias}`",
            )
            assert _local_image_id(alias) == first_id

        cached = await second_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags),
            backend=_FailOnRebuildBackend(supports_buildkit=backend.supports_buildkit),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == second.tag
        assert _local_image_id(f"{name}:latest") == second_id
        assert _local_image_id(f"{name}:dev") == second_id

    @pytest.mark.asyncio
    async def test_extra_tags_apply_with_docker_container_builder(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Extra aliases land in the daemon image store after a docker-container builder export."""
        from containerspec import BuildKitBackend, DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        spec = ImageSpec.from_registry(base).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        decoy_spec = ImageSpec.from_registry(base).env({"CONTAINERSPEC_DECOY": "1"}).entrypoint([])
        name = docker_tag_factory("containerspec-test-extra-tags-container-builder")
        decoy_name = docker_tag_factory("containerspec-test-extra-tags-container-decoy")
        syntax = _pin_e2e_syntax()
        with _temporary_buildx_container_builder() as builder:
            backend = BuildKitBackend(builder=builder)
            built = await spec.build(
                DockerTarget(name=name, extra_tags=("latest",)),
                backend=backend,
                syntax=syntax,
            )
            decoy = await decoy_spec.build(
                DockerTarget(name=decoy_name),
                backend=backend,
                syntax=syntax,
            )
        assert built.cached is False
        built_id = _local_image_id(built.tag)
        decoy_id = _local_image_id(decoy.tag)
        assert decoy_id != built_id
        alias = f"{name}:latest"
        assert _local_image_id(alias) == built_id

        _require_docker_ok(
            _docker("tag", decoy_id, alias),
            action=f"`docker tag {decoy_id} {alias}`",
        )
        assert _local_image_id(alias) == decoy_id

        cached = await spec.build(
            DockerTarget(name=name, extra_tags=("latest",)),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == built.tag
        assert _local_image_id(alias) == built_id


class TestOciTargetBuild:
    @pytest.mark.asyncio
    async def test_oci_tarball_builds(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec, OciTarget

        marker = tmp_path / "oci-marker.txt"
        marker_bytes = b"containerspec-oci-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .copy(str(marker), "/etc/containerspec-oci-marker.txt")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        result = await spec.build(
            OciTarget(path=str(oci_path)),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert oci_path.exists()
        assert result.path == str(oci_path)
        assert (tmp_path / "image.tar.containerspec.json").exists()
        assert (
            _read_file_from_oci_tar(oci_path, "/etc/containerspec-oci-marker.txt") == marker_bytes
        )


class TestFirecrackerRootfsBuild:
    @pytest.mark.asyncio
    async def test_rootfs_alpine_builds(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        marker = tmp_path / "rootfs-marker.txt"
        marker_bytes = b"containerspec-rootfs-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("openrc")
            .copy(str(marker), "/etc/containerspec-rootfs-marker.txt")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        result = await spec.build(
            FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert rootfs_path.exists()
        assert result.path == str(rootfs_path)
        assert (tmp_path / "rootfs.ext4.containerspec.json").exists()
        assert _debugfs_cat(rootfs_path, "/etc/containerspec-rootfs-marker.txt") == marker_bytes

    @pytest.mark.asyncio
    async def test_rootfs_second_build_skips(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("openrc")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs")
        syntax = _pin_e2e_syntax()
        first = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        first_inode = os.stat(rootfs_path).st_ino
        second = await spec.build(
            target,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert first.hash == second.hash
        assert first.path == second.path
        assert os.stat(rootfs_path).st_ino == first_inode


class TestConcurrentBuilds:
    @pytest.mark.asyncio
    async def test_concurrent_different_specs(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("rich")
            .entrypoint([])
        )

        name_a = docker_tag_factory("containerspec-test-conc-a")
        name_b = docker_tag_factory("containerspec-test-conc-b")
        syntax = _pin_e2e_syntax()
        async with asyncio.TaskGroup() as tg:
            task_a: asyncio.Task[BuiltImage] = tg.create_task(spec_a.build(name_a, syntax=syntax))
            task_b: asyncio.Task[BuiltImage] = tg.create_task(spec_b.build(name_b, syntax=syntax))

        built_a = task_a.result()
        built_b = task_b.result()
        assert built_a.tag != built_b.tag

        result_a = _docker_run(built_a.tag, "python", "-c", "import httpx; print('a')")
        assert result_a.returncode == 0, result_a.stderr.decode()
        result_b = _docker_run(built_b.tag, "python", "-c", "import rich; print('b')")
        assert result_b.returncode == 0, result_b.stderr.decode()


class TestRootlessBuild:
    @pytest.mark.asyncio
    async def test_rootless_python_build_runs_as_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Build a rootless image: user 1000, chown HF_HOME, verify `whoami` returns the user."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .env({"HF_HOME": "/home/warden/.cache/huggingface"})
            .user(uid=1000, gid=1000, name="warden")
            .chown("/home/warden/.cache/huggingface")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "whoami", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"warden" in result.stdout

        result2 = _docker_run(tag, "python", "-c", "import httpx; print('ok')", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()

        result3 = _docker_run(
            tag,
            "python",
            "-c",
            "import os; print(os.environ.get('HF_HOME')); os.makedirs(os.environ['HF_HOME'], exist_ok=True); print('writable')",
            timeout=30,
        )
        assert result3.returncode == 0, result3.stderr.decode()
        assert b"/home/warden/.cache/huggingface" in result3.stdout
        assert b"writable" in result3.stdout


class TestRootlessToolInstalls:
    """Verify tool installers remain executable by non-root users via resolved paths."""

    @pytest.mark.asyncio
    async def test_uv_managed_python_runs_as_non_root(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "whoami", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"app" in result.stdout

        result2 = _docker_run(tag, "/opt/venv/bin/python", "-c", "print('venv-ok')", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()
        assert b"venv-ok" in result2.stdout

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_before_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-nvm-rootless-before"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/usr/local/bin/node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_after_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """nvm_install() called after .user(): global /usr/local/bin symlinks are
        unreachable (root-owned), so node must land somewhere the user owns and
        can add to their own PATH — and npm's global prefix must follow suit so
        a later npm_install() doesn't try to write into /usr/local either."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .user(uid=1000, gid=1000, name="app")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-nvm-rootless-after"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

        result_ts = _docker_run(tag, "tsc", "--version", timeout=60)
        assert result_ts.returncode == 0, result_ts.stderr.decode()

    @pytest.mark.asyncio
    async def test_rust_cargo_runs_as_non_root_when_installed_before_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates", "build-essential")
            .rust_install()
            .cargo_install("ripgrep")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-rust-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/opt/cargo/bin/rg", "--version", timeout=180)
        assert result.returncode == 0, result.stderr.decode()
        assert b"ripgrep" in result.stdout

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pnpm_version", [None, "9.12.3"], ids=["unpinned", "pinned"])
    async def test_pnpm_install_builds_and_runs_as_non_root(
        self,
        pnpm_version: str | None,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """pnpm_install() must configure PNPM_HOME and PATH so `pnpm add -g`
        succeeds both unpinned and with an exact SemVer pin, placing global
        binaries under /opt/pnpm/bin when installed as root."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .pnpm_install("cowsay", pnpm_version=pnpm_version)
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/opt/pnpm/bin/cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "pnpm", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        reported = version.stdout.decode().strip()
        if pnpm_version is not None:
            assert reported == pnpm_version
        else:
            assert reported
        # Neither PNPM_HOME nor /root's store path may remain baked into the
        # image, and npm's bootstrap cache must stay in its BuildKit cache mount;
        # run as uid 0 so /root's 0700 mode cannot mask a leaked path.
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test ! -e /opt/pnpm/store && test ! -e /root/.local/share/pnpm/store && "
            "test ! -e /root/.npm/_cacache",
            user="0",
        )
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_pinned_pnpm_install_builds_and_runs_after_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """A pinned pnpm_install() after .user() must place global binaries
        under the active user's PNPM_HOME/bin and pin pnpm to that release."""
        from containerspec import ImageSpec

        pinned_pnpm = "9.12.3"
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .user(uid=1000, gid=1000, name="app")
            .nvm_install("22")
            .pnpm_install("cowsay", pnpm_version=pinned_pnpm)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-after-user"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/home/app/.local/share/pnpm/bin/cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "pnpm", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        assert version.stdout.decode().strip() == pinned_pnpm
        # The npm bootstrap cache stays in its BuildKit cache mount rather than
        # the active user's home layer.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /home/app/.npm/_cacache")
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("yarn_version", [None, "1.22.22"], ids=["unpinned", "pinned"])
    async def test_yarn_install_builds_and_runs(
        self,
        yarn_version: str | None,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """yarn_install() must bootstrap yarn via npm before `yarn global add`,
        working both unpinned and with an exact Yarn Classic 1.x pin."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .yarn_install("cowsay", yarn_version=yarn_version)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-yarn"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "yarn", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        reported = version.stdout.decode().strip()
        if yarn_version is not None:
            assert reported == yarn_version
        else:
            assert reported
        # npm's bootstrap cache stays in its BuildKit cache mount, not /root.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /root/.npm/_cacache", user="0")
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")


class TestAlpineBuild:
    @pytest.mark.asyncio
    async def test_alpine_apk_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        """Build an Alpine image with apk_install, verify packages are present."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("jq", "curl")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-alpine"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "jq", "--version", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"jq" in result.stdout

        result2 = _docker_run(tag, "curl", "--version", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("base", ["alpine:3.20", "alpine:3.23"])
    async def test_apk_install_populates_and_reuses_the_buildkit_cache(
        self, base: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """The mounted apk cache installs packages, stays out of the image, and serves later builds."""
        from containerspec import BuildKitBackend, CacheMount, ImageSpec

        pinned_base = _pin_e2e_image(base)
        name = docker_tag_factory("containerspec-test-apk-cache")
        offline_name = docker_tag_factory("containerspec-test-apk-cache-offline")
        syntax = _pin_e2e_syntax()
        with _temporary_buildx_container_builder() as builder:
            backend = BuildKitBackend(builder=builder)
            installed = await (
                ImageSpec.from_registry(pinned_base).apk_install("jq").entrypoint([])
            ).build(name, backend=backend, syntax=syntax)

            version = _docker_run(installed.tag, "jq", "--version", timeout=30)
            assert version.returncode == 0, version.stderr.decode(errors="replace")

            # The mounted /var/cache/apk never reaches the image layer, and apk's
            # own cache symlink stays absent.
            image_cache = _docker_run(
                installed.tag,
                "sh",
                "-c",
                "test ! -e /etc/apk/cache && test ! -L /etc/apk/cache && "
                'test -d /var/cache/apk && test -z "$(ls -A /var/cache/apk)"',
                timeout=30,
            )
            assert image_cache.returncode == 0, image_cache.stderr.decode(errors="replace")

            # A distinct spec with networking disabled can only succeed if the
            # first build left jq and its index in the shared cache mount.
            offline = await (
                ImageSpec.from_registry(pinned_base)
                .run_commands(
                    "apk add --cache-dir /var/cache/apk --no-network jq",
                    mounts=[CacheMount("/var/cache/apk")],
                )
                .entrypoint([])
            ).build(offline_name, backend=backend, syntax=syntax)

            offline_version = _docker_run(offline.tag, "jq", "--version", timeout=30)
            assert offline_version.returncode == 0, offline_version.stderr.decode(errors="replace")


class TestCacheConsistency:
    @pytest.mark.asyncio
    async def test_same_spec_different_instance_same_tag(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Two independently constructed specs with same layers produce same tag and hit cache."""
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        syntax = _pin_e2e_syntax()
        assert spec_a.tag("test", client=None, syntax=syntax) == spec_b.tag(
            "test", client=None, syntax=syntax
        )

        name = docker_tag_factory("containerspec-test-cache")
        built_a = await spec_a.build(name, syntax=syntax)
        built_b = await spec_b.build(
            name,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert built_a.tag == built_b.tag

    @pytest.mark.asyncio
    async def test_relocated_identical_directory_builds_end_to_end(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Relocated directories share tags and hit BuildKit's COPY layer cache on a tag miss."""
        from containerspec import ImageSpec

        run_nonce = uuid.uuid4().hex
        worker_1 = tmp_path / "run-1" / "worker-r1"
        worker_2 = tmp_path / "run-2" / "worker-r2"
        fixed_ts = (1_700_000_000, 1_700_000_000)
        for tree in (worker_1, worker_2):
            (tree / "sub").mkdir(parents=True)
            (tree / "main.py").write_text(f"print('relocated-ok-{run_nonce}')\n")
            (tree / "sub" / "mod.py").write_text("VALUE = 7\n")
            # Normalize mtimes bottom-up so both scratch directories have identical
            # file metadata across builder versions.
            for entry in (tree / "main.py", tree / "sub" / "mod.py", tree / "sub", tree):
                os.utime(entry, fixed_ts)

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        base_1 = (
            ImageSpec.from_registry(pinned_alpine)
            .copy(str(worker_1), "/app")
            .run_commands("od -An -tx1 -N16 /dev/urandom > /etc/layer-id")
        )
        base_2 = (
            ImageSpec.from_registry(pinned_alpine)
            .copy(str(worker_2), "/app")
            .run_commands("od -An -tx1 -N16 /dev/urandom > /etc/layer-id")
        )

        name_1 = docker_tag_factory("containerspec-test-reloc-a")
        name_2 = docker_tag_factory("containerspec-test-reloc-b")
        syntax = _pin_e2e_syntax()
        assert base_1.tag(name_1, client=None, syntax=syntax) == base_2.tag(
            name_1, client=None, syntax=syntax
        )

        spec_1 = base_1.env({"BUILD_VARIANT": "1"}).entrypoint([])
        spec_2 = base_2.env({"BUILD_VARIANT": "2"}).entrypoint([])
        assert spec_1.tag(name_1, client=None, syntax=syntax) != spec_2.tag(
            name_1, client=None, syntax=syntax
        )

        built_1 = await spec_1.build(name_1, backend=_default_buildkit_backend(), syntax=syntax)
        cached_1 = await (
            base_2.env({"BUILD_VARIANT": "1"})
            .entrypoint([])
            .build(
                name_1,
                backend=_FailOnRebuildBackend(supports_buildkit=True),
                syntax=syntax,
            )
        )
        assert cached_1.tag == built_1.tag

        # Trailing ENV forces a tag miss so BuildKit must execute from worker_2.
        # Because staged COPY paths are host-path-independent, BuildKit hits cache
        # on COPY + RUN and preserves the exact random /etc/layer-id from built_1.
        built_2 = await spec_2.build(name_2, backend=_default_buildkit_backend(), syntax=syntax)
        check_1 = _docker_run(built_1.tag, "cat", "/etc/layer-id", timeout=30)
        check_2 = _docker_run(
            built_2.tag,
            "sh",
            "-c",
            "cat /etc/layer-id && echo '---' && cat /app/main.py "
            "&& cat /app/sub/mod.py && test ! -e /app/worker-r2",
            timeout=30,
        )
        assert check_1.returncode == 0, check_1.stderr.decode()
        assert check_2.returncode == 0, check_2.stderr.decode()
        layer_id_1 = check_1.stdout.decode().strip()
        layer_id_2, rest = check_2.stdout.decode().split("---\n", 1)
        assert layer_id_1
        assert layer_id_2.strip() == layer_id_1
        assert f"relocated-ok-{run_nonce}" in rest
        assert "VALUE = 7" in rest


class TestBuildInvocationOptions:
    """Real-engine proof that invocation inputs reach the builder and its identity."""

    @pytest.mark.asyncio
    async def test_build_args_reach_the_build_and_change_the_tag(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("GREETING", "world")
            .run_commands('echo "hello $GREETING" > /etc/greeting')
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-build-args")
        syntax = _pin_e2e_syntax()
        default_built = await spec.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        with_args = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            build_args={"GREETING": "containerspec"},
            syntax=syntax,
        )

        assert with_args.tag != default_built.tag
        override = _docker_run(with_args.tag, "cat", "/etc/greeting")
        assert override.returncode == 0, override.stderr.decode()
        assert override.stdout.strip() == b"hello containerspec"
        fallback = _docker_run(default_built.tag, "cat", "/etc/greeting")
        assert fallback.returncode == 0, fallback.stderr.decode()
        assert fallback.stdout.strip() == b"hello world"

    @pytest.mark.asyncio
    async def test_runtime_labels_apply_on_export_and_stay_out_of_identity(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerTarget, ImageSpec

        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-runtime-labels")
        syntax = _pin_e2e_syntax()

        first = await spec.build(
            DockerTarget(name, labels={"com.example.ci": "123"}),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert first.cached is False
        assert first.tag == spec.tag(name, client=None, syntax=syntax)
        (config,) = _docker_inspect(first.tag)
        labels = config["Config"]["Labels"]  # type: ignore[index]
        assert labels["com.example.ci"] == "123"

        second = await spec.build(
            DockerTarget(name, labels={"com.example.ci": "456"}),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert second.cached is True
        assert second.tag == first.tag
        (unchanged,) = _docker_inspect(second.tag)
        assert unchanged["Config"]["Labels"]["com.example.ci"] == "123"  # type: ignore[index]

    @pytest.mark.asyncio
    async def test_external_local_cache_is_written_and_reused(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BuildKitBackend, ImageSpec

        cache_dir = tmp_path / "buildkit-cache"
        cache_dir.mkdir()
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(_CACHE_MARKER_COMMAND)
            .entrypoint([])
        )
        syntax = _pin_e2e_syntax()

        configured_builder = os.environ.get("BUILDX_BUILDER") or None
        with (
            contextlib.nullcontext(configured_builder)
            if configured_builder is not None
            else _temporary_buildx_container_builder()
        ) as export_builder:
            cold = await spec.build(
                docker_tag_factory("containerspec-test-local-cache-out"),
                backend=BuildKitBackend(
                    builder=export_builder,
                    cache_to=(f"type=local,dest={cache_dir},mode=max",),
                ),
                syntax=syntax,
            )
        assert any(cache_dir.iterdir()), "BuildKit wrote no external local cache entries"
        cold_result = _docker_run(cold.tag, "cat", "/etc/cache-marker")
        assert cold_result.returncode == 0, cold_result.stderr.decode()
        cold_marker = cold_result.stdout.strip()
        assert len(cold_marker) == 32

        # Build on a fresh builder with an empty internal cache so only the
        # exported local cache can reproduce the nondeterministic marker.
        with _temporary_buildx_container_builder() as import_builder:
            warm = await spec.build(
                docker_tag_factory("containerspec-test-local-cache-in"),
                backend=BuildKitBackend(
                    builder=import_builder,
                    cache_from=(f"type=local,src={cache_dir}",),
                ),
                syntax=syntax,
            )
        warm_result = _docker_run(warm.tag, "cat", "/etc/cache-marker")
        assert warm_result.returncode == 0, warm_result.stderr.decode()
        assert warm_result.stdout.strip() == cold_marker

    @pytest.mark.asyncio
    async def test_native_platform_changes_the_tag_and_builds(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        native_platform = _native_docker_platform()
        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-native-platform")
        syntax = _pin_e2e_syntax()

        built = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            platform=native_platform,
            syntax=syntax,
        )

        assert built.tag == spec.tag(name, client=None, platform=native_platform, syntax=syntax)
        assert built.tag != spec.tag(name, client=None, syntax=syntax)
        (config,) = _docker_inspect(built.tag)
        assert config["Architecture"] == native_platform.split("/")[1]

    @pytest.mark.asyncio
    async def test_target_stage_builds_the_named_stage_and_enriches_from_it(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        builder_stage = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands(
                "printf 'intermediate-stage\\n' > /etc/builder-marker",
                "mkdir -p /srv && printf 'intermediate-artifact\\n' > /srv/artifact",
            )
            .user(uid=1100, gid=1100, name="builder", alpine=True)
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(pinned_alpine)
            .copy_from_stage(builder_stage, "/srv/artifact", "/srv/artifact")
            .env({"HF_HOME": "/var/lib/runtime-hf"})
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
            .user(uid=1200, gid=1200, name="runtime", alpine=True)
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-target-stage")
        syntax = _pin_e2e_syntax()

        untargeted = await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        targeted = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            target_stage="BUILDER",
            syntax=syntax,
        )

        assert targeted.cached is False
        # Case-insensitive input is canonicalized to the declared spelling.
        assert targeted.tag == runtime.tag(name, client=None, target_stage="BUILDER", syntax=syntax)
        assert targeted.tag == runtime.tag(name, client=None, target_stage="builder", syntax=syntax)
        assert targeted.tag != untargeted.tag
        # Enrichment comes from the targeted stage, not the final runtime stage.
        assert (targeted.uid, targeted.hf_home) == (1100, "/home/builder/.cache/huggingface")
        assert (untargeted.uid, untargeted.hf_home) == (1200, "/var/lib/runtime-hf")

        intermediate_check = _docker_run_with_entrypoint(
            targeted.tag,
            "",
            "sh",
            "-c",
            "test ! -e /etc/runtime-marker && cat /etc/builder-marker && cat /srv/artifact",
        )
        assert intermediate_check.returncode == 0, intermediate_check.stderr.decode()
        assert intermediate_check.stdout == b"intermediate-stage\nintermediate-artifact\n"

        runtime_check = _docker_run(
            untargeted.tag,
            "sh",
            "-c",
            "test ! -e /etc/builder-marker && cat /etc/runtime-marker && cat /srv/artifact",
        )
        assert runtime_check.returncode == 0, runtime_check.stderr.decode()
        assert runtime_check.stdout == b"runtime-stage\nintermediate-artifact\n"

    @pytest.mark.asyncio
    async def test_target_stage_build_ignores_a_missing_downstream_copy_source(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        missing_source = tmp_path / "missing-artifact.txt"
        builder_stage = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands("printf 'builder-stage\\n' > /etc/builder-marker")
            .with_stage("builder")
        )
        # The copy source exists only as a content hash, so a full build fails at
        # staging while the targeted builder build never reads it.
        runtime = (
            ImageSpec.from_registry(pinned_alpine, stage_name="runtime")
            .copy_from_stage(builder_stage, "/etc/builder-marker", "/etc/builder-marker")
            .copy(
                str(missing_source),
                "/app/artifact.txt",
                content_hash="sha256:" + "ab" * 32,
            )
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
        )
        name = docker_tag_factory("containerspec-test-target-stage-missing-source")
        syntax = _pin_e2e_syntax()

        built = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            target_stage="builder",
            syntax=syntax,
        )

        assert built.cached is False
        # The targeted tag is exactly the tag a standalone build of the stage produces.
        assert built.tag == builder_stage.spec.tag(name, client=None, syntax=syntax)
        assert built.tag == runtime.tag(name, client=None, target_stage="builder", syntax=syntax)

        builder_check = _docker_run_with_entrypoint(
            built.tag, "", "sh", "-c", "cat /etc/builder-marker && test ! -e /etc/runtime-marker"
        )
        assert builder_check.returncode == 0, builder_check.stderr.decode(errors="replace")
        assert builder_check.stdout == b"builder-stage\n"

        # The same source fails the build once the runtime stage is reachable.
        with pytest.raises(FileNotFoundError, match=re.escape(missing_source.name)):
            await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)

    @pytest.mark.asyncio
    async def test_no_cache_bypasses_the_local_cache_and_regenerates_layers(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(_CACHE_MARKER_COMMAND)
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-no-cache")
        syntax = _pin_e2e_syntax()

        warm = await spec.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        assert warm.cached is False
        warm_check = _docker_run(warm.tag, "cat", "/etc/cache-marker")
        assert warm_check.returncode == 0, warm_check.stderr.decode()
        warm_marker = warm_check.stdout.strip()
        assert len(warm_marker) == 32

        forced = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            no_cache=True,
            syntax=syntax,
        )
        assert forced.cached is False
        assert forced.tag == warm.tag
        forced_check = _docker_run(forced.tag, "cat", "/etc/cache-marker")
        assert forced_check.returncode == 0, forced_check.stderr.decode()
        assert forced_check.stdout.strip() != warm_marker

    @pytest.mark.asyncio
    async def test_no_cache_filter_regenerates_only_the_filtered_stage(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        upstream = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/upstream-marker"
            )
            .with_stage("upstream")
        )
        runtime = (
            ImageSpec.from_registry(pinned_alpine, stage_name="runtime")
            .copy_from_stage(upstream, "/etc/upstream-marker", "/etc/upstream-marker")
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/runtime-marker"
            )
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-no-cache-filter")
        syntax = _pin_e2e_syntax()

        def _marker(tag: str, path: str) -> bytes:
            result = _docker_run(tag, "cat", path)
            assert result.returncode == 0, result.stderr.decode()
            return result.stdout.strip()

        warm = await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        assert warm.cached is False
        warm_upstream = _marker(warm.tag, "/etc/upstream-marker")
        warm_runtime = _marker(warm.tag, "/etc/runtime-marker")
        assert len(warm_upstream) == 32
        assert len(warm_runtime) == 32

        forced = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            no_cache_filter=("RUNTIME",),
            syntax=syntax,
        )
        assert forced.cached is False
        assert forced.tag == warm.tag
        # The filtered stage rebuilds; the upstream stage keeps BuildKit's cache.
        assert _marker(forced.tag, "/etc/runtime-marker") != warm_runtime
        assert _marker(forced.tag, "/etc/upstream-marker") == warm_upstream


def _sibling_target_dockerfile() -> tuple[DockerfileSpec, dict[str, str]]:
    """Compose shared ``base``/``builder`` stages with sibling ``api`` and ``worker`` targets.

    The pins cover the file's one registry base, so neither rendering nor
    ``build()`` resolves a digest when the tests run. Every image carries the
    shared base and builder markers plus its own leaf marker, which is how the
    tests tell a correctly scoped target from one that leaked the sibling's
    layers.
    """
    from containerspec import DockerfileSpec, ImageSpec

    pinned_alpine = _pin_e2e_image("alpine:3.20")
    base_ref, separator, base_digest = pinned_alpine.partition("@")
    assert separator == "@", pinned_alpine
    base = (
        ImageSpec.from_registry(base_ref)
        .run_commands("printf 'shared-base\\n' > /etc/base-marker")
        .with_stage("base")
    )
    builder = (
        ImageSpec.from_stage(base)
        .run_commands(
            "mkdir -p /srv && printf 'shared-builder-artifact\\n' > /srv/builder-artifact"
        )
        .with_stage("builder")
    )
    api = (
        ImageSpec.from_stage(builder)
        .run_commands("printf 'api-leaf\\n' > /etc/api-marker")
        .with_stage("api")
    )
    worker = (
        ImageSpec.from_stage(builder)
        .run_commands("printf 'worker-leaf\\n' > /etc/worker-marker")
        .with_stage("worker")
    )
    return DockerfileSpec.from_stages(api, worker), {base_ref: base_digest}


class TestDockerfileSpecBuild:
    """Build a composed multi-target Dockerfile the way a team ships it."""

    @staticmethod
    def _assert_target_contents(tag: str, *, marker: str, sibling_marker: str, leaf: str) -> None:
        """Assert the shared, own-leaf, and absent-sibling state of one target image."""
        paths = " ".join(("/etc/base-marker", "/srv/builder-artifact", marker, sibling_marker))
        script = (
            f'for path in {paths}; do echo "$path=$(cat "$path" 2>/dev/null || echo absent)"; done'
        )
        check = _docker_run_with_entrypoint(tag, "", "sh", "-c", script)
        assert check.returncode == 0, check.stderr.decode(errors="replace")
        # A single listing reports which marker is wrong instead of only an exit code.
        assert check.stdout == (
            b"/etc/base-marker=shared-base\n"
            b"/srv/builder-artifact=shared-builder-artifact\n"
            + f"{marker}={leaf}\n{sibling_marker}=absent\n".encode()
        )

    @pytest.mark.asyncio
    async def test_dockerfile_spec_builds_each_sibling_target_from_one_file(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        df, pins = _sibling_target_dockerfile()
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(
            df.to_dockerfile(resolved_digests=pins, syntax=_pin_e2e_syntax()),
            encoding="utf-8",
        )
        context = tmp_path / "context"
        context.mkdir()

        def _build_target(target: str) -> str:
            tag = f"{docker_tag_factory(f'containerspec-test-dockerfile-spec-{target}')}:latest"
            result = _buildx_build_rendered_dockerfile(
                context=context, dockerfile=dockerfile_path, tag=tag, target=target
            )
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            return tag

        api_tag = _build_target("api")
        worker_tag = _build_target("worker")

        self._assert_target_contents(
            api_tag,
            marker="/etc/api-marker",
            sibling_marker="/etc/worker-marker",
            leaf="api-leaf",
        )
        self._assert_target_contents(
            worker_tag,
            marker="/etc/worker-marker",
            sibling_marker="/etc/api-marker",
            leaf="worker-leaf",
        )

    @pytest.mark.asyncio
    async def test_dockerfile_spec_loaded_pins_build_the_api_target(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import load_dockerfile_pins

        df, pins = _sibling_target_dockerfile()
        syntax = _pin_e2e_syntax()
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(
            df.to_dockerfile(resolved_digests=pins, syntax=syntax), encoding="utf-8"
        )

        # Read the pins back from the committed file, as a team feeds Dependabot's
        # refreshed digests into the build without resolving them again.
        loaded_pins = load_dockerfile_pins(dockerfile_path)
        assert loaded_pins == pins

        api_spec = df.stage("api").spec
        name = docker_tag_factory("containerspec-test-dockerfile-spec-pins")

        built = await api_spec.build(
            name,
            backend=_default_buildkit_backend(),
            resolved_digests=loaded_pins,
            syntax=syntax,
        )

        assert built.tag == api_spec.tag(
            name, client=None, resolved_digests=loaded_pins, syntax=syntax
        )
        self._assert_target_contents(
            built.tag,
            marker="/etc/api-marker",
            sibling_marker="/etc/worker-marker",
            leaf="api-leaf",
        )


class TestBuildkitCacheSharing:
    """Two isolated builders share layers between ``build()`` and raw ``buildx``.

    The repository keeps a rendered Dockerfile whose base reference carries a
    digest pin. Reading the pin back with ``load_dockerfile_pins()`` feeds both
    ``build(resolved_digests=...)`` and ``to_dockerfile(resolved_digests=...)``,
    and the repository-relative staging that ``context_dir=`` enables lets the
    two builds emit matching ``COPY`` selectors. Each direction stamps a fresh
    random marker in a ``RUN`` layer after that copy, so an equal marker on the
    other builder can only come from the exported ``type=local,mode=max`` cache.
    """

    @staticmethod
    def _write_and_reload_pins(
        spec: ImageSpec,
        dockerfile_path: Path,
        *,
        pins: Mapping[str, str],
        syntax: str,
    ) -> dict[str, str]:
        from containerspec import load_dockerfile_pins

        dockerfile_path.write_text(
            spec.to_dockerfile(resolved_digests=pins, syntax=syntax), encoding="utf-8"
        )
        # Read pins back from the committed Dockerfile so both build() and raw
        # buildx consume the loaded mapping rather than an in-memory copy.
        loaded_pins = load_dockerfile_pins(dockerfile_path)
        assert loaded_pins == pins
        return loaded_pins

    @staticmethod
    async def _assert_bidirectional_buildkit_cache_sharing(
        *,
        tmp_path: Path,
        repo: Path,
        dockerfile_path: Path,
        build_spec: Callable[[], ImageSpec],
        invalidate_source: Callable[[], object],
        pins: Mapping[str, str],
        syntax: str,
        tag_prefix: str,
        docker_tag_factory: Callable[[str], str],
        verify_built_image: Callable[[str], None] | None = None,
    ) -> None:
        from containerspec import BuildKitBackend

        spec = build_spec()
        loaded_pins = TestBuildkitCacheSharing._write_and_reload_pins(
            spec, dockerfile_path, pins=pins, syntax=syntax
        )

        def read_marker(tag: str) -> bytes:
            result = _docker_run(tag, "cat", "/etc/cache-marker", timeout=30)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            marker = result.stdout.strip()
            assert len(marker) == 32, marker
            return marker

        export_cache = tmp_path / f"{tag_prefix}-from-build"
        export_cache.mkdir()
        import_cache = tmp_path / f"{tag_prefix}-from-raw"
        import_cache.mkdir()

        with (
            _temporary_buildx_container_builder() as spec_builder,
            _temporary_buildx_container_builder() as raw_builder,
        ):
            built = await spec.build(
                docker_tag_factory(f"containerspec-test-{tag_prefix}-build-export"),
                backend=BuildKitBackend(
                    builder=spec_builder,
                    cache_to=(f"type=local,dest={export_cache},mode=max",),
                ),
                resolved_digests=loaded_pins,
                syntax=syntax,
            )
            built_marker = read_marker(built.tag)
            assert any(export_cache.iterdir()), "build() exported no local cache entries"
            if verify_built_image is not None:
                verify_built_image(built.tag)

            raw_from_build_tag = (
                f"{docker_tag_factory(f'containerspec-test-{tag_prefix}-raw-hit')}:latest"
            )
            raw_import = _buildx_build_rendered_dockerfile(
                context=repo,
                dockerfile=dockerfile_path,
                tag=raw_from_build_tag,
                builder=raw_builder,
                cache_from=export_cache,
            )
            assert raw_import.returncode == 0, raw_import.stderr.decode(errors="replace")
            assert read_marker(raw_from_build_tag) == built_marker, (
                "raw docker buildx build did not reuse the cache exported by build()"
            )

            # Mutate a copied file so every layer below COPY is distinct and the
            # spec builder cannot satisfy the reverse direction from its own cache.
            invalidate_source()
            second_spec = build_spec()
            raw_exported_tag = (
                f"{docker_tag_factory(f'containerspec-test-{tag_prefix}-raw-export')}:latest"
            )
            raw_export = _buildx_build_rendered_dockerfile(
                context=repo,
                dockerfile=dockerfile_path,
                tag=raw_exported_tag,
                builder=raw_builder,
                cache_to=import_cache,
            )
            assert raw_export.returncode == 0, raw_export.stderr.decode(errors="replace")
            raw_marker = read_marker(raw_exported_tag)
            assert raw_marker != built_marker, "the second direction reused the first marker"
            assert any(import_cache.iterdir()), "raw docker buildx build exported no cache"

            imported = await second_spec.build(
                docker_tag_factory(f"containerspec-test-{tag_prefix}-build-hit"),
                backend=BuildKitBackend(
                    builder=spec_builder,
                    cache_from=(f"type=local,src={import_cache}",),
                ),
                resolved_digests=loaded_pins,
                syntax=syntax,
            )
            assert read_marker(imported.tag) == raw_marker, (
                "build() did not reuse the cache exported by raw docker buildx build"
            )

    @pytest.mark.asyncio
    async def test_buildkit_cache_sharing_between_build_and_raw_buildx(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        repo = tmp_path / "repo"
        (repo / "app" / "config").mkdir(parents=True)
        (repo / "app" / "settings.txt").write_text("first direction\n", encoding="utf-8")
        (repo / "app" / "config" / "values.txt").write_text("value\n", encoding="utf-8")
        (repo / "app" / "debug.log").write_text("excluded from the build\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("**/*.log\n", encoding="utf-8")
        syntax = _pin_e2e_syntax()
        pinned_base = _pin_e2e_image("alpine:3.20")
        base_ref, separator, base_digest = pinned_base.partition("@")
        assert separator == "@", pinned_base

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base_ref, context_dir=repo)
                .copy(
                    "app",
                    "/app",
                    ignore=load_dockerignore(repo / ".dockerignore", subdir="app"),
                )
                .run_commands(_CACHE_MARKER_COMMAND)
                .entrypoint([])
            )

        await self._assert_bidirectional_buildkit_cache_sharing(
            tmp_path=tmp_path,
            repo=repo,
            dockerfile_path=repo / "Dockerfile",
            build_spec=build_spec,
            invalidate_source=lambda: (repo / "app" / "settings.txt").write_text(
                "second direction\n", encoding="utf-8"
            ),
            pins={base_ref: base_digest},
            syntax=syntax,
            tag_prefix="cache",
            docker_tag_factory=docker_tag_factory,
        )

    @pytest.mark.asyncio
    async def test_staged_dockerignore_does_not_refilter_selected_context_sources(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "debug.log").write_text("included-debug-log\n", encoding="utf-8")
        (repo / "scripts" / "run.sh").write_text("#!/bin/sh\necho script-ok\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\nscripts\n", encoding="utf-8")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy(".", "/app", ignore=())
            .copy("scripts", "/scripts")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-ignorefile-neutralized"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        debug_log = _docker_run(built.tag, "cat", "/app/debug.log", timeout=30)
        assert debug_log.returncode == 0, debug_log.stderr.decode(errors="replace")
        assert debug_log.stdout.decode().strip() == "included-debug-log"

        script = _docker_run(built.tag, "cat", "/scripts/run.sh", timeout=30)
        assert script.returncode == 0, script.stderr.decode(errors="replace")
        assert "echo script-ok" in script.stdout.decode()

    @pytest.mark.asyncio
    async def test_direct_buildkit_backend_respects_context_dockerignore(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "keep.txt").write_text("kept-file\n", encoding="utf-8")
        (repo / "debug.log").write_text("ignored-debug-log\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\n", encoding="utf-8")

        tag = f"{docker_tag_factory('containerspec-test-direct-dockerignore')}:latest"
        dockerfile = f"FROM {_pin_e2e_image('alpine:3.20')}\nCOPY . /app\n"
        await _default_buildkit_backend().solve_and_export(
            dockerfile=dockerfile,
            tag=tag,
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(repo),
        )

        check = _docker_run(
            tag,
            "sh",
            "-c",
            "test -f /app/keep.txt && test ! -e /app/debug.log && cat /app/keep.txt",
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode(errors="replace")
        assert check.stdout.decode().strip() == "kept-file"

    @pytest.mark.asyncio
    async def test_root_copy_buildkit_cache_sharing_with_staged_dockerignore(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        repo = tmp_path / "repo"
        (repo / "app").mkdir(parents=True)
        (repo / "app" / "settings.txt").write_text("root-first-direction\n", encoding="utf-8")
        (repo / "debug.log").write_text("excluded from the build\n", encoding="utf-8")
        # Deliberately omit .dockerignore itself so the staged context root carries it.
        (repo / ".dockerignore").write_text("**/*.log\n", encoding="utf-8")

        syntax = _pin_e2e_syntax()
        pinned_base = _pin_e2e_image("alpine:3.20")
        base_ref, separator, base_digest = pinned_base.partition("@")
        assert separator == "@", pinned_base

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base_ref, context_dir=repo)
                .copy(".", "/app", ignore=load_dockerignore(repo / ".dockerignore"))
                .run_commands(_CACHE_MARKER_COMMAND)
                .entrypoint([])
            )

        def verify_root_copy_image(tag: str) -> None:
            excluded_check = _docker_run(tag, "sh", "-c", "test ! -e /app/debug.log")
            assert excluded_check.returncode == 0, excluded_check.stderr.decode(errors="replace")
            ignore_present = _docker_run(tag, "test", "-f", "/app/.dockerignore", timeout=30)
            assert ignore_present.returncode == 0, ignore_present.stderr.decode(errors="replace")

        # Keep the rendered Dockerfile outside repo so COPY . sees identical inputs on both builders.
        await self._assert_bidirectional_buildkit_cache_sharing(
            tmp_path=tmp_path,
            repo=repo,
            dockerfile_path=tmp_path / "Dockerfile",
            build_spec=build_spec,
            invalidate_source=lambda: (repo / "app" / "settings.txt").write_text(
                "root-second-direction\n", encoding="utf-8"
            ),
            pins={base_ref: base_digest},
            syntax=syntax,
            tag_prefix="root-cache",
            docker_tag_factory=docker_tag_factory,
            verify_built_image=verify_root_copy_image,
        )


class TestMultiStageBuild:
    @pytest.mark.asyncio
    async def test_multistage_node_nginx(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Build a multi-stage image: node builder compiles, nginx serves."""
        from containerspec import ImageSpec

        index_html = tmp_path / "index.html"
        index_html.write_text("<h1>Hello from containerspec</h1>")

        builder = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .copy(str(index_html), "/app/dist/index.html")
        )
        stage = builder.with_stage("builder")

        runtime = (
            ImageSpec.from_registry(_pin_e2e_image("nginx:alpine"))
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
            .entrypoint(["nginx", "-g", "daemon off;"])
        )
        name = docker_tag_factory("containerspec-test-multistage")
        built = await runtime.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run_with_entrypoint(
            built.tag, "", "cat", "/usr/share/nginx/html/index.html", timeout=30
        )
        assert result.returncode == 0, result.stderr.decode()
        assert b"Hello from containerspec" in result.stdout


class TestPortableAndExpressiveBuilds:
    """End-to-end acceptance tests for portable rendering, non-root bootstrap,
    staged build contexts, and Dockerfile directives against a real Docker daemon.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    @pytest.mark.parametrize(
        ("filename", "content"),
        [
            pytest.param("artifact[1].whl", b"literal-bracket\n", id="bracket"),
            pytest.param("wheel*.whl", b"literal-star\n", id="star"),
            pytest.param("package?.whl", b"literal-question-mark\n", id="question-mark"),
            pytest.param("weird[*]?.txt", b"literal-mixed\n", id="mixed"),
        ],
    )
    async def test_staged_literal_glob_filename_is_copied_verbatim(
        self,
        tmp_path: Path,
        backend_name: str,
        filename: str,
        content: bytes,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """A real file named with glob syntax must arrive under that exact name.

        Staging gives every ``copy()`` source its own ``ctx_<hash>/`` directory,
        so no decoy can sit beside the source inside the build context and a
        glob that over-matches has nothing else to select. The load-bearing
        assertion is therefore that the image holds exactly the literal file,
        under its literal name, with its exact bytes: an unresolvable escape
        fails the BuildKit build outright, while the exact-content assertion
        catches any classic-builder mismatch. Both builders accept the emitted
        spelling.
        """
        from containerspec import BuildError, ImageSpec

        source = tmp_path / filename
        source.write_bytes(content)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(str(source), "/app/")
            .entrypoint([])
        )
        saved_path: str | None = None
        try:
            try:
                built = await spec.build(
                    docker_tag_factory("containerspec-test-literal-glob"),
                    backend=_make_backend(backend_name),
                    syntax=_e2e_syntax_for_backend(backend_name),
                )
            except BuildError as exc:
                saved_path = exc.dockerfile_path
                raise
            tag = built.tag

            listing = _docker_run(tag, "ls", "-A", "/app", timeout=30)
            assert listing.returncode == 0, listing.stderr.decode()
            assert listing.stdout.decode().splitlines() == [filename]

            result = _docker_run(tag, "cat", f"/app/{filename}", timeout=30)
            assert result.returncode == 0, result.stderr.decode()
            assert result.stdout == content
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    async def test_portable_docker_backend_env_healthcheck_and_switch_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .env({"LITERAL": "price$50"})
            .env({"PATH": "/custom/bin:$PATH"}, expand=True)
            .healthcheck(["sh", "-c", "exit 0"], interval="30s", timeout="5s", retries=2)
            .switch_user("nobody")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-portable-directives"),
            backend=DockerBackend(),
        )
        tag = built.tag
        assert built.uid is None

        env_result = _docker_run(tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("LITERAL") == "price$50"
        path_value = env_map.get("PATH", "")
        assert path_value.startswith("/custom/bin:")
        assert "/usr/bin" in path_value.split(":")

        user_result = _docker_run(tag, "id", "-un", timeout=30)
        assert user_result.returncode == 0, user_result.stderr.decode()
        assert user_result.stdout.decode().strip() == "nobody"

        inspect_data = _docker_inspect(tag, timeout=30)
        config = inspect_data[0]["Config"]
        assert isinstance(config, dict)
        healthcheck = config["Healthcheck"]
        assert healthcheck["Test"] == ["CMD", "sh", "-c", "exit 0"]
        assert healthcheck["Interval"] == 30_000_000_000
        assert healthcheck["Timeout"] == 5_000_000_000
        assert healthcheck["Retries"] == 2

    @pytest.mark.asyncio
    async def test_alpine_portable_add_python_first_layer(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).add_python("3.12").entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-alpine-python"),
            backend=DockerBackend(),
        )
        result = _docker_run(
            built.tag,
            "/opt/venv/bin/python",
            "-c",
            "import sys; print(sys.version_info[:2])",
            timeout=60,
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "(3, 12)"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_non_root_add_python(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-nonroot-python-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        tag = built.tag

        whoami_result = _docker_run(tag, "whoami", timeout=30)
        assert whoami_result.returncode == 0, whoami_result.stderr.decode()
        assert whoami_result.stdout.decode().strip() == "app"

        pkg_result = _docker_run(
            tag,
            "python",
            "-c",
            "import packaging, sys; print(sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert pkg_result.returncode == 0, pkg_result.stderr.decode()
        assert pkg_result.stdout.decode().strip() == "/home/app/.venv packaging"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_staged_multisource_ignore_symlinks_and_chown(
        self,
        tmp_path: Path,
        backend_name: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "keep.txt").write_text("keep\n")
        pycache_dir = src_dir / "__pycache__"
        pycache_dir.mkdir()
        (pycache_dir / "skip.pyc").write_bytes(b"pyc")
        sub_dir = src_dir / "sub"
        sub_dir.mkdir()
        (sub_dir / "a.py").write_text("a = 1\n")
        deep_dir = sub_dir / "deep"
        deep_dir.mkdir()
        (deep_dir / "b.py").write_text("b = 2\n")
        build_dir = src_dir / "build"
        build_dir.mkdir()
        (build_dir / "artifact.o").write_bytes(b"obj")
        scripts_dir = src_dir / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "build").write_text("run-build\n")
        (src_dir / "link.txt").symlink_to("keep.txt")

        extra = tmp_path / "extra.txt"
        extra.write_text("extra\n")
        extra2 = tmp_path / "extra2.txt"
        extra2.write_text("extra2\n")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .user(uid=1000, gid=1000, name="app")
            .copy(
                str(src_dir),
                "/app",
                chown="1000:1000",
                ignore=("__pycache__", "sub/*.py", "build/"),
            )
            .copy([str(extra), str(extra2)], "/extra/", chown="1000:1000")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-staged-copy-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        check_script = (
            'echo "keep_exists=$(test -f /app/keep.txt && echo yes || echo no)"\n'
            'echo "keep_owner=$(stat -c %u:%g /app/keep.txt)"\n'
            'echo "pycache_exists=$(test -e /app/__pycache__ && echo yes || echo no)"\n'
            'echo "sub_a_exists=$(test -e /app/sub/a.py && echo yes || echo no)"\n'
            'echo "sub_deep_b_exists=$(test -f /app/sub/deep/b.py && echo yes || echo no)"\n'
            'echo "build_dir_exists=$(test -e /app/build && echo yes || echo no)"\n'
            'echo "scripts_build_exists=$(test -f /app/scripts/build && echo yes || echo no)"\n'
            'echo "scripts_build_content=$(cat /app/scripts/build)"\n'
            'echo "link_is_symlink=$(test -L /app/link.txt && echo yes || echo no)"\n'
            'echo "link_target=$(readlink /app/link.txt)"\n'
            'echo "extra_exists=$(test -f /extra/extra.txt && echo yes || echo no)"\n'
            'echo "extra_owner=$(stat -c %u:%g /extra/extra.txt)"\n'
            'echo "extra2_exists=$(test -f /extra/extra2.txt && echo yes || echo no)"\n'
            'echo "extra2_owner=$(stat -c %u:%g /extra/extra2.txt)"\n'
        )
        result = _docker_run(built.tag, "sh", "-c", check_script, timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        checks = dict(
            line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line
        )
        assert checks["keep_exists"] == "yes"
        assert checks["keep_owner"] == "1000:1000"
        assert checks["pycache_exists"] == "no"
        assert checks["sub_a_exists"] == "no"
        assert checks["sub_deep_b_exists"] == "yes"
        assert checks["build_dir_exists"] == "no"
        assert checks["scripts_build_exists"] == "yes"
        assert checks["scripts_build_content"] == "run-build"
        assert checks["link_is_symlink"] == "yes"
        assert checks["link_target"] == "keep.txt"
        assert checks["extra_exists"] == "yes"
        assert checks["extra_owner"] == "1000:1000"
        assert checks["extra2_exists"] == "yes"
        assert checks["extra2_owner"] == "1000:1000"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_arg_literal_dollar_and_expand(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("LITERAL", "abc$def")
            .arg("BASE", "/opt")
            .arg("SUB", "$BASE/app", expand=True)
            .env({"OUT_LITERAL": "$LITERAL", "OUT_SUB": "$SUB"}, expand=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-arg-expand-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        env_result = _docker_run(built.tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("OUT_LITERAL") == "abc$def"
        assert env_map.get("OUT_SUB") == "/opt/app"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_env_and_arg_apostrophes_survive_real_build(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("BASE", "ok")
            .arg("ARG_ODD", "don't")
            .arg("ARG_BAL", "a'b'c")
            .arg("ARG_LIT", "it's$BASE")
            .arg("ARG_EXP", "it's$BASE", expand=True)
            .env(
                {
                    "ENV_ODD": "don't",
                    "ENV_BAL": "a'b'c",
                    "ENV_LIT": "it's$BASE",
                }
            )
            .env(
                {
                    "ENV_EXP": "it's$BASE",
                    "FROM_ARG_ODD": "$ARG_ODD",
                    "FROM_ARG_BAL": "$ARG_BAL",
                    "FROM_ARG_LIT": "$ARG_LIT",
                    "FROM_ARG_EXP": "$ARG_EXP",
                },
                expand=True,
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-apostrophes-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        env_result = _docker_run(built.tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("ENV_ODD") == "don't"
        assert env_map.get("ENV_BAL") == "a'b'c"
        assert env_map.get("ENV_LIT") == "it's$BASE"
        assert env_map.get("ENV_EXP") == "it'sok"
        assert env_map.get("FROM_ARG_ODD") == "don't"
        assert env_map.get("FROM_ARG_BAL") == "a'b'c"
        assert env_map.get("FROM_ARG_LIT") == "it's$BASE"
        assert env_map.get("FROM_ARG_EXP") == "it'sok"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_label_persists_in_image_metadata(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .label(
                {
                    "org.opencontainers.image.version": "1.2.3",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "com.example.note": 'say "hi" $LITERAL don\'t \\x',
                    "app.kubernetes.io/name": "containerspec-test",
                }
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-label-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        inspect_data = _docker_inspect(built.tag, timeout=30)
        config = inspect_data[0]["Config"]
        assert isinstance(config, dict)
        labels = config["Labels"]
        assert isinstance(labels, dict)
        assert labels["org.opencontainers.image.version"] == "1.2.3"
        assert labels["org.opencontainers.image.authors"] == "Ada Lovelace <ada@example.com>"
        assert labels["com.example.note"] == 'say "hi" $LITERAL don\'t \\x'
        assert labels["app.kubernetes.io/name"] == "containerspec-test"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_user_creation_is_idempotent_and_fails_loudly_on_uid_conflict(
        self, base: str, distro: DistroName, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BuildError, ImageSpec

        pinned_base = _pin_e2e_image(base)
        syntax = _pin_e2e_syntax()
        idempotent_spec = (
            ImageSpec.from_registry(pinned_base, distro=distro)
            .user(uid=1050, gid=1050, name="app")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="app")
            .entrypoint([])
        )
        built = await idempotent_spec.build(
            docker_tag_factory(f"containerspec-test-user-idem-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        id_result = _docker_run(built.tag, "sh", "-c", "id -u && id -g && test -d /home/app")
        assert id_result.returncode == 0, id_result.stderr.decode()
        assert id_result.stdout.decode().splitlines() == ["1050", "1050"]

        conflict_spec = (
            ImageSpec.from_registry(pinned_base, distro=distro)
            .user(uid=1050, gid=1050, name="first")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="second")
            .entrypoint([])
        )
        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await conflict_spec.build(
                    docker_tag_factory(f"containerspec-test-user-conflict-{distro}"),
                    backend=_default_buildkit_backend(),
                    syntax=syntax,
                )
            saved_path = exc_info.value.dockerfile_path
            cause = exc_info.value.__cause__
            assert isinstance(cause, BuildError)
            assert cause.stderr and "1050" in cause.stderr
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_failed_build_redacts_echoed_env_and_arg_secrets(
        self,
        backend_name: str,
        docker_tag_factory: Callable[[str], str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildError, ImageSpec

        env_secret = f"docker-e2e-env-secret-{uuid.uuid4().hex[:10]}"
        arg_secret = f"docker-e2e-arg-secret-{uuid.uuid4().hex[:10]}"
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .env({"ENV_SECRET": env_secret})
            .arg("ARG_SECRET", arg_secret)
            .run_commands('echo "leak=$ENV_SECRET:$ARG_SECRET" >&2; exit 19')
        )

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(
                    docker_tag_factory(f"containerspec-test-redact-{backend_name}"),
                    backend=_make_backend(backend_name),
                    syntax=_e2e_syntax_for_backend(backend_name),
                )

            err = exc_info.value
            saved_path = err.dockerfile_path
            cause = err.__cause__
            assert isinstance(cause, BuildError)
            assert err.stderr is not None and "<redacted>" in err.stderr
            assert cause.stderr is not None and "<redacted>" in cause.stderr
            for secret in (env_secret, arg_secret):
                assert secret not in str(err)
                assert secret not in str(cause)
                assert secret not in (err.stderr or "")
                assert secret not in (cause.stderr or "")
            assert_no_secret_in_logs(caplog, (env_secret, arg_secret))
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "nologin_shell", "conflict_stderr"),
        [
            pytest.param(
                "debian:bookworm-slim",
                "debian",
                "/usr/sbin/nologin",
                "already exists",
                id="debian",
            ),
            pytest.param("alpine:3.20", "alpine", "/sbin/nologin", "in use", id="alpine"),
        ],
    )
    async def test_hardened_user_idempotency_and_conflict_detection(
        self,
        base: str,
        distro: DistroName,
        nologin_shell: str,
        conflict_stderr: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import BuildError, ImageSpec

        base_spec = ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
        syntax = _pin_e2e_syntax()
        created = base_spec.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/nonexistent",
            shell=nologin_shell,
        ).switch_user("root")
        idempotent_spec = created.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/nonexistent",
            shell=nologin_shell,
        ).entrypoint([])
        built = await idempotent_spec.build(
            docker_tag_factory(f"containerspec-test-hardened-user-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "id -u && id -g && getent passwd app && test ! -d /nonexistent",
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode()
        lines = check.stdout.decode().splitlines()
        assert lines[0] == "10001"
        assert lines[1] == "10001"
        passwd_fields = lines[2].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2] == "10001"
        assert passwd_fields[3] == "10001"
        assert passwd_fields[5] == "/nonexistent"
        assert passwd_fields[6] == nologin_shell

        conflict_spec = created.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/var/lib/app",
            shell=nologin_shell,
        ).entrypoint([])
        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await conflict_spec.build(
                    docker_tag_factory(f"containerspec-test-hardened-conflict-{distro}"),
                    backend=_default_buildkit_backend(),
                    syntax=syntax,
                )
            saved_path = exc_info.value.dockerfile_path
            cause = exc_info.value.__cause__
            assert isinstance(cause, BuildError)
            assert cause.stderr is not None and conflict_stderr in cause.stderr
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_custom_home_create_home_nested_and_preexisting_dir(
        self, base: str, distro: DistroName, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        base_spec = ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
        syntax = _pin_e2e_syntax()

        nested_spec = (
            base_spec.user(uid=10001, gid=10001, name="app", create_home=True, home="/srv/app/data")
            .switch_user("root")
            .user(uid=10001, gid=10001, name="app", create_home=True, home="/srv/app/data")
            .entrypoint([])
        )
        nested_built = await nested_spec.build(
            docker_tag_factory(f"containerspec-test-nested-home-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        nested_check = _docker_run(
            nested_built.tag,
            "sh",
            "-c",
            "test -d /srv/app/data "
            "&& stat -c %u:%g /srv/app/data "
            "&& touch /srv/app/data/write-ok "
            '&& printf "%s\\n" "$HOME"',
            timeout=30,
        )
        assert nested_check.returncode == 0, nested_check.stderr.decode()
        nested_lines = nested_check.stdout.decode().splitlines()
        assert nested_lines == ["10001:10001", "/srv/app/data"]

        preexisting_spec = (
            base_spec.run_commands("mkdir -p /var/lib/app")
            .user(uid=10001, gid=10001, name="app", create_home=True, home="/var/lib/app")
            .entrypoint([])
        )
        preexisting_built = await preexisting_spec.build(
            docker_tag_factory(f"containerspec-test-preexisting-home-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        preexisting_check = _docker_run(
            preexisting_built.tag,
            "sh",
            "-c",
            "stat -c %u:%g /var/lib/app && touch /var/lib/app/write-ok",
            timeout=30,
        )
        assert preexisting_check.returncode == 0, preexisting_check.stderr.decode()
        assert preexisting_check.stdout.decode().strip() == "10001:10001"

    @pytest.mark.asyncio
    async def test_env_home_aligns_cache_mount_hf_home_and_runtime_home(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .env({"HOME": "/srv/app"})
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        df = spec.to_dockerfile()
        assert "--mount=type=cache,target=/srv/app/.cache/uv,sharing=locked [" in df

        built = await spec.build(
            docker_tag_factory("containerspec-test-env-home-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert built.hf_home == "/srv/app/.cache/huggingface"
        check = _docker_run(
            built.tag,
            "python",
            "-c",
            "import os, packaging; print(os.environ['HOME'], packaging.__name__)",
            timeout=60,
        )
        assert check.returncode == 0, check.stderr.decode()
        assert check.stdout.decode().strip() == "/srv/app packaging"

    @pytest.mark.asyncio
    async def test_hardened_user_uv_pip_install_no_home_and_provisioned_home(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        python_base = ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
        syntax = _pin_e2e_syntax()
        with_python = python_base.add_python("3.12")
        no_home_spec = (
            with_python.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/nonexistent",
                shell="/usr/sbin/nologin",
            )
            .chown("/opt/venv")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        no_home_built = await no_home_spec.build(
            docker_tag_factory("containerspec-test-hardened-no-home-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert no_home_built.hf_home is None
        no_home_check = _docker_run(
            no_home_built.tag,
            "sh",
            "-c",
            "test ! -d /nonexistent && python -c \"import os, packaging; print(os.environ['HOME'], packaging.__name__)\"",
            timeout=60,
        )
        assert no_home_check.returncode == 0, no_home_check.stderr.decode()
        assert no_home_check.stdout.decode().strip() == "/nonexistent packaging"

        provisioned_spec = (
            python_base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/var/lib/app",
                shell="/usr/sbin/nologin",
            )
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        provisioned_built = await provisioned_spec.build(
            docker_tag_factory("containerspec-test-hardened-provisioned-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert provisioned_built.hf_home == "/var/lib/app/.cache/huggingface"
        provisioned_check = _docker_run(
            provisioned_built.tag,
            "python",
            "-c",
            "import os, sys, packaging; print(os.environ['HOME'], sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert provisioned_check.returncode == 0, provisioned_check.stderr.decode()
        assert (
            provisioned_check.stdout.decode().strip() == "/var/lib/app /var/lib/app/.venv packaging"
        )

        env_home_spec = (
            python_base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/nonexistent",
                shell="/usr/sbin/nologin",
            )
            .env({"HOME": "/var/lib/app"})
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        env_home_built = await env_home_spec.build(
            docker_tag_factory("containerspec-test-hardened-env-home-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert env_home_built.hf_home == "/var/lib/app/.cache/huggingface"
        env_home_check = _docker_run(
            env_home_built.tag,
            "python",
            "-c",
            "import os, sys, packaging; print(os.environ['HOME'], sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert env_home_check.returncode == 0, env_home_check.stderr.decode()
        assert env_home_check.stdout.decode().strip() == "/var/lib/app /var/lib/app/.venv packaging"

    @pytest.mark.asyncio
    async def test_dockerignore_negation_with_synthesized_ancestors_and_pruned_symlink(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        project = tmp_path / "project"
        (project / "app").mkdir(parents=True)
        (project / "web" / "public" / "brand").mkdir(parents=True)
        (project / "secrets").mkdir(parents=True)
        (project / ".dockerignore").write_text(
            "*\n!app/\n**/*.png\n!web/public/brand/*.png\n",
            encoding="utf-8",
        )
        (project / "app" / "main.py").write_text("print('ok')\n", encoding="utf-8")
        (project / "app" / "icon.png").write_bytes(b"app-png")
        (project / "web" / "public" / "brand" / "logo.png").write_bytes(b"brand-png")
        (project / "web" / "public" / "hero.png").write_bytes(b"hero-png")
        (project / "README.md").write_text("docs\n", encoding="utf-8")
        (project / "secrets" / "leak").symlink_to("/etc/passwd")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(
                str(project),
                "/app",
                ignore=load_dockerignore(project / ".dockerignore"),
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-dockerignore-negation"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        check = _docker_run(
            built.tag,
            "sh",
            "-c",
            " && ".join(
                [
                    "test -f /app/app/main.py",
                    "test -f /app/web/public/brand/logo.png",
                    "test ! -e /app/app/icon.png",
                    "test ! -e /app/web/public/hero.png",
                    "test ! -e /app/README.md",
                    "test ! -e /app/secrets",
                    "cat /app/web/public/brand/logo.png",
                ]
            ),
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode()
        assert check.stdout == b"brand-png"

    def test_to_dockerfile_syntax_none_builds_with_buildkit(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).apk_install("jq").entrypoint([])
        )
        df = spec.to_dockerfile(syntax=None)
        assert "# syntax=" not in df
        assert "--mount=type=cache" in df

        (tmp_path / "Dockerfile").write_text(df, encoding="utf-8")
        repo = docker_tag_factory("containerspec-test-syntax-none")
        tag = f"{repo}:latest"
        cmd = ["docker", "buildx", "build"]
        builder = os.environ.get("BUILDX_BUILDER")
        if builder:
            cmd.extend(["--builder", builder])
        cmd.extend(["--load", "-t", tag, str(tmp_path)])
        build_result = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert build_result.returncode == 0, build_result.stderr.decode(errors="replace")

        run_result = _docker_run(tag, "jq", "--version", timeout=30)
        assert run_result.returncode == 0, run_result.stderr.decode()
        assert b"jq-" in run_result.stdout


class TestReusableAndSystemUserAccounts:
    """Real-Docker checks for reused (``on_conflict="reuse"``) and system accounts.

    Every case builds through ``ImageSpec.build()`` and the default BuildKit
    backend, then inspects the running image, so real shadow-utils and BusyBox
    behaviour, the emitted ``USER``/``ENV HOME`` directives, and ``BuiltImage``
    metadata are verified instead of the rendered Dockerfile.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "base",
        [
            pytest.param("node:22-slim", id="node"),
            pytest.param("ubuntu:24.04", id="ubuntu"),
        ],
    )
    async def test_default_user_creation_fails_closed_on_a_preoccupied_uid_gid(
        self, base: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base))
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        error = await _build_failing(
            spec, docker_tag_factory("containerspec-test-user-uid-conflict")
        )

        assert error.stderr is not None
        assert "GID '1000' already exists" in error.stderr

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "existing_name", "existing_home"),
        [
            pytest.param("node:22-slim", "node", "/home/node", id="node"),
            pytest.param("ubuntu:24.04", "ubuntu", "/home/ubuntu", id="ubuntu"),
        ],
    )
    @pytest.mark.parametrize(
        "create_home",
        [
            pytest.param(True, id="create-home"),
            pytest.param(False, id="no-create-home"),
        ],
    )
    async def test_reusing_a_preoccupied_uid_gid_builds_a_runnable_account(
        self,
        base: str,
        existing_name: str,
        existing_home: str,
        create_home: bool,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base))
            .user(
                uid=1000,
                gid=1000,
                name="app",
                create_home=create_home,
                on_conflict="reuse",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == ("/home/app/.cache/huggingface" if create_home else None)

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd 1000; getent group 1000',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "1000"
        assert lines[1] == "1000"
        assert lines[2] == "/home/app"
        passwd_fields = lines[3].split(":")
        assert passwd_fields[0] == existing_name
        assert passwd_fields[2:4] == ["1000", "1000"]
        assert passwd_fields[5] == existing_home
        group_fields = lines[4].split(":")
        assert group_fields[0] == existing_name
        assert group_fields[2] == "1000"

        if create_home:
            home_check = _docker_run(
                built.tag,
                "sh",
                "-c",
                "stat -c %u:%g /home/app && touch /home/app/writable "
                "&& ! getent passwd app && ! getent group app",
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout.decode().strip() == "1000:1000"
        else:
            home_check = _docker_run(
                built.tag,
                "sh",
                "-c",
                "test ! -e /home/app && ! getent passwd app && ! getent group app",
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout == b""

    @pytest.mark.asyncio
    async def test_busybox_reuses_an_existing_gid_under_its_group_name(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .user(uid=10001, gid=100, name="app", on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse-gid"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 10001
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; id -gn; printf "%s\\n" "$HOME"; getent passwd app; getent group 100',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "10001"
        assert lines[1] == "100"
        assert lines[2] == "users"
        assert lines[3] == "/home/app"
        passwd_fields = lines[4].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2:4] == ["10001", "100"]
        assert passwd_fields[5] == "/home/app"
        group_fields = lines[5].split(":")
        assert group_fields[0] == "users"
        assert group_fields[2] == "100"

        home_check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "stat -c %u:%g /home/app && touch /home/app/writable && ! getent group app",
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "10001:100"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "create_home", "home"),
        [
            pytest.param("python:3.12-slim", "debian", True, "/home/app", id="debian-create-home"),
            pytest.param(
                "python:3.12-slim", "debian", False, "/nonexistent", id="debian-no-create-home"
            ),
            pytest.param("alpine:3.20", "alpine", True, "/home/app", id="alpine-create-home"),
            pytest.param(
                "alpine:3.20", "alpine", False, "/nonexistent", id="alpine-no-create-home"
            ),
        ],
    )
    async def test_system_account_builds_with_real_system_tools(
        self,
        base: str,
        distro: DistroName,
        create_home: bool,
        home: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
            .user(uid=999, gid=998, name="app", system=True, create_home=create_home, home=home)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-user"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 999
        assert built.hf_home == (f"{home}/.cache/huggingface" if create_home else None)

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd app; getent group app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "999"
        assert lines[1] == "998"
        assert lines[2] == home
        passwd_fields = lines[3].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2:4] == ["999", "998"]
        assert passwd_fields[5] == home
        group_fields = lines[4].split(":")
        assert group_fields[0] == "app"
        assert group_fields[2] == "998"

        if create_home:
            home_check = _docker_run(
                built.tag, "sh", "-c", f"stat -c %u:%g {home} && touch {home}/writable"
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout.decode().strip() == "999:998"
        else:
            home_check = _docker_run(built.tag, "sh", "-c", f"test ! -e {home}")
            assert home_check.returncode == 0, home_check.stderr.decode()

    @pytest.mark.asyncio
    async def test_system_reuse_creates_a_fresh_system_account(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=999, gid=998, name="app", system=True, on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-reuse-new"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 999
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd app; getent group app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "999"
        assert lines[1] == "998"
        assert lines[2] == "/home/app"
        assert lines[3].split(":")[0] == "app"
        assert lines[3].split(":")[2:4] == ["999", "998"]
        assert lines[4].split(":")[0] == "app"
        assert lines[4].split(":")[2] == "998"

        home_check = _docker_run(
            built.tag, "sh", "-c", "stat -c %u:%g /home/app && touch /home/app/writable"
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "999:998"

    @pytest.mark.asyncio
    async def test_system_reuse_accepts_an_existing_regular_account(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .user(uid=1000, gid=1000, name="app", system=True, on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-reuse-existing"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd 1000; ! getent passwd app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "1000"
        assert lines[1] == "1000"
        assert lines[2] == "/home/app"
        assert lines[3].split(":")[0] == "node"
        assert lines[3].split(":")[5] == "/home/node"

        home_check = _docker_run(
            built.tag, "sh", "-c", "stat -c %u:%g /home/app && touch /home/app/writable"
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "1000:1000"

    @pytest.mark.asyncio
    async def test_deferred_reuse_activates_the_account_by_numeric_id(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .env({"HOME": "/home/app"})
            .switch_user("1000:1000")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse-deferred"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == "/home/app/.cache/huggingface"

        result = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; stat -c %u:%g /home/app; '
            "touch /home/app/writable && echo writable && ! getent passwd app",
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == [
            "1000",
            "1000",
            "/home/app",
            "1000:1000",
            "writable",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "uid", "gid", "name", "shell", "expected_error"),
        [
            pytest.param(
                "node:22-slim",
                None,
                1000,
                2000,
                "app",
                None,
                "user node already owns uid 1000 with gid 1000, but this spec requires gid 2000",
                id="uid-with-wrong-gid",
            ),
            pytest.param(
                "alpine:3.20",
                "alpine",
                406,
                100,
                "guest",
                None,
                "user guest already exists with uid 405, but this spec requires uid 406",
                id="name-with-wrong-uid",
            ),
            pytest.param(
                "node:22-slim",
                None,
                2000,
                2000,
                "node",
                None,
                "group node already exists with gid 1000, but this spec requires gid 2000",
                id="name-with-wrong-gid",
            ),
            pytest.param(
                "ubuntu:24.04",
                None,
                1000,
                1000,
                "app",
                "/bin/sh",
                "already owns uid 1000 with shell /bin/bash, but this spec requires shell /bin/sh",
                id="shell-mismatch",
            ),
        ],
    )
    async def test_reuse_fails_closed_on_an_existing_identity_conflict(
        self,
        base: str,
        distro: DistroName | None,
        uid: int,
        gid: int,
        name: str,
        shell: str | None,
        expected_error: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
            .user(uid=uid, gid=gid, name=name, shell=shell, on_conflict="reuse")
            .entrypoint([])
        )
        error = await _build_failing(spec, docker_tag_factory("containerspec-test-user-mismatch"))

        assert error.stderr is not None
        assert expected_error in error.stderr


class TestStopsignalAndShell:
    """Real builds verifying STOPSIGNAL/SHELL config and built-in POSIX insulation."""

    @pytest.mark.asyncio
    async def test_stopsignal_and_shell_are_recorded_in_the_image_config(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .stopsignal("SIGQUIT")
            .shell(["/bin/false"])
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-stopsignal-shell"),
            syntax=_pin_e2e_syntax(),
        )

        config = _docker_inspect(built.tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "SIGQUIT"
        assert config["Shell"] == ["/bin/false"]

    @pytest.mark.asyncio
    async def test_built_in_posix_layers_run_after_a_non_posix_shell(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .stopsignal(9)
            .shell(["/bin/false"])
            .user(uid=1000, gid=1000, name="app")
            .chown("/data")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-shell-insulation"),
            syntax=_pin_e2e_syntax(),
        )

        config = _docker_inspect(built.tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "9"
        result = _docker_run(
            built.tag, "sh", "-c", 'id -u && id -g && stat -c "%u:%g" /data', timeout=30
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["1000", "1000", "1000:1000"]

    @pytest.mark.asyncio
    async def test_inherited_shell_still_insulates_child_stage_layers(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        parent = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .shell(["/bin/false"])
            .user(uid=1000, gid=1000, name="app")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(parent).chown("/data").entrypoint([])
        built = await child.build(
            docker_tag_factory("containerspec-test-inherited-shell"),
            syntax=_pin_e2e_syntax(),
        )

        result = _docker_run(built.tag, "sh", "-c", 'id -u && stat -c "%u:%g" /data', timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["1000", "1000:1000"]


class TestRunScriptBuild:
    """Real builds executing multiline scripts across both rendering backends.

    BuildKit renders a heredoc and the classic builder receives the same body as
    a shell argument. Execution cases run on both engines; BuildKit-only mount
    and shebang cases run separately.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_multiline_script_executes_as_one_shell_program(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_script(
                "first=one\n"
                "second=two\n"
                'printf "%s\\n" "$first" "$second" > /etc/run-script.txt\n'
                "# a comment inside the body\n"
                'printf "unchained\\n" >> /etc/run-script.txt\n'
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["one", "two", "unchained"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_body_may_carry_its_own_heredoc_terminator(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_script(
                "cat <<EOF > /etc/run-script-nested.txt\n"
                "inner\n"
                "EOF\n"
                'printf "outer\\n" >> /etc/run-script-nested.txt\n'
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-nested"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-nested.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["inner", "outer"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_python_interpreter_reads_the_script_from_stdin(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("python:3.12-slim")
            )
            .run_script(
                "import sys\n"
                "from pathlib import Path\n"
                "major, minor = sys.version_info[:2]\n"
                "Path('/etc/run-script-python.txt').write_text(f'{major}.{minor}')\n",
                shell="python3",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-python"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-python.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "3.12"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_shell_argv_applies_its_flags(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("alpine:3.20")
            )
            .run_script(
                'printf "%s\\n" "$-" > /etc/run-script-flags.txt\n',
                shell=["/bin/sh", "-eu"],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-flags"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-flags.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        flags = result.stdout.decode().strip()
        assert "e" in flags
        assert "u" in flags

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_active_shell_layer_applies_to_the_script(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # A SHELL directive must end with the flag that consumes the command
        # (``-c``), which is what both backends append the script to.
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .shell(["/bin/sh", "-eu", "-c"])
            .run_script('printf "%s\\n" "$-" > /etc/run-script-active-shell.txt\n')
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-active-shell"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-active-shell.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        flags = result.stdout.decode().strip()
        assert "e" in flags
        assert "u" in flags

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_interpreter_overrides_an_active_shell(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("python:3.12-slim")
            )
            .shell(["/bin/bash", "-ec"])
            .run_script(
                "from pathlib import Path\n"
                "Path('/etc/run-script-override.txt').write_text('override-ok')\n",
                shell="python3",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-override"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-override.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "override-ok"

    @pytest.mark.asyncio
    async def test_cache_mount_is_writable_by_the_active_user_in_a_script(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import CacheMount, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .run_script(
                "set -eu\n"
                "mkdir -p /var/cache/app\n"
                "printf 'cached\\n' > /var/cache/app/marker\n"
                "cat /var/cache/app/marker > /home/app/script-ran\n",
                mounts=[CacheMount("/var/cache/app")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-mount"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # The script copies the cache-mount marker into /home/app/script-ran as
        # positive proof the body executed as uid 1000 and could write the
        # mounted cache; /var/cache/app/marker itself stays absent from the image.
        ran = _docker_run(built.tag, "cat", "/home/app/script-ran", timeout=30)
        assert ran.returncode == 0, ran.stderr.decode()
        assert ran.stdout.decode() == "cached\n"

        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /var/cache/app/marker")
        assert leftover.returncode == 0, leftover.stderr.decode()

    @pytest.mark.asyncio
    async def test_buildkit_executes_a_shebang_script_with_its_interpreter(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .run_script(
                "#!/usr/bin/env python3\n"
                "from pathlib import Path\n"
                "Path('/etc/run-script-shebang.txt').write_text('shebang-ok')\n"
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-shebang"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-shebang.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "shebang-ok"


class TestPresentationFormattingBuild:
    """A committed header/comments=False Dockerfile parsed and built by real BuildKit.

    ``build()`` never forwards presentation options, so this renders the file the
    way a caller committing it would and hands it straight to
    ``docker buildx build``. BuildKit must accept the assembled leading comment
    block, the suppressed layer annotations, and the remaining ``#``/``#!`` lines
    inside a heredoc body.
    """

    def test_assembled_header_and_suppressed_comments_build_and_run(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        base = _pin_e2e_image("python:3.12-slim")
        syntax = _pin_e2e_syntax()
        spec = (
            ImageSpec.from_registry(base)
            .run_script(
                "#!/usr/bin/env python3\n"
                "from pathlib import Path\n"
                "Path('/etc/assembled-shebang.txt').write_text('shebang-ok')\n"
            )
            # A SHELL directive only affects later instructions, so the shebang
            # script above still runs under the default shell.
            .shell(["/bin/sh", "-eu", "-c"])
            .stopsignal("SIGTERM")
            .run_script(
                "# a comment inside the heredoc body\n"
                "first=one\n"
                "second=two\n"
                'printf "%s\\n" "$first" "$second" > /etc/assembled-script.txt\n'
            )
            .entrypoint([])
        )
        dockerfile = spec.to_dockerfile(
            syntax=syntax,
            header=["DO NOT EDIT - generated by containerspec", "Source: app/spec.py"],
            comments=False,
        )
        assert dockerfile.startswith(
            f"# syntax={syntax}\n"
            "# DO NOT EDIT - generated by containerspec\n"
            "# Source: app/spec.py\n"
            "\n"
            f"FROM {base}\n"
        )
        assert "# run_script(" not in dockerfile
        assert "# stopsignal" not in dockerfile
        assert "# a comment inside the heredoc body" in dockerfile

        (tmp_path / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        tag = docker_tag_factory("containerspec-test-presentation")
        built = _buildx_build_rendered_dockerfile(
            context=tmp_path, dockerfile=tmp_path / "Dockerfile", tag=tag
        )
        assert built.returncode == 0, built.stderr.decode()

        config = _docker_inspect(tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "SIGTERM"
        assert config["Shell"] == ["/bin/sh", "-eu", "-c"]

        shebang = _docker_run(tag, "cat", "/etc/assembled-shebang.txt", timeout=30)
        assert shebang.returncode == 0, shebang.stderr.decode()
        assert shebang.stdout.decode().strip() == "shebang-ok"

        script = _docker_run(tag, "cat", "/etc/assembled-script.txt", timeout=30)
        assert script.returncode == 0, script.stderr.decode()
        assert script.stdout.decode().splitlines() == ["one", "two"]


class TestCopyParentsBuildkitSemantics:
    """Real Docker BuildKit builds for ``Copy(parents=True)``.

    The syntax frontend is pinned to ``docker/dockerfile:1.20``, the first
    stable frontend for ``COPY --parents``. Every assertion inspects the files
    inside the built image, never the rendered Dockerfile.
    """

    # Same-basename manifests, a nested directory tree, and a filename Docker's
    # glob parser would treat as a character class. Workspace paths double as
    # image paths under ``/app/``, so the expected contents stay one mapping.
    _MONOREPO_FILES: ClassVar[Mapping[str, str]] = {
        "packages/a/pyproject.toml": "[project]\nname = 'a'\n",
        "packages/b/pyproject.toml": "[project]\nname = 'b'\n",
        "src/main.py": "print('hello from main')\n",
        "src/lib/util.py": "VALUE = 'util'\n",
        "[draft].txt": "draft notes\n",
    }
    _IMAGE_FILES: ClassVar[Mapping[str, str]] = {
        f"/app/{path}": content for path, content in _MONOREPO_FILES.items()
    }

    @classmethod
    def _write_monorepo_workspace(cls, root: Path) -> None:
        for path, content in cls._MONOREPO_FILES.items():
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")

    @staticmethod
    def _monorepo_spec(base: ImageSpec) -> ImageSpec:
        return (
            base.copy(
                ["packages/a/pyproject.toml", "packages/b/pyproject.toml"],
                "/app/",
                parents=True,
            )
            .copy("src", "/app/", parents=True)
            .copy("[draft].txt", "/app/", parents=True)
            .entrypoint([])
        )

    @classmethod
    def _assert_preserved_image_contents(cls, tag: str) -> None:
        """Every copied source sits at its preserved relative path, bytes intact."""
        for path, content in cls._IMAGE_FILES.items():
            result = _docker_run(tag, "cat", path, timeout=30)
            assert result.returncode == 0, f"{path}: {result.stderr.decode(errors='replace')}"
            assert result.stdout.decode() == content, path
        leak = _docker_run(tag, "find", "/app", "-name", "ctx_*", timeout=30)
        assert leak.returncode == 0, leak.stderr.decode(errors="replace")
        assert leak.stdout.decode().strip() == "", leak.stdout.decode()

    @pytest.mark.asyncio
    async def test_copy_parents_directory_modes_match_a_raw_buildx_build(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        (repo / "packages" / "a").mkdir(parents=True)
        (repo / "packages").chmod(0o701)
        (repo / "packages" / "a").chmod(0o700)
        (repo / "packages" / "a" / "pyproject.toml").write_text("name = 'a'\n")
        syntax = _pin_e2e_image("docker/dockerfile:1.20")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("packages/a/", "/app/", parents=True)
            .entrypoint([])
        )

        staged = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-staged-modes"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        raw_tag = docker_tag_factory("containerspec-test-copy-parents-raw-modes")
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(spec.to_dockerfile(syntax=syntax))
        raw = _buildx_build_rendered_dockerfile(context=repo, dockerfile=dockerfile, tag=raw_tag)
        assert raw.returncode == 0, raw.stderr.decode(errors="replace")

        for path in ("/app/packages", "/app/packages/a"):
            staged_mode = _docker_run(staged.tag, "stat", "-c", "%a", path)
            raw_mode = _docker_run(raw_tag, "stat", "-c", "%a", path)
            assert staged_mode.returncode == 0, staged_mode.stderr.decode(errors="replace")
            assert raw_mode.returncode == 0, raw_mode.stderr.decode(errors="replace")
            assert staged_mode.stdout == raw_mode.stdout, path

    @pytest.mark.asyncio
    async def test_copy_parents_repo_relative_build_preserves_monorepo_paths(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        spec = self._monorepo_spec(
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
        )

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-repo-relative"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        self._assert_preserved_image_contents(built.tag)

    @pytest.mark.asyncio
    async def test_copy_parents_synthetic_fallback_build_strips_the_pivot_prefix(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        # No context root: every source stages under a synthetic ctx_<sha256>
        # prefix, and BuildKit strips it at the /./ pivot so the image keeps
        # only the preserved relative paths.
        monkeypatch.chdir(repo)
        spec = self._monorepo_spec(ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")))

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-fallback"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        self._assert_preserved_image_contents(built.tag)

    @pytest.mark.asyncio
    async def test_copy_parents_manifest_layer_cache_survives_a_source_only_edit(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        # BuildKit's cache outlives this test. Unique manifest bytes prevent
        # earlier runs from supplying the markers this cache check compares.
        cache_namespace = uuid.uuid4().hex
        (repo / "packages" / "b" / "pyproject.toml").write_text(
            f"[project]\nname = 'b-{cache_namespace}'\n", encoding="utf-8"
        )
        (repo / "app").mkdir()
        (repo / "app" / "main.py").write_text("print('v1')\n", encoding="utf-8")
        base = _pin_e2e_image("alpine:3.20")
        syntax = _pin_e2e_image("docker/dockerfile:1.20")

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base, context_dir=repo)
                .copy(
                    ["packages/a/pyproject.toml", "packages/b/pyproject.toml"],
                    "/app/",
                    parents=True,
                )
                .run_commands(_CACHE_MARKER_COMMAND)
                .copy("app/main.py", "/app/bin/main.py")
                .entrypoint([])
            )

        def read_marker(tag: str) -> str:
            result = _docker_run(tag, "cat", "/etc/cache-marker", timeout=30)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            marker = result.stdout.strip()
            assert len(marker) == 32, marker
            return marker.decode()

        backend = _default_buildkit_backend()
        cold = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-cold"),
            backend=backend,
            syntax=syntax,
        )

        # A source-only edit sits below the marker layer, so an equal marker
        # proves the COPY --parents manifest layer and the install marker were
        # both replayed from cache.
        (repo / "app" / "main.py").write_text("print('v2')\n", encoding="utf-8")
        warm = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-warm"),
            backend=backend,
            syntax=syntax,
        )
        assert read_marker(warm.tag) == read_marker(cold.tag), (
            "a source-only edit invalidated the COPY --parents manifest layer"
        )

        # Editing one workspace manifest must invalidate that layer and rerun
        # the marker.
        (repo / "packages" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'a-edited'\n", encoding="utf-8"
        )
        rebuilt = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-rebuilt"),
            backend=backend,
            syntax=syntax,
        )
        assert read_marker(rebuilt.tag) != read_marker(cold.tag), (
            "editing a copied manifest did not invalidate the COPY --parents layer"
        )


class TestBuildkitCopyChmodAndMounts:
    """Real BuildKit builds for ``COPY --chmod``, cache mounts, bind mounts, and secret mounts.

    Secrets have no ``build(secrets=...)`` forwarding by design: a ``SecretMount``
    is rendered into the Dockerfile and the caller passes the secret to the
    builder on the command line, which is what these tests exercise.
    """

    @pytest.mark.asyncio
    async def test_copy_chmod_sets_the_mode_and_keeps_the_file_executable(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        source = tmp_path / "run.sh"
        source.write_text("#!/bin/sh\necho chmod-ok\n")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(str(source), "/usr/local/bin/run.sh", chmod="755")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-chmod"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        mode = _docker_run(built.tag, "stat", "-c", "%a", "/usr/local/bin/run.sh", timeout=30)
        assert mode.returncode == 0, mode.stderr.decode()
        assert mode.stdout.decode().strip() == "755"

        executed = _docker_run(built.tag, "/usr/local/bin/run.sh", timeout=30)
        assert executed.returncode == 0, executed.stderr.decode()
        assert executed.stdout.decode().strip() == "chmod-ok"

    @pytest.mark.asyncio
    async def test_cache_mount_is_writable_by_the_non_root_build_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import CacheMount, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .run_commands(
                "echo cached > /var/cache/app/marker",
                "test -s /var/cache/app/marker",
                mounts=[CacheMount("/var/cache/app")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-cache-mount"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # The RUN succeeded as uid 1000, so the mount was owned by that user; a
        # root-owned mount would have failed the build with EACCES.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /var/cache/app/marker")
        assert leftover.returncode == 0, leftover.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_reads_a_host_context_file_without_baking_it_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        lock = tmp_path / "uv.lock"
        lock.write_text("lock-version = 1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                "if printf 'unexpected-write\\n' > /app/uv.lock 2>/dev/null; then "
                "echo 'host bind was writable' >&2; exit 1; fi && "
                "grep -q 'lock-version = 1' /app/uv.lock && "
                "printf 'host-bind-ok\\n' > /etc/bind-mount-host.txt",
                mounts=[BindMount("/app/uv.lock", source=str(lock))],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-host"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-host.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "host-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_reads_a_repository_relative_source_without_baking_it_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "uv.lock").write_text("repo-lock-version = 2\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .run_commands(
                "grep -q 'repo-lock-version = 2' /app/uv.lock && "
                "printf 'repo-bind-ok\\n' > /etc/bind-mount-repo.txt",
                mounts=[BindMount("/app/uv.lock", source="uv.lock")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-repo"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-repo.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "repo-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_relative_target_uses_the_active_workdir(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        lock = tmp_path / "uv.lock"
        lock.write_text("relative-target-ok\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .workdir("/app")
            .run_commands(
                "grep -q 'relative-target-ok' uv.lock && "
                "printf 'relative-bind-ok\\n' > /etc/bind-mount-relative.txt",
                mounts=[BindMount("uv.lock", source=str(lock))],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-relative"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-relative.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "relative-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_from_image_reads_a_file_without_baking_it_into_the_image(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        spec = (
            ImageSpec.from_registry(base)
            .run_commands(
                "grep -q 'Alpine Linux' /image-assets/etc/os-release && "
                "printf 'image-bind-ok\\n' > /etc/bind-mount-image.txt",
                mounts=[
                    BindMount(
                        "/image-assets/etc/os-release",
                        source="/etc/os-release",
                        from_image=base,
                    )
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-image"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-image.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "image-bind-ok"

        baked = _docker_run(
            built.tag, "sh", "-c", "test ! -e /image-assets/etc/os-release", timeout=30
        )
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_from_stage_reads_an_artifact_without_baking_it_into_the_image(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        builder = (
            ImageSpec.from_registry(base)
            .run_commands("mkdir -p /srv && printf 'stage-artifact\\n' > /srv/artifact.txt")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(base, stage_name="runtime")
            .run_commands(
                'test "$(cat /srv/artifact.txt)" = stage-artifact && '
                "printf 'stage-bind-ok\\n' > /etc/bind-mount-stage.txt",
                mounts=[
                    BindMount("/srv/artifact.txt", source="/srv/artifact.txt", from_stage=builder)
                ],
            )
            .entrypoint([])
        )
        built = await runtime.build(
            docker_tag_factory("containerspec-test-bind-mount-stage"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-stage.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "stage-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /srv/artifact.txt", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_rw_bind_mount_allows_writes_without_baking_the_source_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        (scratch / "seed.txt").write_text("seed\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                "printf 'written-during-run\\n' > /scratch/written.txt && "
                'test "$(cat /scratch/written.txt)" = written-during-run && '
                "printf 'rw-bind-ok\\n' > /etc/bind-mount-rw.txt",
                mounts=[BindMount("/scratch", source=str(scratch), rw=True)],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-rw"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-rw.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "rw-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /scratch", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()
        assert not (scratch / "written.txt").exists()
        assert (scratch / "seed.txt").read_text(encoding="utf-8") == "seed\n"

    def test_secret_mount_is_available_to_the_run_and_absent_from_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, SecretMount

        context = tmp_path / "context"
        context.mkdir()
        secret_file = tmp_path / "build_token.txt"
        secret_file.write_text("containerspec-e2e-secret")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                'test "$(cat /run/secrets/build_token)" = "containerspec-e2e-secret"',
                mounts=[SecretMount("build_token", required=True)],
            )
            .entrypoint([])
        )
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(spec.to_dockerfile(syntax=_pin_e2e_syntax()))
        tag = docker_tag_factory("containerspec-test-secret-mount")
        cmd = ["docker", "buildx", "build"]
        builder = os.environ.get("BUILDX_BUILDER")
        if builder:
            cmd.extend(["--builder", builder])
        cmd.extend(
            [
                "--output",
                "type=docker",
                "--tag",
                tag,
                "--secret",
                f"id=build_token,src={secret_file}",
                "-f",
                str(dockerfile_path),
                str(context),
            ]
        )

        build = subprocess.run(cmd, capture_output=True, timeout=300, check=False)  # noqa: S603
        assert build.returncode == 0, build.stderr.decode(errors="replace")

        leaked = _docker_run(tag, "sh", "-c", "test ! -e /run/secrets/build_token")
        assert leaked.returncode == 0, leaked.stderr.decode()


_UV_LOCAL_PROJECT_PYPROJECT = """\
[project]
name = "demo"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["six==1.17.0"]

[build-system]
# uv 0.13.13 embeds this backend, so the second sync builds the local package
# without downloading a build backend from the index.
requires = ["uv_build>=0.13.13,<0.14"]
build-backend = "uv_build"

[tool.uv.build-backend]
# Flat layout: uv's default cache keys track manifests and a top-level src/
# directory, so editing demo/__init__.py alone leaves the cached wheel key
# unchanged and reproduces stale-wheel reuse on a cached second sync.
module-root = ""
"""

_UV_LOCAL_PROJECT_LOCK = """\
version = 1
revision = 5
requires-python = ">=3.12"

[[package]]
name = "demo"
version = "0.1.0"
source = { editable = "." }
dependencies = [
    { name = "six" },
]

[package.metadata]
requires-dist = [{ name = "six", specifier = "==1.17.0" }]

[[package]]
name = "six"
version = "1.17.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/94/e7/b2c673351809dca68a0e064b6af791aa332cf192da575fd474ed7d6f16a2/six-1.17.0.tar.gz", hash = "sha256:ff70335d468e7eb6ec65b95b99d3a2836546063f63acc5171de367e834932a81", size = 34031, upload-time = "2024-12-04T17:35:28.174Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/b7/ce/149a00dd41f10bc29e5921b496af8b574d8413afcd5e30dfa0ed46c2cc5e/six-1.17.0-py2.py3-none-any.whl", hash = "sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274", size = 11050, upload-time = "2024-12-04T17:35:26.475Z" },
]
"""


def _write_uv_local_project(root: Path, *, value: str) -> Path:
    """Write a buildable flat-layout ``demo`` package exporting ``value``."""
    _write_project_files(
        root,
        {"pyproject.toml": _UV_LOCAL_PROJECT_PYPROJECT, "uv.lock": _UV_LOCAL_PROJECT_LOCK},
    )
    module = root / "demo" / "__init__.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(f'VALUE = "{value}"\n', encoding="utf-8")
    return root


_UV_SYNC_PROJECT_FILES: dict[str, str] = {
    "pyproject.toml": """\
[project]
name = "app"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["six==1.17.0"]

[dependency-groups]
dev = ["iniconfig==2.1.0"]
""",
    "uv.lock": """\
version = 1
revision = 5
requires-python = ">=3.12"

[[package]]
name = "app"
version = "0.1.0"
source = { virtual = "." }
dependencies = [
    { name = "six" },
]

[package.dev-dependencies]
dev = [
    { name = "iniconfig" },
]

[package.metadata]
requires-dist = [{ name = "six", specifier = "==1.17.0" }]

[package.metadata.requires-dev]
dev = [{ name = "iniconfig", specifier = "==2.1.0" }]

[[package]]
name = "iniconfig"
version = "2.1.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/f2/97/ebf4da567aa6827c909642694d71c9fcf53e5b504f2d96afea02718862f3/iniconfig-2.1.0.tar.gz", hash = "sha256:3abbd2e30b36733fee78f9c7f7308f2d0050e88f0087fd25c2645f63c773e1c7", size = 4793, upload-time = "2025-03-19T20:09:59.721Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/2c/e1/e6716421ea10d38022b952c159d5161ca1193197fb744506875fbb87ea7b/iniconfig-2.1.0-py3-none-any.whl", hash = "sha256:9deba5723312380e77435581c6bf4935c94cbfab9b1ed33ef8d238ea168eb760", size = 6050, upload-time = "2025-03-19T20:10:01.071Z" },
]

[[package]]
name = "six"
version = "1.17.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/94/e7/b2c673351809dca68a0e064b6af791aa332cf192da575fd474ed7d6f16a2/six-1.17.0.tar.gz", hash = "sha256:ff70335d468e7eb6ec65b95b99d3a2836546063f63acc5171de367e834932a81", size = 34031, upload-time = "2024-12-04T17:35:28.174Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/b7/ce/149a00dd41f10bc29e5921b496af8b574d8413afcd5e30dfa0ed46c2cc5e/six-1.17.0-py2.py3-none-any.whl", hash = "sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274", size = 11050, upload-time = "2024-12-04T17:35:26.475Z" },
]
""",
}

_PNPM_PROJECT_FILES: dict[str, str] = {
    "package.json": """\
{
  "name": "app",
  "version": "0.1.0",
  "private": true,
  "dependencies": {
    "is-number": "7.0.0"
  },
  "devDependencies": {
    "is-odd": "3.0.1"
  }
}
""",
    "pnpm-lock.yaml": """\
lockfileVersion: '9.0'

settings:
  autoInstallPeers: true
  excludeLinksFromLockfile: false

importers:

  .:
    dependencies:
      is-number:
        specifier: 7.0.0
        version: 7.0.0
    devDependencies:
      is-odd:
        specifier: 3.0.1
        version: 3.0.1

packages:

  is-number@6.0.0:
    resolution: {integrity: sha512-Wu1VHeILBK8KAWJUAiSZQX94GmOE45Rg6/538fKwiloUu21KncEkYGPqob2oSZ5mUT73vLGrHQjKw3KMPwfDzg==}
    engines: {node: '>=0.10.0'}

  is-number@7.0.0:
    resolution: {integrity: sha512-41Cifkg6e8TylSpdtTpeLVMqvSBEVzTttHvERD741+pnZ8ANv0004MRL43QKPDlK9cGvNp6NZWZUBlbGXYxxng==}
    engines: {node: '>=0.12.0'}

  is-odd@3.0.1:
    resolution: {integrity: sha512-CQpnWPrDwmP1+SMHXZhtLtJv90yiyVfluGsX5iNCVkrhQtU3TQHsUWPG9wkdk9Lgd5yNpAg9jQEo90CBaXgWMA==}
    engines: {node: '>=4'}

snapshots:

  is-number@6.0.0: {}

  is-number@7.0.0: {}

  is-odd@3.0.1:
    dependencies:
      is-number: 6.0.0
""",
}


_UV_WORKSPACE_MEMBER_PYPROJECT = """\
[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.12"

[build-system]
# uv 0.13.13 embeds this backend, so a non-editable workspace install builds
# each member without downloading a build backend from the index.
requires = ["uv_build>=0.13.13,<0.14"]
build-backend = "uv_build"
"""

_UV_WORKSPACE_PROJECT_FILES: dict[str, str] = {
    # A virtual workspace root carries no project of its own; uv installs every
    # member by default, so the selections below narrow that set.
    "pyproject.toml": """\
[tool.uv.workspace]
members = ["member-a", "member-b"]
""",
    "uv.lock": """\
version = 1
revision = 5
requires-python = ">=3.12"

[manifest]
members = [
    "member-a",
    "member-b",
]

[[package]]
name = "member-a"
version = "0.1.0"
source = { editable = "member-a" }

[[package]]
name = "member-b"
version = "0.1.0"
source = { editable = "member-b" }
""",
    "member-a/pyproject.toml": _UV_WORKSPACE_MEMBER_PYPROJECT.format(name="member-a"),
    "member-b/pyproject.toml": _UV_WORKSPACE_MEMBER_PYPROJECT.format(name="member-b"),
}


def _write_uv_workspace_project(root: Path) -> Path:
    """Write an offline two-member virtual workspace with one module per member."""
    _write_project_files(root, _UV_WORKSPACE_PROJECT_FILES)
    for member, value in (("member-a", "a"), ("member-b", "b")):
        module = root / member / "src" / member.replace("-", "_") / "__init__.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(f'VALUE = "{value}"\n', encoding="utf-8")
    return root


def _write_project_files(root: Path, files: Mapping[str, str]) -> Path:
    """Write a project's lockfile inputs into ``root`` and return it."""
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _assert_pnpm_lockfile_install(built_tag: str, *, home: str) -> None:
    """Assert a real pnpm lockfile install is usable and keeps its store out of the image."""
    installed = _docker_run(
        built_tag,
        "sh",
        "-c",
        "cd /app && node -e \"console.log(require('is-number')(42))\"",
        timeout=60,
    )
    assert installed.returncode == 0, installed.stderr.decode(errors="replace")
    assert installed.stdout.decode().strip() == "true"

    # --prod ran without the devDependencies from the same lockfile.
    dev_dependency = _docker_run(built_tag, "sh", "-c", "cd /app && node -e \"require('is-odd')\"")
    assert dev_dependency.returncode != 0
    assert "Cannot find module 'is-odd'" in dev_dependency.stderr.decode(errors="replace")

    version = _docker_run(built_tag, "pnpm", "--version", timeout=60)
    assert version.returncode == 0, version.stderr.decode(errors="replace")
    assert version.stdout.decode().strip() == "9.12.3"

    # The store lives only in the BuildKit cache mount, never under PNPM_HOME or
    # the active home, npm's bootstrap cache stays in its own mount, and the
    # bind-mounted project files never enter the image.
    leftover = _docker_run(
        built_tag,
        "sh",
        "-c",
        f"test ! -e {home}/.local/share/pnpm/store && test ! -e /opt/pnpm/store && "
        f"test ! -e {home}/.npm/_cacache && "
        "test ! -e /app/package.json && test ! -e /app/pnpm-lock.yaml",
    )
    assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")


class TestLockfileDependencyLayers:
    """Real BuildKit builds for the lockfile-driven ``uv`` and ``pnpm`` run layers."""

    @pytest.mark.asyncio
    async def test_uv_sync_installs_locked_dependencies_from_bind_mounted_lockfiles(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _UV_SYNC_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.13"), "/uv", "/usr/local/bin/uv"
            )
            .env({"UV_PYTHON_DOWNLOADS": "never"})
            .workdir("/app")
            .uv_sync(
                no_dev=True,
                no_install_project=True,
                compile_bytecode=True,
                mounts=[
                    BindMount("/app/pyproject.toml", source=str(project / "pyproject.toml")),
                    BindMount("/app/uv.lock", source=str(project / "uv.lock")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/app/.venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # --no-dev left the project's dev dependency group out of the environment.
        dev_group = _docker_run(built.tag, "/app/.venv/bin/python", "-c", "import iniconfig")
        assert dev_group.returncode != 0
        assert "ModuleNotFoundError" in dev_group.stderr.decode(errors="replace")

        # --compile-bytecode wrote bytecode beside the installed module.
        compiled = _docker_run(built.tag, "find", "/app/.venv", "-name", "six*.pyc")
        assert compiled.returncode == 0, compiled.stderr.decode(errors="replace")
        assert compiled.stdout.strip()

        # The bind-mounted project files and the uv cache stay out of the image layer.
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test ! -e /app/pyproject.toml && test ! -e /app/uv.lock && test ! -e /root/.cache/uv",
        )
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_active_installs_into_the_existing_virtual_environment(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # The venv setup mirrors what add_python() emits for its /opt/venv.
        project = _write_project_files(tmp_path / "project", _UV_SYNC_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.13"), "/uv", "/usr/local/bin/uv"
            )
            .env({"UV_PYTHON_DOWNLOADS": "never", "VIRTUAL_ENV": "/opt/venv"})
            .run_commands("/usr/local/bin/python -m venv /opt/venv")
            .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
            .workdir("/app")
            .uv_sync(active=True, no_dev=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync-active"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/opt/venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # The sync targeted the active environment instead of creating a project .venv.
        project_venv = _docker_run(built.tag, "test", "-e", "/app/.venv")
        assert project_venv.returncode == 1, project_venv.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_locked_false_overrides_env_lock_flags_and_cache_dir(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # Omit uv.lock so UV_LOCKED=1 or UV_FROZEN=1 would fail unless
        # locked=False emits explicit --no-locked --no-frozen flags.
        project = _write_project_files(
            tmp_path / "project",
            {"pyproject.toml": _UV_SYNC_PROJECT_FILES["pyproject.toml"]},
        )
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.13"), "/uv", "/usr/local/bin/uv"
            )
            .env(
                {
                    "UV_PYTHON_DOWNLOADS": "never",
                    "UV_LOCKED": "1",
                    "UV_FROZEN": "1",
                    "UV_CACHE_DIR": "/tmp/custom-uv-cache",
                }
            )
            .copy("pyproject.toml", "/app/", context_dir=str(project))
            .workdir("/app")
            .uv_sync(locked=False, no_dev=True, no_install_project=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync-editable"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/app/.venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # Editable sync wrote uv.lock, and explicit --cache-dir kept both the
        # overridden UV_CACHE_DIR and /root/.cache/uv out of the image layer.
        cache_check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test -s /app/uv.lock && test ! -e /tmp/custom-uv-cache && test ! -e /root/.cache/uv",
        )
        assert cache_check.returncode == 0, cache_check.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_no_cache_rebuilds_a_local_package_after_the_source_changes(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """An uncached second sync rebuilds fresh source where a cached control stays stale."""
        from containerspec import ImageSpec

        project = _write_uv_local_project(tmp_path / "project", value="v1")
        # One builder for all three builds so later builds see the primer's
        # BuildKit layer and cache-mount content.
        backend = _default_buildkit_backend()
        repository = docker_tag_factory("containerspec-test-uv-sync-no-cache")

        def two_stage_spec(*, no_cache: bool) -> ImageSpec:
            return (
                ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
                .copy_from_image(
                    _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.13"),
                    "/uv",
                    "/usr/local/bin/uv",
                )
                .env({"UV_PYTHON_DOWNLOADS": "never"})
                .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
                .workdir("/app")
                .uv_sync(no_dev=True, no_install_project=True, no_editable=True)
                .copy("demo", "/app/demo", context_dir=str(project))
                .uv_sync(no_dev=True, no_editable=True, no_cache=no_cache)
                .entrypoint([])
            )

        def imported_package(tag: str) -> tuple[str, str, str]:
            result = _docker_run(
                tag,
                "sh",
                "-c",
                "cd /tmp && /app/.venv/bin/python -c "
                '"import demo, six; print(demo.VALUE, six.__version__, demo.__file__)"',
                timeout=60,
            )
            _require_docker_ok(result, action=f"import demo from {tag}")
            value, version, location = result.stdout.decode().strip().split()
            return value, version, location

        def sync_commands(tag: str) -> list[str]:
            """The image's recorded ``uv sync`` commands, newest layer first."""
            history = _docker("history", "--no-trunc", "--format", "{{.CreatedBy}}", tag)
            _require_docker_ok(history, action=f"docker history {tag}")
            return [
                line
                for line in history.stdout.decode(errors="replace").splitlines()
                if "uv sync" in line
            ]

        # Build #1 (primer): populate /root/.cache/uv with a v1 wheel.
        primer = await two_stage_spec(no_cache=False).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        primer_value, primer_version, primer_location = imported_package(primer.tag)
        assert (primer_value, primer_version) == ("v1", "1.17.0")
        assert primer_location.startswith("/app/.venv/")

        # Change only the package source while manifests stay untouched.
        (project / "demo" / "__init__.py").write_text('VALUE = "v2"\n', encoding="utf-8")

        # Build #2 (cached control): the new v2 source is copied into /app/demo,
        # yet the cached second sync silently reinstalls the stale v1 wheel.
        cached_control = await two_stage_spec(no_cache=False).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        copied_source = _docker_run(cached_control.tag, "cat", "/app/demo/__init__.py")
        _require_docker_ok(copied_source, action=f"read copied source in {cached_control.tag}")
        assert copied_source.stdout.decode().strip() == 'VALUE = "v2"'
        control_value, control_version, control_location = imported_package(cached_control.tag)
        assert (control_value, control_version) == ("v1", "1.17.0")
        assert control_location.startswith("/app/.venv/")

        # Build #3 (treatment): no_cache=True bypasses the cached wheel and
        # installs the fresh v2 source while keeping stage-1 dependencies.
        rebuilt = await two_stage_spec(no_cache=True).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        value, version, location = imported_package(rebuilt.tag)
        assert (value, version) == ("v2", "1.17.0")
        assert location.startswith("/app/.venv/")
        rebuilt_syncs = sync_commands(rebuilt.tag)
        assert rebuilt_syncs, "the rebuilt image records no uv sync command"
        assert "--no-cache" in rebuilt_syncs[0]
        assert any("--cache-dir" in line for line in rebuilt_syncs[1:])
        uncached = _docker_run(rebuilt.tag, "sh", "-c", "test ! -e /root/.cache/uv")
        _require_docker_ok(uncached, action=f"verify /root/.cache/uv absent in {rebuilt.tag}")

    @pytest.mark.asyncio
    async def test_uv_sync_workspace_selection_installs_only_the_selected_members(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """``package=`` narrows a virtual-root workspace sync to one member; ``all_packages=True`` installs every member."""
        from containerspec import ImageSpec

        project = _write_uv_workspace_project(tmp_path / "project")

        def workspace_spec(*, all_packages: bool) -> ImageSpec:
            package = None if all_packages else "member-a"
            return (
                ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
                .copy_from_image(
                    _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.13"),
                    "/uv",
                    "/usr/local/bin/uv",
                )
                .env({"UV_PYTHON_DOWNLOADS": "never", "UV_OFFLINE": "1"})
                .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
                .copy(
                    "member-a/pyproject.toml",
                    "/app/member-a/pyproject.toml",
                    context_dir=str(project),
                )
                .copy(
                    "member-b/pyproject.toml",
                    "/app/member-b/pyproject.toml",
                    context_dir=str(project),
                )
                .workdir("/app")
                # Dependency-only sync: no workspace member is installed yet.
                .uv_sync(
                    no_dev=True,
                    no_install_workspace=True,
                    package=package,
                    all_packages=all_packages,
                )
                .copy("member-a/src", "/app/member-a/src", context_dir=str(project))
                .copy("member-b/src", "/app/member-b/src", context_dir=str(project))
                # Non-editable sync: build wheels for the selected members only.
                .uv_sync(
                    no_dev=True,
                    no_editable=True,
                    no_cache=True,
                    package=package,
                    all_packages=all_packages,
                )
                .entrypoint([])
            )

        def import_member(tag: str, module: str) -> subprocess.CompletedProcess[bytes]:
            # /tmp keeps the copied source trees off sys.path; reporting __file__
            # distinguishes a wheel in the venv from an editable source install.
            return _docker_run(
                tag,
                "sh",
                "-c",
                f"cd /tmp && /app/.venv/bin/python -c "
                f"'import {module}; print({module}.VALUE, {module}.__file__)'",
                timeout=60,
            )

        selected = await workspace_spec(all_packages=False).build(
            docker_tag_factory("containerspec-test-uv-sync-workspace-package"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        chosen = import_member(selected.tag, "member_a")
        _require_docker_ok(chosen, action=f"import member_a from {selected.tag}")
        chosen_value, chosen_location = chosen.stdout.decode().split()
        assert chosen_value == "a"
        assert chosen_location.startswith("/app/.venv/")
        unselected = import_member(selected.tag, "member_b")
        assert unselected.returncode != 0
        assert "No module named 'member_b'" in unselected.stderr.decode(errors="replace")

        every = await workspace_spec(all_packages=True).build(
            docker_tag_factory("containerspec-test-uv-sync-workspace-all-packages"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        for module, value in (("member_a", "a"), ("member_b", "b")):
            installed = import_member(every.tag, module)
            _require_docker_ok(installed, action=f"import {module} from {every.tag}")
            installed_value, installed_location = installed.stdout.decode().split()
            assert installed_value == value
            assert installed_location.startswith("/app/.venv/")

    @pytest.mark.asyncio
    async def test_pnpm_setup_and_pnpm_install_lockfile_install_prod_dependencies_as_root(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _PNPM_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .pnpm_setup(pnpm_version="9.12.3")
            .pnpm_install_lockfile(
                prod=True,
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-lockfile-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        _assert_pnpm_lockfile_install(built.tag, home="/root")

    @pytest.mark.asyncio
    async def test_pnpm_setup_and_pnpm_install_lockfile_install_prod_dependencies_as_non_root(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _PNPM_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .run_commands("install -d -o 1000 -g 1000 /app")
            .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
            .pnpm_setup(pnpm_version="9.12.3")
            .pnpm_install_lockfile(
                prod=True,
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-lockfile-non-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # A non-root pnpm_setup() lands under the reused account's prefix, and the
        # install that follows writes an app-owned node_modules tree as uid 1000.
        launcher = _docker_run(built.tag, "test", "-x", "/home/node/.local/bin/pnpm")
        assert launcher.returncode == 0, launcher.stderr.decode(errors="replace")
        _assert_pnpm_lockfile_install(built.tag, home="/home/node")
        node_modules_owner = _docker_run(built.tag, "stat", "-c", "%u", "/app/node_modules")
        assert node_modules_owner.returncode == 0, node_modules_owner.stderr.decode(
            errors="replace"
        )
        assert node_modules_owner.stdout.decode().strip() == "1000"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_non_root", [False, True], ids=["root", "non-root"])
    async def test_pnpm_setup_places_global_cli_binaries_on_path(
        self,
        as_non_root: bool,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        cli_dir = tmp_path / "demo-cli"
        bin_dir = cli_dir / "bin"
        bin_dir.mkdir(parents=True)
        (cli_dir / "package.json").write_text(
            '{"name": "demo-cli", "version": "1.0.0", "bin": {"demo-cli": "bin/demo-cli.js"}}\n',
            encoding="utf-8",
        )
        cli_script = bin_dir / "demo-cli.js"
        cli_script.write_text(
            '#!/usr/bin/env node\nconsole.log("demo-cli-ok");\n', encoding="utf-8"
        )
        cli_script.chmod(0o755)

        spec = ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
        if as_non_root:
            spec = spec.user(uid=1000, gid=1000, name="node", on_conflict="reuse")
        spec = (
            spec.pnpm_setup(pnpm_version="9.12.3")
            .copy(
                str(cli_dir),
                "/tmp/demo-cli",
                chown="1000:1000" if as_non_root else None,
            )
            .run_commands("pnpm add -g /tmp/demo-cli")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-setup-global-path"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # pnpm 9.x installs global binaries directly into PNPM_HOME rather than
        # PNPM_HOME/bin, so resolving `demo-cli` via PATH proves PNPM_HOME is exposed.
        ran = _docker_run(built.tag, "demo-cli", timeout=60)
        assert ran.returncode == 0, ran.stderr.decode(errors="replace")
        assert ran.stdout.decode().strip() == "demo-cli-ok"


class TestRegistryPushIntegrationLifecycle:
    @pytest.fixture(autouse=True)
    def _pin_registry_offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep lifecycle double tests offline instead of querying registry digests."""
        monkeypatch.setattr("tests.test_integration._pin_e2e_image", lambda ref: ref)

    def test_failed_network_creation_still_releases_the_network(
        self,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        commands: list[tuple[str, ...]] = []

        def fail_network_create(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            commands.append(args)
            # The daemon created the network even though the client saw a failure.
            stdout = b"created-server-side\n" if args[:2] == ("network", "ls") else b""
            returncode = 1 if args[:2] == ("network", "create") else 0
            return subprocess.CompletedProcess(
                ["docker", *args], returncode, stdout=stdout, stderr=b"network create failed"
            )

        monkeypatch.setattr("tests.test_integration._docker", fail_network_create)

        with pytest.raises(pytest.fail.Exception, match="network create"):
            request.getfixturevalue("ephemeral_registry")

        network_create = next(args for args in commands if args[:2] == ("network", "create"))
        assert ("network", "rm", network_create[2]) in commands

    def test_failed_registry_container_creation_still_releases_the_container(
        self,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        commands: list[tuple[str, ...]] = []

        def fail_container_create(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            commands.append(args)
            # Both resources exist on the daemon even though the client reported each
            # creation as failed, which is the case reclaim has to cover.
            present = args[:2] in {("network", "ls"), ("ps", "--all")}
            returncode = 1 if args and args[0] == "run" else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=b"present\n" if present else b"",
                stderr=b"container create failed",
            )

        monkeypatch.setattr("tests.test_integration._docker", fail_container_create)

        with pytest.raises(pytest.fail.Exception, match="docker run"):
            request.getfixturevalue("ephemeral_registry")

        network_create = next(args for args in commands if args[:2] == ("network", "create"))
        container_create = next(args for args in commands if args and args[0] == "run")
        container_name = container_create[container_create.index("--name") + 1]
        container_removal = ("rm", "--force", container_name)
        network_removal = ("network", "rm", network_create[2])
        assert container_removal in commands
        assert commands.index(container_removal) < commands.index(network_removal)

    def test_unremovable_builder_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fail_builder_removal(monkeypatch)

        with (
            pytest.raises(pytest.fail.Exception, match="a build is still running"),
            _temporary_buildx_container_builder(),
        ):
            pass

    def test_unremovable_builder_does_not_replace_a_test_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fail_builder_removal(monkeypatch)

        with (
            pytest.raises(AssertionError, match="build failed") as excinfo,
            _temporary_buildx_container_builder(),
        ):
            raise AssertionError("build failed")

        assert any(
            "a build is still running" in note for note in getattr(excinfo.value, "__notes__", [])
        )

    def test_unremovable_registry_container_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        commands: list[tuple[str, ...]] = []
        builder_name = ""

        def fail_container_removal(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            commands.append(args)
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            stdout = b""
            if args[:2] in {("network", "ls"), ("ps", "--all")}:
                stdout = b"present\n"
            elif args[0] == "port":
                stdout = b"127.0.0.1:5000/tcp -> 127.0.0.1:49153\n"
            elif args[:2] == ("buildx", "ls"):
                stdout = f"{builder_name}\n".encode()
            returncode = 1 if args[:2] == ("rm", "--force") else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=stdout,
                stderr=b"container is in use" if returncode else b"",
            )

        monkeypatch.setattr("tests.test_integration._docker", fail_container_removal)
        # The readiness probe waits on a real registry port; this test covers teardown.
        monkeypatch.setattr("tests.test_integration._wait_for_registry", lambda host_port: None)

        with (
            pytest.raises(pytest.fail.Exception, match="container is in use"),
            _provisioned_registry(tmp_path),
        ):
            pass

        container_removal = next(args for args in commands if args[:2] == ("rm", "--force"))
        assert container_removal[2].startswith("containerspec-e2e-registry-")
        # A failed container removal must not stop the network from being reclaimed.
        assert commands[-1] == ("network", "rm", container_removal[2])
        assert not (tmp_path / "buildkitd.toml").exists()

    def test_failed_builder_inventory_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail_builder_inventory(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            returncode = 1 if args[:2] in {("buildx", "inspect"), ("buildx", "ls")} else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stderr=b"cannot connect to the Docker daemon" if returncode else b"",
            )

        monkeypatch.setattr("tests.test_integration._docker", fail_builder_inventory)

        with (
            pytest.raises(pytest.fail.Exception, match="cannot connect to the Docker daemon"),
            _temporary_buildx_container_builder(),
        ):
            pass

    @pytest.mark.parametrize("resource", ["network", "container"])
    def test_failed_registry_inventory_is_reported(
        self, resource: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder_name = ""

        def fail_resource_inventory(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            failed_probe = (resource == "network" and args[:2] == ("network", "ls")) or (
                resource == "container" and args[:2] == ("ps", "--all")
            )
            stdout = b""
            if args[:2] in {("network", "ls"), ("ps", "--all")}:
                stdout = b"present\n"
            elif args[0] == "port":
                stdout = b"127.0.0.1:5000/tcp -> 127.0.0.1:49153\n"
            elif args[:2] == ("buildx", "ls"):
                stdout = f"{builder_name}\n".encode()
            return subprocess.CompletedProcess(
                ["docker", *args],
                1 if failed_probe else 0,
                stdout=stdout,
                stderr=b"cannot connect to the Docker daemon" if failed_probe else b"",
            )

        monkeypatch.setattr("tests.test_integration._docker", fail_resource_inventory)
        monkeypatch.setattr("tests.test_integration._wait_for_registry", lambda host_port: None)

        with (
            pytest.raises(pytest.fail.Exception, match="cannot connect to the Docker daemon"),
            _provisioned_registry(tmp_path),
        ):
            pass

    def test_builder_removal_timeout_does_not_replace_a_test_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder_name = ""

        def timeout_builder_removal(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            if args[:2] == ("buildx", "rm"):
                raise subprocess.TimeoutExpired(["docker", *args], timeout)
            stdout = f"{builder_name}\n".encode() if args[:2] == ("buildx", "ls") else b""
            return subprocess.CompletedProcess(["docker", *args], 0, stdout=stdout)

        monkeypatch.setattr("tests.test_integration._docker", timeout_builder_removal)

        with (
            pytest.raises(AssertionError, match="build failed") as excinfo,
            _temporary_buildx_container_builder(),
        ):
            raise AssertionError("build failed")

        assert any("timed out" in note for note in getattr(excinfo.value, "__notes__", []))

    @staticmethod
    def _fail_builder_removal(monkeypatch: pytest.MonkeyPatch) -> None:
        """Install a ``docker`` double whose builder removal fails while nothing else does."""

        builder_name = ""

        def fake_docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            returncode = 1 if args[:2] == ("buildx", "rm") else 0
            stdout = f"{builder_name}\n".encode() if args[:2] == ("buildx", "ls") else b""
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=stdout,
                stderr=b"a build is still running" if returncode else b"",
            )

        monkeypatch.setattr("tests.test_integration._docker", fake_docker)


class TestRegistryPushIntegration:
    """Real Buildx pushes to an ephemeral registry through the production entry point.

    These prove what subprocess doubles cannot: that the rendered export options
    make a real registry serve the claimed manifest media types, digests, and
    image-config labels, and that a push never loads the image locally.
    """

    @pytest.mark.asyncio
    async def test_single_manifest_push_publishes_one_docker_v2_manifest(
        self, ephemeral_registry: _EphemeralRegistry
    ) -> None:
        from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

        spec = ImageSpec.from_registry("scratch", pin_digest=False).entrypoint([])
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("single-manifest"),
            tag=f"ci-{uuid.uuid4().hex[:8]}",
            oci_mediatypes=False,
            labels={"com.example.ci": "42"},
            attach_spec_label=False,
        )

        pushed = await spec.build(
            target,
            backend=BuildKitBackend(
                builder=ephemeral_registry.builder, provenance=False, sbom=False
            ),
            syntax=_pin_e2e_syntax(),
            pull=False,
        )

        assert pushed.tag == f"{target.name}:{target.tag}"
        manifest = ephemeral_registry.manifest(pushed.tag)
        assert manifest.content_type == _DOCKER_V2_MANIFEST
        document = _json_object(manifest.body, context="pushed manifest")
        assert document.get("mediaType") == _DOCKER_V2_MANIFEST
        assert "manifests" not in document
        assert manifest.digest == f"sha256:{hashlib.sha256(manifest.body).hexdigest()}"
        assert pushed.digest == manifest.digest
        assert pushed.digest_ref == f"{target.name}@{pushed.digest}"

        labels = _image_config_labels(ephemeral_registry, pushed.tag, document)
        assert labels.get("com.example.ci") == "42"
        assert SPEC_LABEL not in labels
        assert pushed.tag not in _local_docker_tags()

    @pytest.mark.asyncio
    async def test_attested_push_publishes_an_oci_image_index_with_the_spec_label(
        self, ephemeral_registry: _EphemeralRegistry, tmp_path: Path
    ) -> None:
        from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

        marker = tmp_path / "attested"
        marker.write_text("attested\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("scratch", pin_digest=False)
            .copy(str(marker), "/attested")
            .entrypoint([])
        )
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("attested"),
            oci_mediatypes=None,
            attach_spec_label=True,
        )

        expected_builder_id = "https://containerspec.example/e2e"
        syntax = _pin_e2e_syntax()
        pushed = await spec.build(
            target,
            backend=BuildKitBackend(
                builder=ephemeral_registry.builder,
                provenance=f"mode=max,builder-id={expected_builder_id}",
            ),
            syntax=syntax,
            pull=False,
        )

        # With no explicit tag the pushed reference follows the content hash.
        assert pushed.tag == spec.tag(target.name, syntax=syntax)
        manifest = ephemeral_registry.manifest(pushed.tag)
        assert manifest.content_type == _OCI_IMAGE_INDEX
        index = _json_object(manifest.body, context="pushed image index")
        assert index.get("mediaType") == _OCI_IMAGE_INDEX
        assert pushed.digest == manifest.digest

        descriptors = index.get("manifests")
        assert isinstance(descriptors, list), "image index has no manifests list"
        attestation_descriptors = [
            cast("dict[str, object]", descriptor)
            for descriptor in descriptors
            if isinstance(descriptor, dict)
            and _is_attestation_descriptor(cast("dict[str, object]", descriptor))
        ]
        assert attestation_descriptors, "provenance published no attestation manifest"

        attestation_manifest = _json_object(
            ephemeral_registry.manifest_by_digest(
                pushed.tag,
                _descriptor_digest(attestation_descriptors[0], context="attestation descriptor"),
            ).body,
            context="attestation manifest",
        )
        attestation_layers = attestation_manifest.get("layers")
        assert isinstance(attestation_layers, list), "attestation manifest has no layers list"
        provenance_layers = [
            cast("dict[str, object]", layer)
            for layer in attestation_layers
            if isinstance(layer, dict)
            and isinstance(layer.get("annotations"), dict)
            and isinstance(
                cast("dict[str, object]", layer["annotations"]).get("in-toto.io/predicate-type"),
                str,
            )
            and cast(
                "str", cast("dict[str, object]", layer["annotations"])["in-toto.io/predicate-type"]
            ).startswith("https://slsa.dev/provenance/")
        ]
        assert provenance_layers, "attestation manifest has no SLSA provenance layer"

        statement = _json_object(
            ephemeral_registry.blob(
                pushed.tag,
                _descriptor_digest(provenance_layers[0], context="provenance layer"),
            ),
            context="SLSA provenance statement",
        )
        predicate = statement.get("predicate")
        assert isinstance(predicate, dict), "SLSA provenance statement has no predicate object"
        predicate_map = cast("dict[str, object]", predicate)
        run_details = predicate_map.get("runDetails")
        run_details_builder = (
            cast("dict[str, object]", run_details).get("builder")
            if isinstance(run_details, dict)
            else None
        )
        legacy_builder = predicate_map.get("builder")
        builder_id = (
            cast("dict[str, object]", run_details_builder).get("id")
            if isinstance(run_details_builder, dict)
            else None
        ) or (
            cast("dict[str, object]", legacy_builder).get("id")
            if isinstance(legacy_builder, dict)
            else None
        )
        assert builder_id == expected_builder_id

        image_descriptor = _image_manifest_descriptor(index)
        image_manifest = _json_object(
            ephemeral_registry.manifest_by_digest(
                pushed.tag, _descriptor_digest(image_descriptor, context="image descriptor")
            ).body,
            context="pushed image manifest",
        )
        labels = _image_config_labels(ephemeral_registry, pushed.tag, image_manifest)
        spec_label = labels.get(SPEC_LABEL)
        assert isinstance(spec_label, str), "pushed image config has no canonical spec label"
        assert hashlib.sha256(spec_label.encode()).hexdigest()[:16] == pushed.spec_hash


@pytest.mark.buildah_e2e
class TestBuildahIntegration:
    """Real daemonless Buildah builds gated behind CONTAINERSPEC_BUILDAH_E2E=1."""

    @pytest.fixture(autouse=True)
    def _require_docker(self) -> None:
        """Gate Buildah integration tests on Buildah rather than Docker."""
        _ensure_buildah_available()

    @pytest.mark.asyncio
    async def test_buildah_oci_tarball_builds_and_caches(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, CacheMount, ImageSpec, OciTarget

        marker = tmp_path / "buildah-oci-marker.txt"
        marker_bytes = b"containerspec-buildah-oci-ok\n"
        marker.write_bytes(marker_bytes)

        script = tmp_path / "run.sh"
        script.write_text("#!/bin/sh\necho buildah-chmod-ok\n")
        script.chmod(0o644)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-oci-marker.txt")
            .copy(str(script), "/usr/local/bin/run.sh", chmod="755")
            .run_commands(
                "echo cached > /var/cache/app/marker",
                "test -s /var/cache/app/marker",
                "stat -c %a /usr/local/bin/run.sh > /etc/chmod-mode.txt",
                mounts=[CacheMount("/var/cache/app")],
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(target, backend=backend)
            assert oci_path.exists()
            assert result.path == str(oci_path)
            assert (tmp_path / "image.tar.containerspec.json").exists()
            assert (
                _read_file_from_oci_tar(oci_path, "/etc/containerspec-buildah-oci-marker.txt")
                == marker_bytes
            )
            assert _read_file_from_oci_tar(oci_path, "/etc/chmod-mode.txt") == b"755\n"
            assert _read_file_from_oci_tar(oci_path, "/var/cache/app/marker") is None

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )

            cached = await spec.build(
                target,
                backend=_FailOnRebuildBackend(supports_buildkit=backend.supports_buildkit),
            )
            assert cached.hash == result.hash
            assert cached.path == result.path
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_staged_dockerignore_does_not_refilter_selected_context_sources(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        repo = tmp_path / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "app.py").write_text("print('app-ok')\n", encoding="utf-8")
        (repo / "debug.log").write_text("included-debug-log\n", encoding="utf-8")
        (repo / "scripts" / "run.sh").write_text("#!/bin/sh\necho script-ok\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\nscripts\n", encoding="utf-8")

        spec = (
            ImageSpec.from_registry(
                "docker.io/library/alpine:3.20", pin_digest=False, context_dir=repo
            )
            .copy(".", "/app", ignore=())
            .copy("scripts", "/scripts")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(target, backend=backend)
            assert oci_path.exists()
            assert result.path == str(oci_path)
            assert _read_file_from_oci_tar(oci_path, "/app/app.py") == b"print('app-ok')\n"
            assert _read_file_from_oci_tar(oci_path, "/app/debug.log") == b"included-debug-log\n"
            assert (
                _read_file_from_oci_tar(oci_path, "/scripts/run.sh")
                == b"#!/bin/sh\necho script-ok\n"
            )
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_bind_mount_with_rw_writes_without_baking_the_source_into_the_oci_tar(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BindMount, BuildahBackend, ImageSpec, OciTarget

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        (scratch / "seed.txt").write_text("seed\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "printf 'written-during-run\\n' > /scratch/written.txt && "
                'test "$(cat /scratch/written.txt)" = written-during-run && '
                "printf 'buildah-rw-bind-ok\\n' > /etc/bind-mount-rw.txt",
                mounts=[BindMount("/scratch", source=str(scratch), rw=True)],
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            await spec.build(OciTarget(path=str(oci_path)), backend=backend)

            assert _read_file_from_oci_tar(oci_path, "/etc/bind-mount-rw.txt") == (
                b"buildah-rw-bind-ok\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/scratch/written.txt") is None
            assert _read_file_from_oci_tar(oci_path, "/scratch/seed.txt") is None
            assert not (scratch / "written.txt").exists()
            assert (scratch / "seed.txt").read_text(encoding="utf-8") == "seed\n"

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_forwards_build_args_and_the_native_platform(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        native_platform = _native_buildah_platform()
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .arg("GREETING", "world")
            .run_commands('echo "hello $GREETING" > /etc/greeting')
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(
                target,
                backend=backend,
                build_args={"GREETING": "containerspec"},
                platform=native_platform,
            )

            assert (
                result.hash
                == spec.content_hash(
                    build_args={"GREETING": "containerspec"}, platform=native_platform
                )[:16]
            )
            assert _read_file_from_oci_tar(oci_path, "/etc/greeting") == b"hello containerspec\n"
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_oci_tarball_executes_run_script_shell_and_stopsignal(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .stopsignal("SIGQUIT")
            .shell(["/bin/sh", "-eu", "-c"])
            .run_script(
                "first=buildah\n"
                "# comment inside heredoc\n"
                "second=heredoc\n"
                'printf "%s:%s\\n" "$first" "$second" > /etc/buildah-script.txt\n'
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await spec.build(target, backend=backend)
            assert oci_path.exists()
            assert result.path == str(oci_path)
            assert _read_file_from_oci_tar(oci_path, "/etc/buildah-script.txt") == (
                b"buildah:heredoc\n"
            )
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_rootfs_builds_and_leaves_no_working_containers(
        self, tmp_path: Path
    ) -> None:
        from containerspec import BuildahBackend, FirecrackerRootfsTarget, ImageSpec

        if shutil.which("mke2fs") is None:
            pytest.fail(
                "CONTAINERSPEC_BUILDAH_E2E=1 but `mke2fs` not found on PATH (install e2fsprogs)"
            )
        _find_debugfs()

        marker = tmp_path / "buildah-rootfs-marker.txt"
        marker_bytes = b"containerspec-buildah-rootfs-ok\n"
        marker.write_bytes(marker_bytes)
        restricted = tmp_path / "buildah-rootfs-restricted.txt"
        restricted_bytes = b"containerspec-buildah-rootfs-restricted\n"
        restricted.write_bytes(restricted_bytes)
        restricted.chmod(0o600)

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-rootfs-marker.txt")
            .copy(
                str(restricted),
                "/etc/containerspec-buildah-rootfs-restricted.txt",
                chown="1000:1000",
            )
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64, converter="mke2fs")
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        mounts_before = _buildah_mount_entries()
        try:
            result = await spec.build(target, backend=backend)
            assert rootfs_path.exists()
            assert result.path == str(rootfs_path)
            assert (tmp_path / "rootfs.ext4.containerspec.json").exists()
            assert (
                _debugfs_cat(rootfs_path, "/etc/containerspec-buildah-rootfs-marker.txt")
                == marker_bytes
            )
            # Rootless exports keep container ownership: a 0600 file owned by
            # 1000:1000 must round-trip into the ext4 image unchanged.
            restricted_path = "/etc/containerspec-buildah-rootfs-restricted.txt"
            assert _debugfs_cat(rootfs_path, restricted_path) == restricted_bytes
            assert _debugfs_stat(rootfs_path, restricted_path) == (1000, 1000, 0o600)

            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )

            containers_after = _buildah_container_names()
            leaked_export = sorted(
                name
                for name in (containers_after - containers_before)
                if name.startswith("containerspec-export-")
            )
            leaked_any = sorted(containers_after - containers_before)
            assert not leaked_export, (
                f"Buildah leaked containerspec-export-* working containers: {leaked_export}"
            )
            assert not leaked_any, f"Buildah leaked working containers: {leaked_any}"
            assert _buildah_mount_entries() - mounts_before == set()
            assert export_staging_dirs(tmp_path) == []
        finally:
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_rootfs_failure_cleans_subordinate_tree_and_export_state(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildahBackend, BuildError, FirecrackerRootfsTarget, ImageSpec

        marker = tmp_path / "buildah-rootfs-failure-marker.txt"
        marker.write_bytes(b"containerspec-buildah-rootfs-failure\n")

        bindir = tmp_path / "bin"
        bindir.mkdir()
        failing_mke2fs = bindir / "mke2fs"
        failing_mke2fs.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        failing_mke2fs.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .copy(str(marker), "/etc/containerspec-buildah-rootfs-failure-marker.txt")
            .run_commands(
                "mkdir -p /etc/containerspec-buildah-private && "
                "printf 'restricted\\n' > /etc/containerspec-buildah-private/secret && "
                "chown -R 1000:1000 /etc/containerspec-buildah-private && "
                "chmod 0700 /etc/containerspec-buildah-private && "
                "chmod 0600 /etc/containerspec-buildah-private/secret"
            )
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        mounts_before = _buildah_mount_entries()
        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                pytest.raises(BuildError, match="mke2fs") as exc_info,
            ):
                await spec.build(target, backend=BuildahBackend())

            saved_path = exc_info.value.dockerfile_path
            assert not rootfs_path.exists()
            assert not (tmp_path / "rootfs.ext4.containerspec.json").exists()
            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not log_records(caplog, "containerspec.export.cleanup_failed")
            assert export_staging_dirs(tmp_path) == []
            assert _buildah_mount_entries() - mounts_before == set()
            assert not sorted(_buildah_container_names() - containers_before)
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
        finally:
            _unlink_if_present(saved_path)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_failed_bud_redacts_secrets_and_leaves_no_artifacts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec import BuildahBackend, BuildError, ImageSpec, OciTarget

        env_secret = f"buildah-e2e-env-secret-{uuid.uuid4().hex[:10]}"
        arg_secret = f"buildah-e2e-arg-secret-{uuid.uuid4().hex[:10]}"
        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .env({"ENV_SECRET": env_secret})
            .arg("ARG_SECRET", arg_secret)
            .run_commands('echo "leak=$ENV_SECRET:$ARG_SECRET" >&2; exit 17')
        )
        target = OciTarget(path=str(tmp_path / "fail.tar"))
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(target, backend=BuildahBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            cause = err.__cause__
            assert isinstance(cause, BuildError)
            for secret in (env_secret, arg_secret):
                assert secret not in str(err)
                assert secret not in str(cause)
                assert secret not in (err.stderr or "")
                assert secret not in (cause.stderr or "")
            assert_no_secret_in_logs(caplog, (env_secret, arg_secret))

            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
        finally:
            _unlink_if_present(saved_path)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_cancelled_bud_logs_cancelled_and_leaves_no_artifacts(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = ImageSpec.from_registry(
            "docker.io/library/alpine:3.20", pin_digest=False
        ).run_commands("sleep 60")
        target = OciTarget(path=str(tmp_path / "cancel.tar"))
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()

        bud_started = asyncio.Event()

        class _BudStartObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.buildah.bud.run":
                    bud_started.set()

        observer = _BudStartObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.INFO, logger="containerspec"):
                task = asyncio.create_task(spec.build(target, backend=BuildahBackend()))
                await asyncio.wait_for(bud_started.wait(), timeout=30)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60)

            assert log_records(caplog, "containerspec.build.cancelled")
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            assert not sorted(_buildah_container_names() - containers_before)
        finally:
            cs_logger.removeHandler(observer)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_cancelled_rootfs_export_cleans_up_mount_container_and_temp_image(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildahBackend, FirecrackerRootfsTarget, ImageSpec

        if shutil.which("mke2fs") is None:
            pytest.fail(
                "CONTAINERSPEC_BUILDAH_E2E=1 but `mke2fs` not found on PATH (install e2fsprogs)"
            )

        bindir = tmp_path / "bin"
        bindir.mkdir()
        cp_pidfile = tmp_path / "cp.pid"
        cp_pidfile_tmp = tmp_path / "cp.pid.tmp"
        cp_wrapper = bindir / "cp"
        # The wrapper records its own PID and then becomes the long-running copy, so
        # the test can prove cancellation stopped the copy itself rather than only
        # the shell that launched it. Atomic publication keeps file existence and
        # readability in sync for the waiter below.
        cp_wrapper.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$$\" > {cp_pidfile_tmp} && "
            f"mv {cp_pidfile_tmp} {cp_pidfile}\nexec sleep 60\n",
            encoding="utf-8",
        )
        cp_wrapper.chmod(0o755)
        monkeypatch.setenv("PATH", f"{bindir}{os.pathsep}{os.environ['PATH']}")

        spec = ImageSpec.from_registry(
            "docker.io/library/alpine:3.20", pin_digest=False
        ).entrypoint([])
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="mke2fs"
        )
        temp_images_before = _list_buildah_temp_images()
        containers_before = _buildah_container_names()
        mounts_before = _buildah_mount_entries()

        copy_started = asyncio.Event()

        class _CopyStartObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.buildah.copy.run":
                    copy_started.set()

        observer = _CopyStartObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.INFO, logger="containerspec"):
                task = asyncio.create_task(spec.build(target, backend=BuildahBackend()))
                waiter = asyncio.create_task(copy_started.wait())
                try:
                    done, _ = await asyncio.wait(
                        {task, waiter}, timeout=60, return_when=asyncio.FIRST_COMPLETED
                    )
                    if task in done:
                        await task
                    if waiter not in done:
                        task.cancel()
                        pytest.fail("buildah.copy did not start within 60s")
                    copy_deadline = asyncio.get_running_loop().time() + 60.0
                    while not cp_pidfile.exists():
                        if asyncio.get_running_loop().time() >= copy_deadline:
                            task.cancel()
                            pytest.fail("the cp wrapper did not record its PID within 60s")
                        await asyncio.sleep(0.02)
                finally:
                    if not waiter.done():
                        waiter.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await waiter

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60)

            cp_pid = int(cp_pidfile.read_text(encoding="utf-8").strip())
            settle_deadline = asyncio.get_running_loop().time() + 5.0
            while True:
                try:
                    os.kill(cp_pid, 0)
                except ProcessLookupError:
                    break
                if asyncio.get_running_loop().time() >= settle_deadline:
                    pytest.fail(f"the cancelled build left the copy process (pid {cp_pid}) running")
                await asyncio.sleep(0.05)

            assert not log_records(caplog, "containerspec.buildah.cleanup_failed")
            assert not log_records(caplog, "containerspec.export.cleanup_failed")
            assert not sorted(_list_buildah_temp_images() - temp_images_before)
            leaked_export = sorted(
                name
                for name in (_buildah_container_names() - containers_before)
                if name.startswith("containerspec-export-")
            )
            assert not leaked_export
            assert _buildah_mount_entries() - mounts_before == set()
            assert export_staging_dirs(tmp_path) == []
            assert not (tmp_path / "rootfs.ext4").exists()
            assert not (tmp_path / "rootfs.ext4.containerspec.json").exists()
        finally:
            cs_logger.removeHandler(observer)
            with contextlib.suppress(OSError, ValueError):
                os.kill(int(cp_pidfile.read_text(encoding="utf-8").strip()), signal.SIGKILL)
            for name in sorted(_buildah_container_names() - containers_before):
                _buildah_cleanup_container(name)
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_target_stage_exports_the_named_stage(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        builder_stage = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "printf 'intermediate-stage\\n' > /etc/builder-marker",
                "mkdir -p /srv && printf 'intermediate-artifact\\n' > /srv/artifact",
            )
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(
                "docker.io/library/alpine:3.20", pin_digest=False, stage_name="runtime"
            )
            .copy_from_stage(builder_stage, "/srv/artifact", "/srv/artifact")
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            result = await runtime.build(
                OciTarget(path=str(oci_path)),
                backend=backend,
                target_stage="BUILDER",
            )

            assert result.hash == runtime.content_hash(target_stage="builder")[:16]
            assert _read_file_from_oci_tar(oci_path, "/etc/builder-marker") == (
                b"intermediate-stage\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/srv/artifact") == (
                b"intermediate-artifact\n"
            )
            assert _read_file_from_oci_tar(oci_path, "/etc/runtime-marker") is None
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    @pytest.mark.asyncio
    async def test_buildah_no_cache_bypasses_the_sidecar_cache(self, tmp_path: Path) -> None:
        from containerspec import BuildahBackend, ImageSpec, OciTarget

        spec = (
            ImageSpec.from_registry("docker.io/library/alpine:3.20", pin_digest=False)
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/cache-marker"
            )
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = BuildahBackend()
        temp_images_before = _list_buildah_temp_images()
        try:
            warm = await spec.build(target, backend=backend)
            assert warm.cached is False
            warm_marker = _read_file_from_oci_tar(oci_path, "/etc/cache-marker")
            assert warm_marker is not None
            assert len(warm_marker) == 32

            rebuilt = await spec.build(target, backend=backend, no_cache=True)
            assert rebuilt.cached is False
            assert rebuilt.hash == warm.hash
            rebuilt_marker = _read_file_from_oci_tar(oci_path, "/etc/cache-marker")
            assert rebuilt_marker is not None
            assert rebuilt_marker != warm_marker
            leaked_temp_images = sorted(_list_buildah_temp_images() - temp_images_before)
            assert not leaked_temp_images, (
                f"Buildah leaked temporary build images: {leaked_temp_images}"
            )
        finally:
            for img in sorted(_list_buildah_temp_images() - temp_images_before):
                _buildah_rmi(img)

    def test_buildah_umount_without_mount_contract(self) -> None:
        container_name = f"containerspec-contract-{uuid.uuid4().hex[:12]}"
        try:
            created = subprocess.run(  # noqa: S603
                ["buildah", "from", "--name", container_name, "docker.io/library/alpine:3.20"],  # noqa: S607
                capture_output=True,
                timeout=60,
                check=False,
            )
            assert created.returncode == 0, created.stderr.decode(errors="replace")

            umounted = subprocess.run(  # noqa: S603
                ["buildah", "umount", container_name],  # noqa: S607
                capture_output=True,
                timeout=30,
                check=False,
            )
            if umounted.returncode != 0:
                stderr_text = umounted.stderr.decode(errors="replace").lower()
                assert "not mounted" in stderr_text, stderr_text
        finally:
            _buildah_cleanup_container(container_name)
