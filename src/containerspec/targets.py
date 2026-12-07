"""Build targets — output formats for ImageSpec.build()."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from containerspec.rootfs import (
    _file_sha256,  # pyright: ignore[reportPrivateUsage]  # internal package helper
)

logger = logging.getLogger("containerspec")


@dataclass(frozen=True)
class BuiltImage:
    """Result of building a Docker target."""

    tag: str
    digest: str | None = None
    hf_home: str = "/root/.cache/huggingface"
    uid: int | None = 0


@dataclass(frozen=True)
class FirecrackerRootfs:
    """Result of building a Firecracker rootfs target."""

    path: str
    hash: str
    size_mb: int


@dataclass(frozen=True)
class OciArtifact:
    """Result of building an OCI tarball target."""

    path: str
    hash: str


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
        backend: Any,
        pull: bool,
        context_path: str = ".",
    ) -> Any: ...

    def result_from_cache(self, *, hash: str, client: Any | None) -> Any: ...


def _sidecar_path(artifact_path: str) -> Path:
    return Path(f"{artifact_path}.containerspec.json")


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

    def _fail(reason: str) -> bool:
        logger.warning(
            "containerspec.cache.integrity_failed",
            extra={"artifact": artifact_path, "reason": reason},
        )
        return False

    try:
        if not artifact.is_file():
            return _fail("artifact_missing_or_not_file")
        artifact_size = artifact.stat().st_size
    except OSError:
        return _fail("artifact_missing_or_not_file")
    if artifact_size == 0:
        return _fail("artifact_empty")

    try:
        raw: Any = json.loads(sidecar.read_text())
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return _fail("sidecar_missing_or_corrupt")
    if not isinstance(raw, dict):
        return _fail("sidecar_missing_or_corrupt")
    data = cast(dict[str, Any], raw)

    if data.get("hash") != hash_16:
        return _fail("hash_mismatch")

    if expected_params is not None:
        if "target_params" not in data:
            return _fail("missing_target_params")
        if data["target_params"] != expected_params:
            return _fail("target_params_mismatch")

    if "artifact_size" not in data:
        return _fail("missing_artifact_size")
    recorded_size = data["artifact_size"]
    if type(recorded_size) is not int or artifact_size != recorded_size:
        return _fail("artifact_size_mismatch")

    if "artifact_sha256" not in data:
        return _fail("missing_artifact_sha256")
    recorded_sha256 = data["artifact_sha256"]
    if not isinstance(recorded_sha256, str):
        return _fail("artifact_sha256_mismatch")
    try:
        actual_sha256 = _file_sha256(artifact)
    except OSError:
        return _fail("artifact_read_error")
    if actual_sha256 != recorded_sha256:
        return _fail("artifact_sha256_mismatch")
    return True


@dataclass(frozen=True)
class DockerTarget:
    """Build and load into a Docker daemon."""

    name: str

    @property
    def needs_client(self) -> bool:
        return True

    def exists(self, *, hash: str, client: Any | None) -> bool:
        if client is None:
            return False
        tag = f"{self.name}:sha-{hash}"
        try:
            client.images.get(tag)
            return True
        except Exception:
            return False

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: Any,
        pull: bool,
        context_path: str = ".",
    ) -> BuiltImage:
        await backend.solve_and_export(
            dockerfile=dockerfile,
            tag=tag,
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": canonical_json},
            pull=pull,
            context_path=context_path,
        )
        return BuiltImage(tag=tag)

    def result_from_cache(self, *, hash: str, client: Any | None) -> BuiltImage:
        tag = f"{self.name}:sha-{hash}"
        return BuiltImage(tag=tag)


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
    converter: str = "mke2fs"
    converter_image: str = "oci2rootfs:latest"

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

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return _sidecar_exists(self.path, hash, expected_params=self._target_params())

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: Any,
        pull: bool,
        context_path: str = ".",
    ) -> FirecrackerRootfs:
        import tempfile

        from containerspec.rootfs import write_sidecar

        hash_16 = tag.split("sha-")[-1]

        if self.converter == "oci2rootfs":
            from containerspec.rootfs import convert_oci_to_rootfs

            with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as oci_tar:
                oci_tar_path = oci_tar.name
            try:
                await backend.solve_and_export(
                    dockerfile=dockerfile,
                    tag=tag,
                    output_type="oci",
                    output_path=oci_tar_path,
                    labels={"containerspec.image_spec": canonical_json},
                    pull=pull,
                    context_path=context_path,
                )
                await convert_oci_to_rootfs(
                    oci_tar_path=oci_tar_path,
                    dest=self.path,
                    size_mb=self.size_mb,
                    converter_image=self.converter_image,
                )
            finally:
                Path(oci_tar_path).unlink(missing_ok=True)
        else:
            from containerspec.rootfs import check_mke2fs, create_ext4

            check_mke2fs()
            with tempfile.TemporaryDirectory() as tmpdir:
                await backend.solve_and_export(
                    dockerfile=dockerfile,
                    tag=tag,
                    output_type="local",
                    output_path=tmpdir,
                    labels={"containerspec.image_spec": canonical_json},
                    pull=pull,
                    context_path=context_path,
                )
                await create_ext4(rootfs_dir=tmpdir, dest=self.path, size_mb=self.size_mb)

        await asyncio.to_thread(
            write_sidecar,
            f"{self.path}.containerspec.json",
            hash_16=hash_16,
            spec_json=canonical_json,
            artifact_path=self.path,
            target_params=self._target_params(),
        )
        return FirecrackerRootfs(path=self.path, hash=hash_16, size_mb=self.size_mb)

    def result_from_cache(self, *, hash: str, client: Any | None) -> FirecrackerRootfs:
        return FirecrackerRootfs(path=self.path, hash=hash, size_mb=self.size_mb)


@dataclass(frozen=True)
class OciTarget:
    """Build an OCI tarball. No Docker daemon needed."""

    path: str

    @property
    def name(self) -> str:
        return "containerspec-oci"

    @property
    def needs_client(self) -> bool:
        return False

    def exists(self, *, hash: str, client: Any | None) -> bool:
        return _sidecar_exists(self.path, hash)

    async def export(
        self,
        *,
        dockerfile: str,
        tag: str,
        canonical_json: str,
        client: Any | None,
        backend: Any,
        pull: bool,
        context_path: str = ".",
    ) -> OciArtifact:
        hash_16 = tag.split("sha-")[-1]
        await backend.solve_and_export(
            dockerfile=dockerfile,
            tag=tag,
            output_type="oci",
            output_path=self.path,
            labels={"containerspec.image_spec": canonical_json},
            pull=pull,
            context_path=context_path,
        )
        from containerspec.rootfs import write_sidecar

        await asyncio.to_thread(
            write_sidecar,
            f"{self.path}.containerspec.json",
            hash_16=hash_16,
            spec_json=canonical_json,
            artifact_path=self.path,
        )
        return OciArtifact(path=self.path, hash=hash_16)

    def result_from_cache(self, *, hash: str, client: Any | None) -> OciArtifact:
        return OciArtifact(path=self.path, hash=hash)
