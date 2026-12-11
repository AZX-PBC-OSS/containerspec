"""Rootfs creation — ext4 via mke2fs -d, sidecar metadata, and oci2rootfs conversion."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from containerspec._process import run_cleanup_command, run_command
from containerspec._staging import remove_tree_async
from containerspec.validation import validate_image_ref

logger = logging.getLogger("containerspec")

_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS: float = 30.0


class MissingToolError(RuntimeError):
    """Raised when a required host tool (e.g. mke2fs) is not found."""


def check_mke2fs() -> None:
    """Raise MissingToolError if mke2fs is not on PATH."""
    path = shutil.which("mke2fs")
    if path is None:
        raise MissingToolError(
            "mke2fs not found — install e2fsprogs to build Firecracker rootfs images"
        )
    logger.debug("containerspec.tool_check.mke2fs", extra={"path": path})


def check_buildah() -> None:
    """Raise MissingToolError if buildah is not on PATH."""
    path = shutil.which("buildah")
    if path is None:
        raise MissingToolError("buildah not found — install buildah to use the BuildahBackend")
    logger.debug("containerspec.tool_check.buildah", extra={"path": path})


async def create_ext4(
    *,
    rootfs_dir: str,
    dest: str,
    size_mb: int,
    buildah_unshare: bool = False,
) -> None:
    """Create an ext4 image at dest, populated from rootfs_dir. No root needed.

    ``buildah_unshare=True`` runs ``mke2fs`` inside a Buildah user namespace so
    a tree exported from a rootless Buildah build is read with container
    UIDs/GIDs (including container-owned ``0600``/``0700`` files) instead of
    failing on their host subordinate IDs.
    """
    check_mke2fs()
    size_arg = f"{size_mb}M"
    cmd = ["mke2fs", "-t", "ext4", "-d", rootfs_dir, dest, size_arg]
    if buildah_unshare:
        check_buildah()
        cmd = ["buildah", "unshare", "--", *cmd]
    await run_command(cmd, label="mke2fs")


def write_sidecar(
    path: str,
    *,
    hash_16: str,
    spec_json: str,
    artifact_size: int | None = None,
    artifact_sha256: str | None = None,
    target_params: dict[str, Any] | None = None,
) -> None:
    """Write sidecar metadata atomically (unique temp file + rename).

    Artifact integrity metadata is supplied as a precomputed ``artifact_size``
    and ``artifact_sha256`` pair measured from a private staged file before it
    was published to its final path.
    """
    data: dict[str, Any] = {"hash": hash_16, "spec": json.loads(spec_json)}
    if artifact_size is not None or artifact_sha256 is not None:
        if artifact_size is None or artifact_sha256 is None:
            raise ValueError("artifact_size and artifact_sha256 must be supplied together")
        if artifact_size <= 0:
            raise ValueError(f"artifact_size must be positive: {artifact_size}")
        if not artifact_sha256:
            raise ValueError("artifact_sha256 must be a non-empty string")
        data["artifact_size"] = artifact_size
        data["artifact_sha256"] = artifact_sha256
    if target_params is not None:
        data["target_params"] = target_params
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=os.path.dirname(path) or ".",
            prefix=".containerspec-",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
            json.dump(data, f, sort_keys=True)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            Path(tmp_path).unlink(missing_ok=True)
        raise
    logger.debug("containerspec.sidecar.written", extra={"path": path, "hash": hash_16})


def _init_oci2rootfs_work_dirs(work_dir: str) -> tuple[str, str]:
    oci_dir = f"{work_dir}/oci"
    output_dir = f"{work_dir}/output"
    Path(oci_dir).mkdir()
    Path(output_dir).mkdir()
    return oci_dir, output_dir


async def convert_oci_to_rootfs(
    *,
    oci_tar_path: str,
    dest: str,
    size_mb: int,
    converter_image: str = "oci2rootfs:latest",
) -> None:
    """Convert an OCI tarball to an ext4 rootfs using oci2rootfs in a container.

    Isolates the conversion — no host e2fsprogs dependency. Requires Docker.
    The converter_image must have oci2rootfs CLI installed. Build one from
    https://github.com/arcboxlabs/oci2rootfs or provide your own.
    """
    validate_image_ref(converter_image, field="converter_image")
    size_str = f"{size_mb}M"
    work_dir = tempfile.mkdtemp(prefix="containerspec-oci2rootfs-")
    container_name = f"containerspec-oci2rootfs-{uuid.uuid4().hex[:12]}"
    container_started = False
    container_exited_cleanly = False
    primary_failed = False
    try:
        oci_dir, output_dir = await asyncio.to_thread(_init_oci2rootfs_work_dirs, work_dir)

        extract_cmd = ["tar", "xf", oci_tar_path, "-C", oci_dir]
        await run_command(extract_cmd, label="oci2rootfs.extract")

        convert_cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            container_name,
            "-v",
            f"{oci_dir}:/oci:ro",
            "-v",
            f"{output_dir}:/output",
            converter_image,
            "/oci",
            "--output",
            "/output/rootfs.ext4",
            "--size",
            size_str,
        ]
        container_started = True
        await run_command(convert_cmd, label="oci2rootfs.convert")
        container_exited_cleanly = True

        await asyncio.to_thread(shutil.move, f"{output_dir}/rootfs.ext4", dest)
    except BaseException:
        primary_failed = True
        raise
    finally:
        cancelled_during_cleanup = False
        container_removed = True
        if container_started and not container_exited_cleanly:
            # Remove the daemon-side container before unlinking the bind-mounted
            # work tree: reaping the `docker run` CLI alone does not stop a
            # container whose PID 1 ignores SIGTERM. If removal fails or times
            # out, retain work_dir rather than unlinking beneath a live mount.
            _, rm_cancelled, rm_err = await run_cleanup_command(
                ["docker", "rm", "-f", container_name],
                label="oci2rootfs.rm",
                timeout=_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS,
                ignore_stderr_markers=("no such container",),
                log_extra={"container": container_name, "work_dir": work_dir},
            )
            cancelled_during_cleanup = cancelled_during_cleanup or rm_cancelled
            if rm_err is not None:
                container_removed = False
        if container_removed:
            try:
                await remove_tree_async(work_dir, event_prefix="containerspec.oci2rootfs")
            except asyncio.CancelledError:
                cancelled_during_cleanup = True
        if cancelled_during_cleanup and not primary_failed:
            raise asyncio.CancelledError
