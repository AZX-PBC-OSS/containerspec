"""Rootfs creation — ext4 via mke2fs -d, sidecar metadata, and oci2rootfs conversion."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

from containerspec._process import run_bounded_cleanup, terminate_process
from containerspec._staging import remove_tree_async

logger = logging.getLogger("containerspec")

_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS: float = 30.0


class MissingToolError(RuntimeError):
    """Raised when a required host tool (e.g. mke2fs) is not found."""


async def _communicate_and_check(proc: asyncio.subprocess.Process, *, failure: str) -> None:
    """Wait for a child process, tearing it down if the wait is interrupted.

    Raises ``RuntimeError`` naming ``failure`` when the child exits non-zero.
    """
    try:
        _, stderr = await proc.communicate()
    except BaseException:
        await terminate_process(proc, label=failure)
        raise
    if proc.returncode != 0:
        raise RuntimeError(
            f"{failure} failed with exit code {proc.returncode}:\n"
            f"{stderr.decode() if stderr else '(no stderr)'}"
        )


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


async def create_ext4(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
    """Create an ext4 image at dest, populated from rootfs_dir. No root needed."""
    check_mke2fs()
    size_arg = f"{size_mb}M"
    logger.info(
        "containerspec.rootfs.create",
        extra={"dest": dest, "size_mb": size_mb, "rootfs_dir": rootfs_dir},
    )
    proc = await asyncio.create_subprocess_exec(
        "mke2fs",
        "-t",
        "ext4",
        "-d",
        rootfs_dir,
        dest,
        size_arg,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    await _communicate_and_check(proc, failure="mke2fs")
    logger.info("containerspec.rootfs.complete", extra={"dest": dest})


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
    fd, tmp_path = tempfile.mkstemp(
        dir=os.path.dirname(path) or ".", prefix=".containerspec-", suffix=".tmp"
    )
    try:
        try:
            f = os.fdopen(fd, "w")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(fd)
            raise
        with f:
            json.dump(data, f, sort_keys=True)
        os.replace(tmp_path, path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    logger.debug("containerspec.sidecar.written", extra={"path": path, "hash": hash_16})


async def _remove_docker_container(container_name: str) -> None:
    """Force-remove a named container, ignoring the already-removed case."""
    proc = await asyncio.create_subprocess_exec(
        "docker",
        "rm",
        "-f",
        container_name,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await proc.communicate()
    except BaseException:
        await terminate_process(proc, label="oci2rootfs.rm")
        raise
    if proc.returncode != 0:
        err_text = stderr.decode(errors="replace").strip() if stderr else "(no stderr)"
        if "no such container" not in err_text.lower():
            raise RuntimeError(f"docker rm -f {container_name} failed: {err_text}")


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
    size_str = f"{size_mb}M"
    work_dir = tempfile.mkdtemp(prefix="containerspec-oci2rootfs-")
    container_name = f"containerspec-oci2rootfs-{uuid.uuid4().hex[:12]}"
    container_started = False
    container_exited_cleanly = False
    primary_failed = False
    try:
        oci_dir = f"{work_dir}/oci"
        output_dir = f"{work_dir}/output"
        Path(oci_dir).mkdir()
        Path(output_dir).mkdir()

        extract_cmd = ["tar", "xf", oci_tar_path, "-C", oci_dir]
        proc = await asyncio.create_subprocess_exec(
            *extract_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await _communicate_and_check(proc, failure="tar extract")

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
        logger.info(
            "containerspec.oci2rootfs.run",
            extra={"converter_image": converter_image, "container": container_name},
        )
        proc = await asyncio.create_subprocess_exec(
            *convert_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        container_started = True
        await _communicate_and_check(proc, failure="oci2rootfs")
        container_exited_cleanly = True

        shutil.move(f"{output_dir}/rootfs.ext4", dest)
        logger.info("containerspec.oci2rootfs.complete", extra={"dest": dest})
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
            timed_out, rm_cancelled, rm_err = await run_bounded_cleanup(
                _remove_docker_container(container_name),
                timeout=_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS,
                label="oci2rootfs.rm",
            )
            cancelled_during_cleanup = cancelled_during_cleanup or rm_cancelled
            if timed_out:
                container_removed = False
                logger.warning(
                    "containerspec.oci2rootfs.cleanup_failed",
                    extra={
                        "container": container_name,
                        "work_dir": work_dir,
                        "error": f"docker rm -f timed out after {_OCI2ROOTFS_CLEANUP_TIMEOUT_SECONDS:g}s",
                    },
                )
            elif rm_err is not None:
                container_removed = False
                logger.warning(
                    "containerspec.oci2rootfs.cleanup_failed",
                    extra={
                        "container": container_name,
                        "work_dir": work_dir,
                        "error": str(rm_err),
                    },
                )
        if container_removed:
            try:
                await remove_tree_async(work_dir, event_prefix="containerspec.oci2rootfs")
            except asyncio.CancelledError:
                cancelled_during_cleanup = True
        if cancelled_during_cleanup and not primary_failed:
            raise asyncio.CancelledError
