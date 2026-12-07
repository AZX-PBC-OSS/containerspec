"""Rootfs creation — ext4 via mke2fs -d, sidecar metadata."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger("containerspec")

_HASH_CHUNK_SIZE = 65536

# How long a child gets to honour SIGTERM before teardown escalates to SIGKILL.
_TERMINATE_GRACE_SECONDS = 5.0


def _file_sha256(path: Path) -> str:
    """Compute hex SHA-256 of a file in streaming 64 KiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


class MissingToolError(RuntimeError):
    """Raised when a required host tool (e.g. mke2fs) is not found."""


async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
    """Stop a child process and reap it, escalating to ``kill`` after a grace period.

    Cancellation and failure paths own a child the event loop will never wait on
    again; without this a cancelled build leaves ``mke2fs``/``tar``/``docker run``
    running after the caller has gone. A process that already exited is a no-op, so
    the original failure stays the one that propagates.
    """
    cancelled = False
    waiter = asyncio.create_task(proc.wait())
    loop = asyncio.get_running_loop()

    async def wait_bounded() -> bool:
        """Wait without letting repeated caller cancellation abandon the child."""
        nonlocal cancelled
        deadline = loop.time() + _TERMINATE_GRACE_SECONDS
        while True:
            try:
                done, _ = await asyncio.wait({waiter}, timeout=max(0.0, deadline - loop.time()))
                if not done:
                    return False
                waiter.result()
                return True
            except asyncio.CancelledError:
                cancelled = True

    with contextlib.suppress(ProcessLookupError):
        proc.terminate()
    if not await wait_bounded():
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        if not await wait_bounded():
            # The child may be stuck in the kernel; do not also leak our waiter.
            waiter.cancel()
            logger.warning(
                "containerspec.process.reap_failed",
                extra={"pid": proc.pid, "grace_seconds": _TERMINATE_GRACE_SECONDS},
            )
    if cancelled:
        raise asyncio.CancelledError


async def _communicate_and_check(proc: asyncio.subprocess.Process, *, failure: str) -> None:
    """Wait for a child process, tearing it down if the wait is interrupted.

    Raises ``RuntimeError`` naming ``failure`` when the child exits non-zero.
    """
    try:
        _, stderr = await proc.communicate()
    except BaseException:
        await _terminate_process(proc)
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


def _validate_and_hash_artifact(artifact_path: Path) -> tuple[int, str]:
    """Return ``(size, sha256)`` for a non-empty regular artifact file.

    Publishing must fail rather than record integrity metadata that cannot be
    verified, so a missing path raises ``FileNotFoundError`` and a non-regular or
    empty path raises ``ValueError``. Symlinks are rejected: the recorded digest
    describes the published artifact itself, never whatever a link resolves to.
    """
    st = os.lstat(artifact_path)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"artifact is not a regular file: {artifact_path}")
    if st.st_size == 0:
        raise ValueError(f"artifact is empty: {artifact_path}")
    return st.st_size, _file_sha256(artifact_path)


def write_sidecar(
    path: str,
    *,
    hash_16: str,
    spec_json: str,
    artifact_path: str | None = None,
    artifact_size: int | None = None,
    artifact_sha256: str | None = None,
    target_params: dict[str, Any] | None = None,
) -> None:
    """Write sidecar metadata atomically (unique temp file + rename).

    Artifact integrity metadata comes either from ``artifact_path``, which is
    validated and hashed here, or from a precomputed ``artifact_size`` and
    ``artifact_sha256`` pair measured from a private staged file before it was
    published to its final path.
    """
    data: dict[str, Any] = {"hash": hash_16, "spec": json.loads(spec_json)}
    if artifact_path is not None:
        if artifact_size is not None or artifact_sha256 is not None:
            raise ValueError(
                "artifact_path and precomputed artifact_size/artifact_sha256 are mutually exclusive"
            )
        size, digest = _validate_and_hash_artifact(Path(artifact_path))
        data["artifact_size"] = size
        data["artifact_sha256"] = digest
    elif artifact_size is not None or artifact_sha256 is not None:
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


def read_sidecar(path: str) -> dict[str, Any] | None:
    """Read sidecar metadata. Returns None if missing or invalid."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        raw: Any = json.loads(p.read_text())
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None
    if not isinstance(raw, dict):
        return None
    return cast(dict[str, Any], raw)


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
        logger.info("containerspec.oci2rootfs.run", extra={"converter_image": converter_image})
        proc = await asyncio.create_subprocess_exec(
            *convert_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        await _communicate_and_check(proc, failure="oci2rootfs")

        shutil.move(f"{output_dir}/rootfs.ext4", dest)
        logger.info("containerspec.oci2rootfs.complete", extra={"dest": dest})
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
