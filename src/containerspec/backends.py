"""Build backends — BuildKitBackend (docker buildx), BuildahBackend (daemonless), DockerBackend (docker-py)."""

from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from containerspec._process import BuildError as BuildError
from containerspec._process import redact_cmd, run_bounded_cleanup, run_command
from containerspec._staging import run_with_context_lease

logger = logging.getLogger("containerspec")

_BUILDAH_CLEANUP_TIMEOUT_SECONDS: float = 30.0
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
_DOCKER_BUILD_LOG_TRUNCATED_SUFFIX = "\n... (build log truncated)"


def _format_docker_build_log(
    build_log: object,
    *,
    max_chars: int = 1_048_576,
) -> tuple[str | None, int | None]:
    """Consume a docker-py ``build_log`` iterable once into ``(log_text, returncode)``.

    Extracts ``stream``, ``error``, and ``errorDetail.message`` entries
    (suppressing only per-entry duplication when ``errorDetail.message == error``),
    captures an exact-``int`` ``errorDetail.code`` as ``returncode``, bounds output
    to ``max_chars``, and tolerates broken iterators without masking the build error.
    """
    if (
        build_log is None
        or isinstance(build_log, str | bytes | bytearray)
        or not isinstance(build_log, Iterable)
    ):
        return None, None

    parts: list[str] = []
    total_chars = 0
    truncated = False
    returncode: int | None = None
    limit = max(0, max_chars)

    def _append(chunk: str, *, ensure_newline: bool = False) -> None:
        nonlocal total_chars, truncated
        if not chunk or truncated:
            return
        if ensure_newline and parts and not parts[-1].endswith("\n"):
            parts.append("\n")
            total_chars += 1
        if total_chars + len(chunk) > limit:
            remaining = max(0, limit - total_chars)
            if remaining > 0:
                parts.append(chunk[:remaining])
                total_chars += remaining
            truncated = True
            return
        parts.append(chunk)
        total_chars += len(chunk)

    try:
        for entry in cast(Iterable[object], build_log):
            if isinstance(entry, Mapping):
                entry_map = cast(Mapping[object, object], entry)
                stream = entry_map.get("stream")
                if isinstance(stream, str) and stream:
                    _append(stream)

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
                    _append(error_str, ensure_newline=True)
                if detail_msg is not None and detail_msg != error_str:
                    _append(detail_msg, ensure_newline=True)
            elif isinstance(entry, str) and entry:
                _append(entry)
            elif isinstance(entry, bytes | bytearray) and entry:
                _append(bytes(entry).decode(errors="replace"))

            if truncated:
                break
    except Exception as iter_err:
        logger.debug(
            "containerspec.docker.build_log_error",
            extra={"error": str(iter_err)},
        )
        if parts and not truncated:
            _append(f"(build log interrupted: {iter_err})", ensure_newline=True)

    if not parts and not truncated:
        return None, returncode

    text = "".join(parts)
    if truncated:
        suffix = _DOCKER_BUILD_LOG_TRUNCATED_SUFFIX
        text = text[: limit - len(suffix)] + suffix if limit >= len(suffix) else suffix[:limit]
    text = text.rstrip("\n")
    return (text or None), returncode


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
    ) -> None: ...


def _write_dockerfile_temp(dockerfile: str) -> str:
    """Write Dockerfile to a temp file. Returns the path. Caller must clean up."""
    fd, path = tempfile.mkstemp(suffix="Dockerfile", prefix="containerspec-")
    with open(fd, "w") as f:
        f.write(dockerfile)
    logger.debug("containerspec.dockerfile.temp", extra={"path": path})
    return path


def _parse_single_line_output(stdout: bytes, *, label: str) -> str:
    """Decode subprocess stdout expected to contain exactly one non-empty line."""
    text = stdout.decode(errors="replace").strip()
    lines = text.splitlines()
    if len(lines) != 1 or not lines[0].strip():
        raise BuildError(f"{label} returned unexpected output: {text!r}")
    return lines[0].strip()


async def _run_command(
    cmd: list[str],
    *,
    label: str,
) -> tuple[int, bytes, bytes]:
    """Run a command, log it, return (rc, stdout, stderr)."""
    return await run_command(cmd, label=label)


async def _run_cleanup_command(
    cmd: list[str],
    *,
    label: str,
    timeout: float | None = None,
    ignore_stderr_markers: tuple[str, ...] = (),
) -> tuple[Exception | None, bool]:
    """Run a buildah teardown command within a bounded timeout, absorbing cancellation.

    Never raises operational errors directly: failures and timeouts are logged at
    ``WARNING`` and returned alongside whether the caller was cancelled while waiting.
    """
    effective_timeout = _BUILDAH_CLEANUP_TIMEOUT_SECONDS if timeout is None else timeout
    timed_out, was_cancelled, raw_err = await run_bounded_cleanup(
        _run_command(cmd, label=label),
        timeout=effective_timeout,
        label=label,
    )
    err: Exception | None = (
        BuildError(f"{label} timed out after {effective_timeout:g}s", cmd=cmd)
        if timed_out
        else raw_err
    )
    if (
        ignore_stderr_markers
        and isinstance(err, BuildError)
        and err.stderr is not None
        and any(marker in err.stderr.lower() for marker in ignore_stderr_markers)
    ):
        return None, was_cancelled
    if err is not None:
        logger.warning(
            "containerspec.buildah.cleanup_failed",
            extra={"label": label, "cmd": redact_cmd(cmd), "error": str(err)},
        )
    return err, was_cancelled


@dataclass(frozen=True)
class BuildKitBackend:
    """Build via ``docker buildx build`` CLI. Supports all output types.

    Dockerfile is written to a temp file and passed via ``-f`` — more robust
    than stdin piping. The temp file is removed after the build.
    """

    url: str | None = None
    builder: str | None = None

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
    ) -> None:
        dockerfile_path = _write_dockerfile_temp(dockerfile)
        try:
            cmd: list[str] = ["docker", "buildx", "build"]
            if self.builder:
                cmd.extend(["--builder", self.builder])
            if output_path:
                output_val = f"type={output_type},dest={output_path}"
            else:
                output_val = f"type={output_type}"
            cmd.extend(["--output", output_val, "--tag", tag, "-f", dockerfile_path])
            if pull:
                cmd.append("--pull")
            for k, v in labels.items():
                cmd.extend(["--label", f"{k}={v}"])
            cmd.append(context_path)
            await _run_command(cmd, label="buildx")
        finally:
            Path(dockerfile_path).unlink(missing_ok=True)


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
    ) -> None:
        from containerspec.rootfs import check_buildah

        check_buildah()

        if output_type == "docker":
            raise BuildError(
                "BuildahBackend does not support output_type='docker'. "
                "Use BuildKitBackend or DockerBackend for Docker targets."
            )

        # The oci-archive: transport parses path[:reference] at the first
        # colon, so a colon in the path would be silently mis-split. Reject
        # up front, before spending time on the build.
        if output_type == "oci" and output_path and ":" in str(output_path):
            raise BuildError(
                f"OCI output_path must not contain a colon "
                f"(the oci-archive transport reserves ':'): {output_path!r}"
            )

        dockerfile_path = _write_dockerfile_temp(dockerfile)
        temp_tag = f"localhost/containerspec-build:{uuid.uuid4().hex[:12]}"
        bud_attempted = False
        bud_completed = False
        primary_failed = False
        try:
            build_cmd: list[str] = ["buildah", "bud", "-f", dockerfile_path, "-t", temp_tag]
            if pull:
                build_cmd.append("--pull")
            for k, v in labels.items():
                build_cmd.extend(["--label", f"{k}={v}"])
            build_cmd.append(context_path)
            bud_attempted = True
            await _run_command(build_cmd, label="buildah.bud")
            bud_completed = True

            if output_type == "oci" and output_path:
                # -f takes a manifest type (oci|v2s2|v2s1); the destination needs
                # the oci-archive: transport prefix or buildah pushes to a registry.
                push_cmd = ["buildah", "push", "-f", "oci", temp_tag, f"oci-archive:{output_path}"]
                await _run_command(push_cmd, label="buildah.push.oci")
            elif output_type == "local" and output_path:
                await self._export_filesystem(tag=temp_tag, dest=output_path)
        except BaseException:
            primary_failed = True
            raise
        finally:
            Path(dockerfile_path).unlink(missing_ok=True)
            rmi_err: Exception | None = None
            cancelled_during_cleanup = False
            if bud_attempted:
                rmi_err, cancelled_during_cleanup = await _run_cleanup_command(
                    ["buildah", "rmi", "-f", temp_tag],
                    label="buildah.rmi",
                    ignore_stderr_markers=() if bud_completed else _BUILDAH_MISSING_IMAGE_MARKERS,
                )
            if not primary_failed:
                if cancelled_during_cleanup:
                    raise asyncio.CancelledError
                if rmi_err is not None:
                    raise rmi_err

    async def _export_filesystem(self, *, tag: str, dest: str) -> None:
        """Export the working container's filesystem to dest using buildah mount."""
        container_name = f"containerspec-export-{uuid.uuid4().hex[:12]}"
        from_attempted = False
        from_completed = False
        mount_attempted = False
        primary_failed = False
        try:
            # Record acquisition intent before awaiting so cancellation or
            # invalid stdout after buildah creates the container still cleans up.
            from_attempted = True
            from_cmd = ["buildah", "from", "--name", container_name, tag]
            _, stdout, _ = await _run_command(from_cmd, label="buildah.from")
            # Validate single-line output; container_name remains the teardown handle.
            _parse_single_line_output(stdout, label="buildah.from")
            from_completed = True

            # Record mount intent before awaiting so cancellation after buildah
            # mounts in its store still unmounts during teardown.
            mount_attempted = True
            mount_cmd = ["buildah", "mount", container_name]
            _, stdout, _ = await _run_command(mount_cmd, label="buildah.mount")
            mountpoint = _parse_single_line_output(stdout, label="buildah.mount")

            copy_cmd = ["cp", "-a", f"{mountpoint}/.", dest + "/"]
            await _run_command(copy_cmd, label="buildah.copy")
        except BaseException:
            primary_failed = True
            raise
        finally:
            umount_err: Exception | None = None
            rm_err: Exception | None = None
            cancelled_during_cleanup = False
            if mount_attempted:
                umount_err, umount_cancelled = await _run_cleanup_command(
                    ["buildah", "umount", container_name],
                    label="buildah.umount",
                )
                cancelled_during_cleanup = cancelled_during_cleanup or umount_cancelled
            if from_attempted:
                rm_err, rm_cancelled = await _run_cleanup_command(
                    ["buildah", "rm", container_name],
                    label="buildah.rm",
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


@dataclass
class DockerBackend:
    """Build via docker-py. Docker target only (fallback when buildx unavailable)."""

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
    ) -> None:
        if output_type != "docker":
            raise BuildError(
                f"DockerBackend does not support output_type='{output_type}'. "
                "Use BuildKitBackend or BuildahBackend for non-Docker targets."
            )
        import io

        if self.client is None:
            import docker

            self.client = await asyncio.to_thread(docker.from_env)
        logger.info("containerspec.docker.build", extra={"tag": tag})
        build_kwargs: dict[str, Any] = {
            "tag": tag,
            "pull": pull,
            "rm": True,
            "labels": labels,
        }
        if context_path and context_path != ".":
            # The staged context is self-contained: _prepare_build_context wrote
            # the rewritten Dockerfile into it. ``dockerfile`` must stay a
            # context-relative name — the daemon resolves it inside the uploaded
            # context, so an absolute host path would not be found.
            build_kwargs["dockerfile"] = "Dockerfile"
            build_kwargs["path"] = context_path
        else:
            build_kwargs["fileobj"] = io.BytesIO(dockerfile.encode())
        docker_build_errors: tuple[type[Exception], ...]
        try:
            from docker.errors import BuildError as DockerBuildError
        except ImportError:
            docker_build_errors = ()
        else:
            docker_build_errors = (DockerBuildError,)

        def _run_docker_build() -> None:
            try:
                self.client.images.build(**build_kwargs)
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

        await run_with_context_lease(context_path, _run_docker_build)
        logger.info("containerspec.docker.complete", extra={"tag": tag})


def _probe_docker_buildx() -> tuple[bool, str | None]:
    """Return whether the ``docker`` CLI can build with buildx, and why not.

    The reason is a low-cardinality token suitable as a structured log field, and
    is only set when buildx is unavailable.
    """
    if shutil.which("docker") is None:
        return False, "docker_not_on_path"
    try:
        proc = subprocess.run(
            ["docker", "buildx", "version"],  # noqa: S607 -- docker CLI verified on PATH above
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except OSError:
        return False, "os_error"
    if proc.returncode != 0:
        return False, "nonzero_exit"
    return True, None


def auto_detect_backend(*, target: Any = None, client: Any = None) -> BuildBackend:
    """Pick the best backend for the given target.

    ``client`` is a Docker client the caller already created; it is handed to a
    ``DockerBackend`` so a fallback build reuses that connection instead of
    negotiating a second one.

    - DockerTarget: BuildKitBackend if buildx is available, else DockerBackend.
    - FirecrackerRootfsTarget / OciTarget: BuildahBackend if available (daemonless),
      else BuildKitBackend if buildx is available, else DockerBackend (will error
      for non-Docker output types).
    """
    from containerspec.targets import DockerTarget

    is_docker_target = isinstance(target, DockerTarget) if target else True

    if is_docker_target:
        has_buildx, reason = _probe_docker_buildx()
        if has_buildx:
            return BuildKitBackend()
        logger.warning(
            "containerspec.backend.buildx_unavailable",
            extra={"reason": reason, "fallback_backend": "DockerBackend"},
        )
        return DockerBackend(client=client)

    if shutil.which("buildah") is not None:
        return BuildahBackend()
    if _probe_docker_buildx()[0]:
        return BuildKitBackend()
    return DockerBackend(client=client)
