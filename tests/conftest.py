"""Shared test fixtures and pytest hooks for containerspec."""

from __future__ import annotations

import asyncio
import heapq
import json
import logging
import shutil
import tempfile
from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest

from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import write_sidecar
from containerspec.validation import SPEC_LABEL

if TYPE_CHECKING:
    from containerspec import ImageSpec

EXT4_IMAGE_BYTES = b"ext4-image-bytes"
OCI_ARCHIVE_BYTES = b"oci-tar-bytes"


def _sha256_digest(byte_pair: str) -> str:
    """Build a well-formed synthetic sha256 digest from a repeated hex byte pair."""
    return "sha256:" + byte_pair * 32


class _FakeTimerHandle:
    """Cancellable timer handle returned by ``FakeClock.call_at``."""

    def __init__(self, when: float, seq: int, callback: Callable[[], object]) -> None:
        self.when = when
        self.seq = seq
        self.callback = callback
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def cancelled(self) -> bool:
        return self._cancelled


class FakeClock:
    """Deterministic virtual clock for testing timeouts and elapsed durations."""

    def __init__(self, initial: float = 0.0) -> None:
        self._now = initial
        self._seq = 0
        self._timers: list[tuple[float, int, _FakeTimerHandle]] = []

    def now(self) -> float:
        return self._now

    def call_at(self, when: float, callback: Callable[[], object]) -> _FakeTimerHandle:
        self._seq += 1
        handle = _FakeTimerHandle(when, self._seq, callback)
        if when <= self._now:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                heapq.heappush(self._timers, (when, handle.seq, handle))
            else:

                def _fire() -> None:
                    if not handle._cancelled:
                        callback()

                loop.call_soon(_fire)
            return handle
        heapq.heappush(self._timers, (when, handle.seq, handle))
        return handle

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError(f"cannot advance clock backwards: {seconds}")
        target = self._now + seconds
        while self._timers and self._timers[0][0] <= target:
            when, _, handle = heapq.heappop(self._timers)
            if handle._cancelled:
                continue
            if when > self._now:
                self._now = when
            handle.callback()
        self._now = target


@pytest.fixture
def fake_clock() -> Iterator[FakeClock]:
    """Bind a deterministic ``FakeClock`` for the duration of a test."""
    from containerspec._process import bind_clock

    clock = FakeClock()
    with bind_clock(clock):
        yield clock


@pytest.fixture(autouse=True)
def _isolate_tempdir(
    request: pytest.FixtureRequest,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    """Scope ``tempfile.gettempdir()`` to a per-test directory for unit tests.

    Returns the isolated directory so tests can assert nothing leaks into it.
    For ``e2e`` and ``buildah_e2e`` tests, returns the host temp root untouched
    so host bind mounts used by Docker and Buildah keep working.
    """
    if request.node.get_closest_marker("e2e") or request.node.get_closest_marker("buildah_e2e"):
        return Path(tempfile.gettempdir())
    isolated_tmp = tmp_path_factory.mktemp("tempdir")
    monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))
    # Patch the environment too so subprocesses inherit the same scoped root.
    monkeypatch.setenv("TMPDIR", str(isolated_tmp))
    monkeypatch.setenv("TEMP", str(isolated_tmp))
    monkeypatch.setenv("TMP", str(isolated_tmp))
    return isolated_tmp


class FakeBackend:
    """Lightweight ``BuildBackend`` fake recording ``solve_and_export`` calls."""

    def __init__(
        self,
        *,
        supports_buildkit: bool = True,
        on_export: Callable[..., Awaitable[None]] | None = None,
        error: BaseException | None = None,
    ) -> None:
        self._supports_buildkit = supports_buildkit
        self._on_export = on_export
        self._error = error
        self.calls: list[dict[str, Any]] = []

    @property
    def supports_buildkit(self) -> bool:
        return self._supports_buildkit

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
        call: dict[str, Any] = {
            "dockerfile": dockerfile,
            "tag": tag,
            "output_type": output_type,
            "output_path": output_path,
            "labels": labels,
            "pull": pull,
            "context_path": context_path,
        }
        # Record only supplied invocation options so tests can assert their absence.
        if build_args is not None:
            call["build_args"] = build_args
        if platform is not None:
            call["platform"] = platform
        if target_stage is not None:
            call["target_stage"] = target_stage
        if no_cache:
            call["no_cache"] = True
        if no_cache_filter:
            call["no_cache_filter"] = tuple(no_cache_filter)
        if push:
            call["push"] = True
        if oci_mediatypes is not None:
            call["oci_mediatypes"] = oci_mediatypes
        if metadata_file is not None:
            call["metadata_file"] = metadata_file
        if extra_tags:
            call["extra_tags"] = tuple(extra_tags)
        self.calls.append(call)
        if self._error is not None:
            raise self._error
        if self._on_export is not None:
            await self._on_export(**call)


class LegacyShapeBackend:
    """A backend double with the pre-``build_args``/``platform`` protocol shape.

    It deliberately omits the later optional keyword arguments (``build_args``,
    ``platform``, ``target_stage``, ``no_cache``, ``no_cache_filter``), so a
    target or build that forwarded any of them on a default build would raise
    ``TypeError``, just as a real custom backend written before the options would.
    """

    supports_buildkit = True

    def __init__(self, on_export: Callable[..., Awaitable[None]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._on_export = on_export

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
        self.calls.append(
            {
                "dockerfile": dockerfile,
                "tag": tag,
                "output_type": output_type,
                "output_path": output_path,
                "labels": labels,
                "pull": pull,
                "context_path": context_path,
            }
        )
        if self._on_export is not None:
            await self._on_export(output_path=output_path)


class PreMultiTagBackend:
    """A registry-push backend double written before multi-tag image exports.

    It supports the push and metadata-record options a registry push has always
    needed and deliberately omits ``extra_tags``, so a target that forwards an
    extra reference fails closed with ``TypeError`` exactly as a real custom
    backend written before that option would.
    """

    supports_buildkit = True

    def __init__(self, on_export: Callable[..., Awaitable[None]] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self._on_export = on_export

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
        push: bool = False,
        oci_mediatypes: bool | None = None,
        metadata_file: str | None = None,
    ) -> None:
        call: dict[str, Any] = {
            "dockerfile": dockerfile,
            "tag": tag,
            "output_type": output_type,
            "output_path": output_path,
            "labels": labels,
            "pull": pull,
            "context_path": context_path,
        }
        if push:
            call["push"] = True
        if oci_mediatypes is not None:
            call["oci_mediatypes"] = oci_mediatypes
        if metadata_file is not None:
            call["metadata_file"] = metadata_file
        self.calls.append(call)
        if self._on_export is not None:
            await self._on_export(**call)


@dataclass
class FakeDockerImage:
    """Minimal Docker image object returned by ``FakeDockerClient.images.get``.

    ``tags`` mirrors docker-py's ``Image.tags``: the local references that point
    at this image. ``tag()`` records into the daemon-wide ``tag_calls`` list so a
    test can assert which aliases a build actually wrote, and updates
    ``local_images`` like the real Engine's idempotent tag operation.
    """

    id: str | None = None
    labels: dict[str, str] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    tag_calls: list[tuple[str, str]] = field(default_factory=list)
    tag_error: BaseException | None = None
    tag_return: bool = True
    local_images: dict[str, str | None] | None = field(default=None, repr=False)

    def tag(self, repository: str, tag: str) -> bool:
        self.tag_calls.append((repository, tag))
        if self.tag_error is not None:
            raise self.tag_error
        if self.tag_return is not True:
            return False
        full_ref = f"{repository}:{tag}"
        if full_ref not in self.tags:
            self.tags.append(full_ref)
        if self.local_images is not None:
            self.local_images[full_ref] = self.id
        return True


@dataclass
class FakeRegistryData:
    """Minimal registry data object returned by ``FakeDockerClient.images.get_registry_data``."""

    id: Any = None


class _FakeDockerImages:
    def __init__(
        self,
        *,
        local_images: dict[str, str | None] | None = None,
        local_image_labels: Mapping[str, Mapping[str, str]] | None = None,
        registry_digests: dict[str, Any] | None = None,
        on_build: Callable[..., Any] | None = None,
        get_error: BaseException | None = None,
        registry_error: BaseException | None = None,
        build_error: BaseException | None = None,
        tag_error: BaseException | None = None,
        tag_return: bool = True,
    ) -> None:
        self.local_images: dict[str, str | None] = dict(local_images or {})
        self.local_image_labels: dict[str, dict[str, str]] = {
            tag: dict(labels) for tag, labels in (local_image_labels or {}).items()
        }
        self.registry_digests: dict[str, Any] = dict(registry_digests or {})
        self._on_build = on_build
        self._get_error = get_error
        self._registry_error = registry_error
        self._build_error = build_error
        self._tag_error = tag_error
        self._tag_return = tag_return
        self.get_calls: list[str] = []
        self.registry_calls: list[str] = []
        self.build_calls: list[dict[str, Any]] = []
        self.tag_calls: list[tuple[str, str]] = []

    def _tags_for(self, tag: str) -> list[str]:
        """Return the daemon refs sharing this image's ID, mirroring ``Image.tags``."""
        image_id = self.local_images.get(tag)
        if image_id is None:
            return [tag]
        return [ref for ref, ref_id in self.local_images.items() if ref_id == image_id]

    def get(self, tag: str) -> FakeDockerImage:
        from docker.errors import ImageNotFound

        self.get_calls.append(tag)
        if self._get_error is not None:
            raise self._get_error
        if tag not in self.local_images:
            raise ImageNotFound(f"No such image: {tag}")
        return FakeDockerImage(
            id=self.local_images[tag],
            labels=dict(self.local_image_labels.get(tag, {})),
            tags=self._tags_for(tag),
            tag_calls=self.tag_calls,
            tag_error=self._tag_error,
            tag_return=self._tag_return,
            local_images=self.local_images,
        )

    def get_registry_data(self, ref: str) -> FakeRegistryData:
        self.registry_calls.append(ref)
        if self._registry_error is not None:
            raise self._registry_error
        if ref not in self.registry_digests:
            raise KeyError(f"Unconfigured registry ref: {ref}")
        return FakeRegistryData(id=self.registry_digests[ref])

    def build(self, **kwargs: Any) -> tuple[FakeDockerImage, list[object]]:
        self.build_calls.append(dict(kwargs))
        if self._build_error is not None:
            raise self._build_error
        if self._on_build is not None:
            return self._on_build(**kwargs)
        tag = kwargs.get("tag")
        labels = kwargs.get("labels")
        if isinstance(tag, str):
            if tag not in self.local_images:
                self.local_images[tag] = None
            if isinstance(labels, Mapping):
                self.local_image_labels[tag] = dict(labels)
        return FakeDockerImage(id=self.local_images.get(tag) if isinstance(tag, str) else None), []


class FakeDockerClient:
    """Lightweight Docker SDK fake supporting ``images.get``, ``get_registry_data``, ``build``, and ``close``."""

    def __init__(
        self,
        *,
        local_images: dict[str, str | None] | None = None,
        local_image_labels: Mapping[str, Mapping[str, str]] | None = None,
        registry_digests: dict[str, Any] | None = None,
        on_build: Callable[..., Any] | None = None,
        get_error: BaseException | None = None,
        registry_error: BaseException | None = None,
        build_error: BaseException | None = None,
        tag_error: BaseException | None = None,
        tag_return: bool = True,
    ) -> None:
        self.images = _FakeDockerImages(
            local_images=local_images,
            local_image_labels=local_image_labels,
            registry_digests=registry_digests,
            on_build=on_build,
            get_error=get_error,
            registry_error=registry_error,
            build_error=build_error,
            tag_error=tag_error,
            tag_return=tag_return,
        )
        self.closed = False

    def close(self) -> None:
        self.closed = True


def record_local_image(
    client: FakeDockerClient,
    call: Mapping[str, object],
    *,
    image_id: str | None = None,
) -> None:
    """Record the image a backend double exported, keeping the labels it received."""
    tag = call["tag"]
    assert isinstance(tag, str), f"export call has no string tag: {tag!r}"
    labels = call.get("labels")
    client.images.local_images[tag] = image_id
    client.images.local_image_labels[tag] = dict(labels) if isinstance(labels, Mapping) else {}


def docker_cache_hit_client(
    spec: ImageSpec,
    *,
    name: str = "warden/test",
    image_id: str = "sha256:cached",
    target_stage: str | None = None,
) -> FakeDockerClient:
    """Return a fake client whose daemon already holds ``spec``'s content-hashed image.

    The recorded ``SPEC_LABEL`` matches what a default ``DockerTarget`` export
    attaches, so the image is a cache hit rather than a fail-closed miss.
    ``target_stage`` must be the declared stage spelling, as ``build()`` requires.
    """
    tag = spec.tag(name, target_stage=target_stage)
    canonical_json = spec._canonical_json(client=None, target_stage=target_stage)
    return FakeDockerClient(
        local_images={tag: image_id},
        local_image_labels={tag: {SPEC_LABEL: canonical_json}},
    )


class _TerminalReporter(Protocol):
    def write_line(self, line: str | bytes, **markup: bool) -> None: ...


class _FailOnSkipPlugin:
    """Fail the pytest session if any test is skipped."""

    def __init__(self) -> None:
        self.skipped = 0

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.skipped and not hasattr(report, "wasxfail"):
            self.skipped += 1

    def pytest_sessionfinish(self, session: pytest.Session, exitstatus: int) -> None:
        if self.skipped > 0 and exitstatus == pytest.ExitCode.OK:
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(
        self,
        terminalreporter: _TerminalReporter,
        exitstatus: int,
        config: pytest.Config,
    ) -> None:
        del exitstatus, config
        if self.skipped > 0:
            terminalreporter.write_line(
                f"FAIL (--fail-on-skip): {self.skipped} test(s) were skipped.",
                red=True,
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--fail-on-skip",
        action="store_true",
        default=False,
        help="Exit non-zero if any test is skipped during the session.",
    )


def pytest_configure(config: pytest.Config) -> None:
    if config.getoption("--fail-on-skip"):
        config.pluginmanager.register(_FailOnSkipPlugin(), name="containerspec_fail_on_skip")


def make_proc(
    *,
    returncode: int | None = 0,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> MagicMock:
    """Create an autospecced ``asyncio.subprocess.Process`` double with real streams."""
    proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
    proc.pid = 12345
    proc.returncode = returncode

    stdout_reader = asyncio.StreamReader()
    if stdout:
        stdout_reader.feed_data(stdout)
    stdout_reader.feed_eof()
    proc.stdout = stdout_reader

    stderr_reader = asyncio.StreamReader()
    if stderr:
        stderr_reader.feed_data(stderr)
    stderr_reader.feed_eof()
    proc.stderr = stderr_reader

    proc.wait = AsyncMock(return_value=returncode)
    proc.terminate = MagicMock()
    proc.kill = MagicMock()
    return proc


@pytest.fixture
async def running_proc() -> tuple[MagicMock, asyncio.Event]:
    """A subprocess double whose streams and ``wait()`` block until terminated.

    ``terminate``/``kill`` stay synchronous, as they are on a real
    ``asyncio.subprocess.Process``. ``wait()`` sets the returned event and blocks
    until ``terminate()`` or ``kill()`` transitions the child to exited.
    """
    proc: MagicMock = create_autospec(asyncio.subprocess.Process, instance=True)
    proc.pid = 12345
    proc.returncode = None
    proc.stdout = asyncio.StreamReader()
    proc.stderr = asyncio.StreamReader()

    started = asyncio.Event()
    exited = asyncio.Event()

    def _terminate() -> None:
        proc.returncode = -15
        exited.set()

    def _kill() -> None:
        proc.returncode = -9
        exited.set()

    async def _wait() -> int:
        started.set()
        await exited.wait()
        assert proc.returncode is not None
        return proc.returncode

    proc.terminate = MagicMock(side_effect=_terminate)
    proc.kill = MagicMock(side_effect=_kill)
    proc.wait = AsyncMock(side_effect=_wait)
    return proc, started


def write_fresh_bytes(dest: str, payload: bytes) -> None:
    """Write ``payload`` to ``dest``, asserting ``dest`` does not yet exist."""
    path = Path(dest)
    assert not path.exists()
    path.write_bytes(payload)


def export_staging_dirs(parent: Path) -> list[Path]:
    """Return any remaining ``.containerspec-export-*`` staging directories under ``parent``."""
    return sorted(parent.glob(".containerspec-export-*"))


async def write_ext4_image(
    *, rootfs_dir: str, dest: str, size_mb: int, buildah_unshare: bool = False
) -> None:
    """Write a stub ext4 image to a fresh staging destination."""
    write_fresh_bytes(dest, EXT4_IMAGE_BYTES)


async def write_oci_archive(**kwargs: object) -> None:
    """Write a stub OCI archive to a fresh staging destination."""
    output_path = kwargs["output_path"]
    assert isinstance(output_path, str)
    write_fresh_bytes(output_path, OCI_ARCHIVE_BYTES)


def write_artifact_sidecar(
    sidecar_path: Path,
    *,
    artifact_path: Path,
    hash_16: str,
    spec_json: str = "{}",
    target_params: dict[str, Any] | None = None,
) -> None:
    """Hash ``artifact_path`` and write a matching integrity sidecar at ``sidecar_path``."""
    artifact_size, artifact_sha256 = validate_and_hash_artifact(artifact_path)
    write_sidecar(
        str(sidecar_path),
        hash_16=hash_16,
        spec_json=spec_json,
        artifact_size=artifact_size,
        artifact_sha256=artifact_sha256,
        target_params=target_params,
    )


def log_records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    """Return all captured log records matching ``event``."""
    return [rec for rec in caplog.records if rec.message == event]


def assert_no_secret_in_logs(
    caplog: pytest.LogCaptureFixture,
    secrets: Iterable[str],
) -> None:
    """Assert none of ``secrets`` appear in captured log messages or structured fields."""
    secret_list = tuple(secrets)
    for rec in caplog.records:
        message = rec.getMessage()
        for secret in secret_list:
            assert secret not in message, f"secret {secret!r} leaked in log message {message!r}"
            for field_name in ("cmd", "error", "stderr", "dockerfile", "tag", "extra_tags"):
                val = getattr(rec, field_name, None)
                if val is not None:
                    assert secret not in str(val), (
                        f"secret {secret!r} leaked in log field {field_name!r}: {val!r}"
                    )


_BUILD_CONTEXT_PREFIX = "containerspec-context-"


def cleanup_build_context(context_dir: str) -> None:
    """Remove a temporary ``containerspec-context-*`` build context directory.

    Refuses ``"."``, ``""``, or any path whose basename does not start with
    ``containerspec-context-`` so a fallback ``"."`` context can never wipe
    the working tree.
    """
    if not context_dir:
        return
    path = Path(context_dir)
    if path.name.startswith(_BUILD_CONTEXT_PREFIX) and not path.is_symlink() and path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def staged_relative_tree(spec: ImageSpec) -> tuple[set[str], set[str]]:
    """``(files, directories)`` staged for the spec's source, relative to that root.

    Stages without an embedded Dockerfile so a synthetic ``Dockerfile`` never
    appears in the root. A single directory source with an explicit
    ``context_dir`` is rooted at its repository-relative path (including ``.``,
    ``web``, and nested paths such as ``a/b``); a single directory source
    without ``context_dir`` is rooted at its ``ctx_*`` directory; multi-source
    or file-only specs are read from the staged context root. Directories are
    reported too so lazily synthesized ancestors of re-included files are
    observable alongside the staged files themselves.
    """
    context_dir, _ = spec._prepare_build_context(embed_dockerfile=False)
    try:
        staged_root = _staged_source_root(spec, Path(context_dir))
        entries = list(staged_root.rglob("*"))
        files = {p.relative_to(staged_root).as_posix() for p in entries if p.is_file()}
        dirs = {p.relative_to(staged_root).as_posix() for p in entries if p.is_dir()}
        return files, dirs
    finally:
        cleanup_build_context(context_dir)


def _local_staged_sources(spec: ImageSpec) -> list[tuple[str, str | None, bool]]:
    """Return ``(src, context_dir, is_dir)`` for every local source ``spec`` stages."""
    from containerspec import _graph
    from containerspec._staging import resolve_copy_host_path
    from containerspec.layers import BindMount, Copy, layer_mounts

    sources: list[tuple[str, str | None, bool]] = []
    for candidate in (*(stage.spec for stage in _graph.collect_stages(spec)), spec):
        for layer in candidate.layers:
            if isinstance(layer, Copy):
                for idx, src in enumerate(layer.src_paths):
                    is_dir = (
                        layer.src_is_dir[idx]
                        if idx < len(layer.src_is_dir)
                        else resolve_copy_host_path(src, layer.context_dir).is_dir()
                    )
                    sources.append((src, layer.context_dir, is_dir))
                continue
            for mount in layer_mounts(layer):
                if (
                    isinstance(mount, BindMount)
                    and mount.from_stage is None
                    and mount.from_image is None
                    and mount.source is not None
                ):
                    is_dir = resolve_copy_host_path(
                        mount.source, mount.context_dir, label="bind mount"
                    ).is_dir()
                    sources.append((mount.source, mount.context_dir, is_dir))
    return sources


def _staged_source_root(spec: ImageSpec, context_dir: Path) -> Path:
    """Derive the staged root directory from ``spec``'s local sources.

    When ``spec`` stages a single directory source with ``context_dir`` set,
    returns ``context_dir / context_relative_path(src)`` (supporting ``.``,
    ``web``, and nested paths such as ``a/b``). When ``spec`` stages a single
    directory source without ``context_dir``, returns the single ``ctx_*``
    directory. Otherwise returns ``context_dir``.
    """
    from containerspec._staging import context_relative_path

    sources = _local_staged_sources(spec)
    if len(sources) == 1:
        src, source_context_dir, is_dir = sources[0]
        if is_dir and source_context_dir is not None:
            rel = context_relative_path(src)
            return context_dir / rel if rel else context_dir
        if is_dir:
            ctx_dirs = [
                entry
                for entry in context_dir.iterdir()
                if entry.name.startswith("ctx_") and entry.is_dir()
            ]
            if len(ctx_dirs) == 1:
                return ctx_dirs[0]
    return context_dir


def staged_relative_files(spec: ImageSpec) -> set[str]:
    """Files staged for the spec's source, relative to that staged root."""
    return staged_relative_tree(spec)[0]


def integrity_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Return ``reason`` fields from captured ``containerspec.cache.integrity_failed`` records."""
    return [
        getattr(rec, "reason", "")
        for rec in log_records(caplog, "containerspec.cache.integrity_failed")
    ]


def rejected_sequence_shapes() -> list[object]:
    """Container shapes every option that promises a sequence rejects with ``TypeError``.

    Binary containers iterate into integers, sets and mappings carry no caller
    order, and a generator can only be read once, so none of them can fulfil a
    sequence option. Boundaries that intentionally accept one text value add
    their own ``str`` case; the rest add it here. Each call returns fresh values
    because a generator object is consumed on first use.
    """
    return [
        pytest.param(b"entry", id="bytes"),
        pytest.param(bytearray(b"entry"), id="bytearray"),
        pytest.param(memoryview(b"entry"), id="memoryview"),
        pytest.param({"entry"}, id="set"),
        pytest.param({"entry": "value"}, id="dict"),
        pytest.param(iter(["entry"]), id="generator"),
    ]


def exec_run_argv(line: str) -> list[str]:
    """Parse the exec-form JSON argv from a rendered ``RUN`` line."""
    assert line.startswith("RUN "), line
    return cast(list[str], json.loads(line[line.index("[") :]))


def single_run_line(dockerfile: str) -> str:
    """Return a Dockerfile's only ``RUN`` instruction line."""
    run_lines = [line for line in dockerfile.splitlines() if line.startswith("RUN ")]
    assert len(run_lines) == 1, f"expected exactly one RUN, got {run_lines}"
    return run_lines[0]


def single_run(dockerfile: str) -> list[str]:
    """Return the argv of a Dockerfile's only ``RUN`` instruction."""
    return exec_run_argv(single_run_line(dockerfile))
