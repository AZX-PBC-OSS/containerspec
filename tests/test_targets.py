from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docker.errors import APIError, ImageNotFound

import containerspec.targets as targets_mod
from containerspec import (
    AtomicCacheTarget,
    BuiltImage,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    OciArtifact,
    OciTarget,
)
from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import write_sidecar

EXT4_IMAGE_BYTES = b"ext4-image-bytes"
OCI_ARCHIVE_BYTES = b"oci-tar-bytes"
PUBLISHED_BYTES = b"previously published artifact"

PRODUCER_OUTPUT_FAULTS = [
    pytest.param("missing", FileNotFoundError, id="missing"),
    pytest.param("empty", ValueError, id="empty"),
    pytest.param("directory", ValueError, id="directory"),
]

OPERATIONAL_OSERROR_CODES = [
    pytest.param(errno.EACCES, id="eacces"),
    pytest.param(errno.EIO, id="eio"),
    pytest.param(errno.ESTALE, id="estale"),
]


async def _write_ext4_image(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
    assert not Path(dest).exists()
    Path(dest).write_bytes(EXT4_IMAGE_BYTES)


async def _write_oci2rootfs_image(
    *, oci_tar_path: str, dest: str, size_mb: int, converter_image: str
) -> None:
    assert not Path(dest).exists()
    Path(dest).write_bytes(EXT4_IMAGE_BYTES)


async def _write_oci_archive(**kwargs: object) -> None:
    output_path = kwargs["output_path"]
    assert isinstance(output_path, str)
    assert not Path(output_path).exists()
    Path(output_path).write_bytes(OCI_ARCHIVE_BYTES)


def _materialize_fault(fault: str, dest: str) -> None:
    """Leave the staged artifact missing, empty, or a directory, as a bad producer would."""
    if fault == "empty":
        Path(dest).write_bytes(b"")
    elif fault == "directory":
        Path(dest).mkdir()


def _write_artifact_sidecar(
    sidecar_path: Path,
    *,
    artifact_path: Path,
    hash_16: str,
    spec_json: str = "{}",
    target_params: dict[str, Any] | None = None,
) -> None:
    artifact_size, artifact_sha256 = validate_and_hash_artifact(artifact_path)
    write_sidecar(
        str(sidecar_path),
        hash_16=hash_16,
        spec_json=spec_json,
        artifact_size=artifact_size,
        artifact_sha256=artifact_sha256,
        target_params=target_params,
    )


def _publish_existing_artifact(path: Path, *, target_params: dict[str, Any] | None = None) -> str:
    path.write_bytes(PUBLISHED_BYTES)
    sidecar_path = Path(f"{path}.containerspec.json")
    _write_artifact_sidecar(
        sidecar_path,
        artifact_path=path,
        hash_16="previoushash1234",
        target_params=target_params,
    )
    return sidecar_path.read_text()


def _publish_existing_rootfs(tmp_path: Path, *, converter: str) -> tuple[Path, str]:
    path = tmp_path / "rootfs.ext4"
    return path, _publish_existing_artifact(
        path, target_params={"size_mb": 64, "converter": converter}
    )


def _assert_published_artifact_untouched(path: Path, sidecar_before: str) -> None:
    assert path.read_bytes() == PUBLISHED_BYTES
    assert Path(f"{path}.containerspec.json").read_text() == sidecar_before
    assert list(path.parent.glob(".containerspec-export-*")) == []


def _publish_staged_file(
    staged: Path,
    final_path: Path,
    *,
    hash_16: str,
    spec_json: str = "{}",
    target_params: dict[str, Any] | None = None,
) -> None:
    artifact_size, artifact_sha256 = validate_and_hash_artifact(staged)
    targets_mod._publish_staged_artifact(
        staged,
        final_path,
        hash_16=hash_16,
        spec_json=spec_json,
        artifact_size=artifact_size,
        artifact_sha256=artifact_sha256,
        target_params=target_params,
    )


def _assert_mid_hash_replacement_fails_closed(
    *,
    target: AtomicCacheTarget,
    artifact_path: Path,
    target_params: dict[str, Any] | None,
    expected_hit_b: object,
    replace_phase: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hash_a = "aaaaaaaaaaaaaaaa"
    hash_b = "bbbbbbbbbbbbbbbb"
    staged_a = artifact_path.parent / "staged-a.bin"
    staged_b = artifact_path.parent / "staged-b.bin"
    staged_a.write_bytes(b"generation-a-payload")
    staged_b.write_bytes(b"generation-b-payload-v2")
    _publish_staged_file(
        staged_a,
        artifact_path,
        hash_16=hash_a,
        spec_json="{}",
        target_params=target_params,
    )

    entered_hash = threading.Event()
    allow_finish_hash = threading.Event()
    real_file_sha256 = targets_mod.file_sha256
    gated = False

    def gated_file_sha256(path: Path) -> str:
        nonlocal gated
        if not gated and path == artifact_path:
            gated = True
            if replace_phase == "before_read":
                entered_hash.set()
                assert allow_finish_hash.wait(timeout=5), "publisher did not finish replacement"
                return real_file_sha256(path)
            digest = real_file_sha256(path)
            entered_hash.set()
            assert allow_finish_hash.wait(timeout=5), "publisher did not finish replacement"
            return digest
        return real_file_sha256(path)

    with (
        caplog.at_level(logging.DEBUG, logger="containerspec"),
        patch("containerspec.targets.file_sha256", side_effect=gated_file_sha256),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        reader_future = pool.submit(target.lookup_cache, hash=hash_a, client=None)
        try:
            assert entered_hash.wait(timeout=5), "lookup did not enter file_sha256"
            _publish_staged_file(
                staged_b,
                artifact_path,
                hash_16=hash_b,
                spec_json="{}",
                target_params=target_params,
            )
        finally:
            allow_finish_hash.set()
        result_a = reader_future.result(timeout=5)

    assert result_a is None
    assert _miss_reasons(caplog) == ["concurrent_update"]
    assert _integrity_reasons(caplog) == []
    assert target.lookup_cache(hash=hash_b, client=None) == expected_hit_b
    assert _integrity_reasons(caplog) == []


def _assert_mid_publication_window_fails_closed(
    *,
    target: AtomicCacheTarget,
    artifact_path: Path,
    target_params: dict[str, Any] | None,
    expected_hit_b: object,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hash_a = "aaaaaaaaaaaaaaaa"
    hash_b = "bbbbbbbbbbbbbbbb"
    bytes_b = b"generation-b-payload"
    staged_a = artifact_path.parent / "staged-a.bin"
    staged_b = artifact_path.parent / "staged-b.bin"
    staged_a.write_bytes(b"generation-a-payload")
    staged_b.write_bytes(bytes_b)
    _publish_staged_file(
        staged_a,
        artifact_path,
        hash_16=hash_a,
        spec_json="{}",
        target_params=target_params,
    )

    paused_before_sidecar = threading.Event()
    allow_write_sidecar = threading.Event()

    def gated_write_sidecar(path: str, **kwargs: Any) -> None:
        paused_before_sidecar.set()
        assert allow_write_sidecar.wait(timeout=5), "test did not resume sidecar write"
        write_sidecar(path, **kwargs)

    sidecar_path = Path(f"{artifact_path}.containerspec.json")
    with (
        caplog.at_level(logging.DEBUG, logger="containerspec"),
        patch("containerspec.targets.write_sidecar", side_effect=gated_write_sidecar),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        publish_future = pool.submit(
            _publish_staged_file,
            staged_b,
            artifact_path,
            hash_16=hash_b,
            spec_json="{}",
            target_params=target_params,
        )
        try:
            assert paused_before_sidecar.wait(timeout=5), "publisher did not reach sidecar write"
            assert artifact_path.read_bytes() == bytes_b
            assert not sidecar_path.exists()
            assert target.lookup_cache(hash=hash_a, client=None) is None
            assert target.lookup_cache(hash=hash_b, client=None) is None
        finally:
            allow_write_sidecar.set()
        publish_future.result(timeout=5)

    assert _miss_reasons(caplog) == ["sidecar_missing", "sidecar_missing"]
    assert _integrity_reasons(caplog) == []
    assert target.lookup_cache(hash=hash_b, client=None) == expected_hit_b
    assert _integrity_reasons(caplog) == []


def _assert_static_tampering_emits_integrity_failed(
    *,
    target: AtomicCacheTarget,
    artifact_path: Path,
    target_params: dict[str, Any] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    hash_a = "aaaaaaaaaaaaaaaa"
    staged_a = artifact_path.parent / "staged-a.bin"
    staged_a.write_bytes(b"AAAA-original-payload")
    _publish_staged_file(
        staged_a,
        artifact_path,
        hash_16=hash_a,
        spec_json="{}",
        target_params=target_params,
    )

    artifact_path.write_bytes(b"BBBB-original-payload")
    with caplog.at_level(logging.DEBUG, logger="containerspec"):
        assert target.lookup_cache(hash=hash_a, client=None) is None
        artifact_path.write_bytes(b"short")
        assert target.lookup_cache(hash=hash_a, client=None) is None

    assert _integrity_reasons(caplog) == ["artifact_sha256_mismatch", "artifact_size_mismatch"]
    assert _miss_reasons(caplog) == []


class TestDockerTarget:
    def test_name(self) -> None:
        target = DockerTarget(name="warden/vllm")
        assert target.name == "warden/vllm"
        assert isinstance(target, AtomicCacheTarget)

    def test_needs_client_true(self) -> None:
        assert DockerTarget(name="x").needs_client is True

    def test_exists_true_when_image_in_daemon(self) -> None:
        client = MagicMock()
        client.images.get.return_value = MagicMock()
        target = DockerTarget(name="warden/test")
        assert target.exists(hash="abc123", client=client) is True

    def test_exists_false_when_not_found(self) -> None:
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        target = DockerTarget(name="warden/test")
        assert target.exists(hash="abc123", client=client) is False

    @pytest.mark.parametrize(
        "exc",
        [
            pytest.param(APIError("daemon unavailable"), id="api-error"),
            pytest.param(ConnectionError("socket refused"), id="connection-error"),
        ],
    )
    def test_exists_propagates_daemon_errors(self, exc: Exception) -> None:
        client = MagicMock()
        client.images.get.side_effect = exc
        target = DockerTarget(name="warden/test")
        with pytest.raises(type(exc)):
            target.exists(hash="abc123", client=client)

    def test_lookup_cache_returns_built_image_in_one_lookup(self) -> None:
        image = MagicMock()
        image.id = "sha256:local-image-id"
        client = MagicMock()
        client.images.get.return_value = image
        target = DockerTarget(name="warden/test")

        result = target.lookup_cache(hash="abc123def4567890", client=client)

        assert result == BuiltImage(
            tag="warden/test:sha-abc123def4567890",
            digest="sha256:local-image-id",
        )
        client.images.get.assert_called_once_with("warden/test:sha-abc123def4567890")

    def test_lookup_cache_returns_none_on_miss_or_no_client(self) -> None:
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        target = DockerTarget(name="warden/test")
        assert target.lookup_cache(hash="abc123", client=client) is None
        assert target.lookup_cache(hash="abc123", client=None) is None

    @pytest.mark.parametrize(
        "exc",
        [
            pytest.param(APIError("daemon unavailable"), id="api-error"),
            pytest.param(ConnectionError("socket refused"), id="connection-error"),
        ],
    )
    def test_lookup_cache_propagates_daemon_errors(self, exc: Exception) -> None:
        client = MagicMock()
        client.images.get.side_effect = exc
        target = DockerTarget(name="warden/test")
        with pytest.raises(type(exc)):
            target.lookup_cache(hash="abc123", client=client)

    def test_result_from_cache(self) -> None:
        target = DockerTarget(name="warden/test")
        result = target.result_from_cache(hash="abc123def4567890", client=None)
        assert isinstance(result, BuiltImage)
        assert result.tag == "warden/test:sha-abc123def4567890"
        assert result.digest is None

    def test_result_from_cache_propagates_image_not_found(self) -> None:
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("pruned")
        target = DockerTarget(name="warden/test")
        with pytest.raises(ImageNotFound):
            target.result_from_cache(hash="abc123def4567890", client=client)

    @pytest.mark.asyncio
    async def test_export_reports_local_daemon_digest_off_the_event_loop_thread(self) -> None:
        loop_thread = threading.get_ident()
        lookup_threads: list[int] = []
        image = MagicMock()
        image.id = "sha256:local-image-id"

        def get_image(tag: str) -> Any:
            lookup_threads.append(threading.get_ident())
            return image

        client = MagicMock()
        client.images.get.side_effect = get_image
        target = DockerTarget(name="warden/test")

        result = await target.export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=client,
            backend=AsyncMock(),
            pull=False,
        )

        assert result.digest == "sha256:local-image-id"
        assert len(lookup_threads) == 1
        assert lookup_threads[0] != loop_thread
        client.images.get.assert_called_once_with("warden/test:sha-abc123def4567890")

    def test_result_from_cache_reports_local_daemon_digest(self) -> None:
        image = MagicMock()
        image.id = "sha256:local-image-id"
        client = MagicMock()
        client.images.get.return_value = image

        result = DockerTarget(name="warden/test").result_from_cache(
            hash="abc123def4567890", client=client
        )

        assert result.tag == "warden/test:sha-abc123def4567890"
        assert result.digest == "sha256:local-image-id"
        client.images.get.assert_called_once_with("warden/test:sha-abc123def4567890")

    @pytest.mark.asyncio
    async def test_export_digest_lookup_failure_warns_and_omits_digest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = MagicMock()
        client.images.get.side_effect = RuntimeError("image vanished")

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            result = await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=client,
                backend=AsyncMock(),
                pull=False,
            )

        assert result.digest is None
        records = _log_records(caplog, "containerspec.docker.digest_unavailable")
        assert len(records) == 1
        assert getattr(records[0], "tag", None) == "warden/test:sha-abc123def4567890"
        assert "image vanished" in getattr(records[0], "error", "")


class TestFirecrackerRootfsTarget:
    def test_defaults(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4")
        assert t.size_mb == 1024

    def test_needs_client_false(self) -> None:
        assert FirecrackerRootfsTarget(path="/tmp/x").needs_client is False

    def test_exists_false_when_no_sidecar(self, tmp_path: Path) -> None:
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"))
        assert target.exists(hash="abc123def4567890", client=None) is False

    def test_exists_true_when_sidecar_hash_matches(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"fake ext4")
        sidecar = tmp_path / "rootfs.ext4.containerspec.json"
        _write_artifact_sidecar(
            sidecar,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={"size_mb": 1024, "converter": "mke2fs"},
        )
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        assert target.exists(hash="abc123def4567890", client=None) is True

    def test_exists_false_when_sidecar_hash_mismatch(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"fake ext4")
        sidecar = tmp_path / "rootfs.ext4.containerspec.json"
        sidecar.write_text(json.dumps({"hash": "differenthash1234", "spec": {}}))
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        assert target.exists(hash="abc123def4567890", client=None) is False

    def test_result_from_cache(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"fake")
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=2048)
        result = target.result_from_cache(hash="abc123def4567890", client=None)
        assert isinstance(result, FirecrackerRootfs)
        assert result.path == str(rootfs_path)
        assert result.hash == "abc123def4567890"
        assert result.size_mb == 2048

    def test_lookup_cache_conforms_to_atomic_cache_target(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        assert isinstance(target, AtomicCacheTarget)
        assert target.lookup_cache(hash="abc123def4567890", client=None) is None

        rootfs_path.write_bytes(b"fake ext4")
        _write_artifact_sidecar(
            tmp_path / "rootfs.ext4.containerspec.json",
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        assert target.lookup_cache(hash="abc123def4567890", client=None) == FirecrackerRootfs(
            path=str(rootfs_path), hash="abc123def4567890", size_mb=512
        )

    @pytest.mark.parametrize("replace_phase", ["before_read", "after_read"])
    def test_lookup_cache_mid_hash_replacement_fails_closed(
        self, tmp_path: Path, replace_phase: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        _assert_mid_hash_replacement_fails_closed(
            target=target,
            artifact_path=rootfs_path,
            target_params={"size_mb": 512, "converter": "mke2fs"},
            expected_hit_b=FirecrackerRootfs(
                path=str(rootfs_path), hash="bbbbbbbbbbbbbbbb", size_mb=512
            ),
            replace_phase=replace_phase,
            caplog=caplog,
        )

    def test_lookup_cache_mid_publication_window_returns_sidecar_missing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        _assert_mid_publication_window_fails_closed(
            target=target,
            artifact_path=rootfs_path,
            target_params={"size_mb": 512, "converter": "mke2fs"},
            expected_hit_b=FirecrackerRootfs(
                path=str(rootfs_path), hash="bbbbbbbbbbbbbbbb", size_mb=512
            ),
            caplog=caplog,
        )

    def test_lookup_cache_static_tampering_emits_integrity_failed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        _assert_static_tampering_emits_integrity_failed(
            target=target,
            artifact_path=rootfs_path,
            target_params={"size_mb": 512, "converter": "mke2fs"},
            caplog=caplog,
        )


class TestFirecrackerRootfsConverter:
    def test_default_converter_is_mke2fs(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4")
        assert t.converter == "mke2fs"

    def test_oci2rootfs_converter(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter="oci2rootfs")
        assert t.converter == "oci2rootfs"
        assert t.converter_image == "oci2rootfs:latest"

    def test_oci2rootfs_needs_client(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter="oci2rootfs")
        assert t.needs_client is True

    def test_mke2fs_does_not_need_client(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter="mke2fs")
        assert t.needs_client is False

    def test_custom_converter_image(self) -> None:
        t = FirecrackerRootfsTarget(
            path="/tmp/rootfs.ext4",
            converter="oci2rootfs",
            converter_image="myreg/oci2rootfs:v2",
        )
        assert t.converter_image == "myreg/oci2rootfs:v2"


class TestFirecrackerRootfsExport:
    @pytest.mark.asyncio
    async def test_export_extracts_bare_hash_and_writes_sidecar(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = AsyncMock()

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=_write_ext4_image) as create,
        ):
            result = await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        backend.solve_and_export.assert_awaited_once()
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["output_type"] == "local"
        assert kwargs["pull"] is False
        assert kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}
        assert kwargs["context_path"] == "."
        # Staging happens in a same-parent directory, and the exported tree stays
        # separate from the ext4 image it is packed into.
        create_kwargs = create.call_args.kwargs
        assert Path(create_kwargs["dest"]).parent.parent == rootfs_path.parent
        assert Path(create_kwargs["rootfs_dir"]) != Path(create_kwargs["dest"]).parent
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        # Sidecar stores the bare 16-char hash, artifact integrity metadata, and target params.
        sidecar = json.loads((tmp_path / "rootfs.ext4.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert "sha-" not in sidecar["hash"]
        assert sidecar["artifact_size"] == len(EXT4_IMAGE_BYTES)
        assert sidecar["artifact_sha256"] == hashlib.sha256(EXT4_IMAGE_BYTES).hexdigest()
        assert sidecar["target_params"] == {"size_mb": 64, "converter": "mke2fs"}
        assert target.exists(hash="abc123def4567890", client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []
        # Result carries the bare hash, consistent with result_from_cache.
        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == "abc123def4567890"
        assert result.path == str(rootfs_path)
        assert result.size_mb == 64

    @pytest.mark.asyncio
    async def test_mke2fs_export_forwards_custom_context_path(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        context_dir = tmp_path / "staged-context"
        context_dir.mkdir()
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = AsyncMock()
        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=_write_ext4_image),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
                context_path=str(context_dir),
            )
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["context_path"] == str(context_dir)
        assert kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}

    @pytest.mark.asyncio
    async def test_oci2rootfs_export_invokes_converter_and_writes_sidecar(
        self, tmp_path: Path
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(
            path=str(rootfs_path),
            size_mb=128,
            converter="oci2rootfs",
            converter_image="myreg/oci2rootfs:v2",
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        with patch(
            "containerspec.targets.convert_oci_to_rootfs",
            side_effect=_write_oci2rootfs_image,
        ) as mock_conv:
            result = await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=True,
            )
        backend.solve_and_export.assert_awaited_once()
        solve_kwargs = backend.solve_and_export.call_args.kwargs
        assert solve_kwargs["output_type"] == "oci"
        assert solve_kwargs["pull"] is True
        assert solve_kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}
        assert solve_kwargs["context_path"] == "."
        mock_conv.assert_awaited_once()
        conv_kwargs = mock_conv.call_args.kwargs
        assert Path(conv_kwargs["dest"]) != rootfs_path
        assert Path(conv_kwargs["dest"]).parent.parent == rootfs_path.parent
        assert conv_kwargs["size_mb"] == 128
        assert conv_kwargs["converter_image"] == "myreg/oci2rootfs:v2"
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        sidecar = json.loads((tmp_path / "rootfs.ext4.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert sidecar["artifact_size"] == len(EXT4_IMAGE_BYTES)
        assert sidecar["target_params"] == {
            "size_mb": 128,
            "converter": "oci2rootfs",
            "converter_image": "myreg/oci2rootfs:v2",
        }
        assert target.exists(hash="abc123def4567890", client=None) is True
        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == "abc123def4567890"
        assert result.size_mb == 128

    @pytest.mark.asyncio
    async def test_oci2rootfs_export_forwards_custom_context_path(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        context_dir = tmp_path / "staged-context"
        context_dir.mkdir()
        target = FirecrackerRootfsTarget(
            path=str(rootfs_path),
            size_mb=128,
            converter="oci2rootfs",
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive
        with patch(
            "containerspec.targets.convert_oci_to_rootfs",
            side_effect=_write_oci2rootfs_image,
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
                context_path=str(context_dir),
            )
        solve_kwargs = backend.solve_and_export.call_args.kwargs
        assert solve_kwargs["context_path"] == str(context_dir)
        assert solve_kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}

    @pytest.mark.asyncio
    async def test_export_writes_sidecar_off_the_event_loop_thread(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = AsyncMock()
        loop_thread = threading.get_ident()
        sidecar_threads: list[int] = []

        def record_thread(path: str, **kwargs: Any) -> None:
            sidecar_threads.append(threading.get_ident())
            write_sidecar(path, **kwargs)

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=_write_ext4_image),
            patch("containerspec.targets.write_sidecar", side_effect=record_thread),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        assert len(sidecar_threads) == 1
        assert sidecar_threads[0] != loop_thread
        assert (tmp_path / "rootfs.ext4.containerspec.json").is_file()


class TestOciTarget:
    def test_needs_client_false(self) -> None:
        assert OciTarget(path="/tmp/tar.tar").needs_client is False

    def test_exists_false_when_no_sidecar(self, tmp_path: Path) -> None:
        target = OciTarget(path=str(tmp_path / "tar.tar"))
        assert target.exists(hash="abc123", client=None) is False

    def test_exists_true_when_sidecar_hash_matches(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        oci_path.write_bytes(b"fake tar")
        sidecar = tmp_path / "tar.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        target = OciTarget(path=str(oci_path))
        assert target.exists(hash="abc123def4567890", client=None) is True

    def test_result_from_cache(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        oci_path.write_bytes(b"fake tar")
        target = OciTarget(path=str(oci_path))
        result = target.result_from_cache(hash="abc123def4567890", client=None)
        assert isinstance(result, OciArtifact)
        assert result.path == str(oci_path)
        assert result.hash == "abc123def4567890"

    def test_lookup_cache_conforms_to_atomic_cache_target(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        assert isinstance(target, AtomicCacheTarget)
        assert target.lookup_cache(hash="abc123def4567890", client=None) is None

        oci_path.write_bytes(b"fake tar")
        _write_artifact_sidecar(
            tmp_path / "tar.tar.containerspec.json",
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        assert target.lookup_cache(hash="abc123def4567890", client=None) == OciArtifact(
            path=str(oci_path), hash="abc123def4567890"
        )

    @pytest.mark.parametrize("replace_phase", ["before_read", "after_read"])
    def test_lookup_cache_mid_hash_replacement_fails_closed(
        self, tmp_path: Path, replace_phase: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        _assert_mid_hash_replacement_fails_closed(
            target=target,
            artifact_path=oci_path,
            target_params=None,
            expected_hit_b=OciArtifact(path=str(oci_path), hash="bbbbbbbbbbbbbbbb"),
            replace_phase=replace_phase,
            caplog=caplog,
        )

    def test_lookup_cache_mid_publication_window_returns_sidecar_missing(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        _assert_mid_publication_window_fails_closed(
            target=target,
            artifact_path=oci_path,
            target_params=None,
            expected_hit_b=OciArtifact(path=str(oci_path), hash="bbbbbbbbbbbbbbbb"),
            caplog=caplog,
        )

    def test_lookup_cache_static_tampering_emits_integrity_failed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        _assert_static_tampering_emits_integrity_failed(
            target=target,
            artifact_path=oci_path,
            target_params=None,
            caplog=caplog,
        )


class TestOciExport:
    @pytest.mark.asyncio
    async def test_export_publishes_produced_bytes_and_writes_sidecar(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        result = await target.export(
            dockerfile="FROM base\n",
            tag="containerspec-oci:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=True,
        )
        kwargs = backend.solve_and_export.call_args.kwargs
        assert kwargs["output_type"] == "oci"
        # The producer writes into a private staging path that keeps the final name
        # and shares its parent directory, so publication is a single atomic rename.
        staged = Path(kwargs["output_path"])
        assert staged.name == oci_path.name
        assert staged.parent.parent == oci_path.parent
        # OCI target passes labels (not an empty dict).
        assert kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}
        assert kwargs["pull"] is True
        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        sidecar = json.loads((tmp_path / "tar.tar.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert sidecar["artifact_size"] == len(OCI_ARCHIVE_BYTES)
        assert sidecar["artifact_sha256"] == hashlib.sha256(OCI_ARCHIVE_BYTES).hexdigest()
        assert target.exists(hash="abc123def4567890", client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []
        assert isinstance(result, OciArtifact)
        assert result.hash == "abc123def4567890"
        assert result.path == str(oci_path)

    @pytest.mark.asyncio
    async def test_export_creates_missing_parent_directories(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "nested" / "artifacts" / "image.tar"
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        await OciTarget(path=str(oci_path)).export(
            dockerfile="FROM base\n",
            tag="containerspec-oci:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is True

    @pytest.mark.asyncio
    async def test_export_writes_sidecar_off_the_event_loop_thread(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive
        loop_thread = threading.get_ident()
        sidecar_threads: list[int] = []

        def record_thread(path: str, **kwargs: Any) -> None:
            sidecar_threads.append(threading.get_ident())
            write_sidecar(path, **kwargs)

        with patch("containerspec.targets.write_sidecar", side_effect=record_thread):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        assert len(sidecar_threads) == 1
        assert sidecar_threads[0] != loop_thread
        assert (tmp_path / "tar.tar.containerspec.json").is_file()


def _log_records(caplog: pytest.LogCaptureFixture, event: str) -> list[logging.LogRecord]:
    return [rec for rec in caplog.records if rec.message == event]


def _integrity_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        getattr(rec, "reason", "")
        for rec in _log_records(caplog, "containerspec.cache.integrity_failed")
    ]


def _miss_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [getattr(rec, "reason", "") for rec in _log_records(caplog, "containerspec.cache.miss")]


class TestSidecarCacheIntegrity:
    def test_cold_miss_is_silent(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                FirecrackerRootfsTarget(path=str(tmp_path / "missing.ext4")).exists(
                    hash="abc123def4567890", client=None
                )
                is False
            )
            assert (
                OciTarget(path=str(tmp_path / "missing.tar")).exists(
                    hash="abc123def4567890", client=None
                )
                is False
            )
        assert _miss_reasons(caplog) == []
        assert _integrity_reasons(caplog) == []

    def test_missing_artifact_with_matching_sidecar_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(str(sidecar_path), hash_16="abc123def4567890", spec_json="{}")
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash="abc123def4567890", client=None) is False

            oci_path = tmp_path / "image.tar"
            oci_sidecar = tmp_path / "image.tar.containerspec.json"
            write_sidecar(str(oci_sidecar), hash_16="abc123def4567890", spec_json="{}")
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == [
            "artifact_missing_or_not_file",
            "artifact_missing_or_not_file",
        ]
        assert _miss_reasons(caplog) == []

    def test_artifact_without_sidecar_is_a_routine_miss(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _miss_reasons(caplog) == ["sidecar_missing"]
        assert _integrity_reasons(caplog) == []

    def test_zero_byte_artifact_with_matching_sidecar_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(EXT4_IMAGE_BYTES)
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
        )
        rootfs_path.write_bytes(b"")
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["artifact_empty"]
        assert _miss_reasons(caplog) == []

    def test_directory_at_artifact_path_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        artifact_dir = tmp_path / "rootfs.ext4"
        artifact_dir.mkdir()
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        sidecar_path.write_text(json.dumps({"hash": "abc123def4567890", "spec": {}}))
        target = FirecrackerRootfsTarget(path=str(artifact_dir))
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert target.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["artifact_missing_or_not_file"]

    def test_valid_untouched_artifact_returns_true(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid oci archive payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is True
            )
        assert _integrity_reasons(caplog) == []

    def test_legacy_sidecar_missing_integrity_fields_fails_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"legacy rootfs payload")
        rootfs_sidecar = tmp_path / "rootfs.ext4.containerspec.json"
        rootfs_sidecar.write_text(json.dumps({"hash": "abc123def4567890", "spec": {}}))

        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"legacy oci payload")
        oci_sidecar = tmp_path / "image.tar.containerspec.json"
        oci_sidecar.write_text(json.dumps({"hash": "abc123def4567890", "spec": {}}))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                FirecrackerRootfsTarget(path=str(rootfs_path)).exists(
                    hash="abc123def4567890", client=None
                )
                is False
            )
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _miss_reasons(caplog) == ["missing_target_params", "missing_artifact_size"]
        assert _integrity_reasons(caplog) == []

    def test_sidecar_missing_sha256_fails_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        payload = b"oci payload"
        oci_path.write_bytes(payload)
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "hash": "abc123def4567890",
                    "spec": {},
                    "artifact_size": len(payload),
                }
            )
        )
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _miss_reasons(caplog) == ["missing_artifact_sha256"]
        assert _integrity_reasons(caplog) == []

    def test_sidecar_non_string_sha256_fails_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        payload = b"oci payload"
        oci_path.write_bytes(payload)
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "hash": "abc123def4567890",
                    "spec": {},
                    "artifact_size": len(payload),
                    "artifact_sha256": 12345,
                }
            )
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["artifact_sha256_mismatch"]

    def test_sidecar_bool_artifact_size_fails_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"x")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        sidecar_path.write_text(
            json.dumps(
                {
                    "hash": "abc123def4567890",
                    "spec": {},
                    "artifact_size": True,
                    "artifact_sha256": "unused",
                }
            )
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["artifact_size_mismatch"]

    def test_modified_size_artifact_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"original artifact content")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        oci_path.write_bytes(b"truncated")
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["artifact_size_mismatch"]

    def test_same_size_tampered_bytes_artifact_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"AAAA-original-payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        oci_path.write_bytes(b"BBBB-original-payload")
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["artifact_sha256_mismatch"]

    def test_artifact_read_error_logs_reason_and_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        with (
            patch("containerspec.targets.file_sha256", side_effect=OSError("io error")),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["artifact_read_error"]

    def test_rootfs_changed_size_mb_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        same_size = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        assert same_size.exists(hash="abc123def4567890", client=None) is True

        different_size = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=1024)
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert different_size.exists(hash="abc123def4567890", client=None) is False
        assert _miss_reasons(caplog) == ["target_params_mismatch"]
        assert _integrity_reasons(caplog) == []

    def test_rootfs_changed_converter_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        mke2fs_target = FirecrackerRootfsTarget(
            path=str(rootfs_path), size_mb=512, converter="mke2fs"
        )
        assert mke2fs_target.exists(hash="abc123def4567890", client=None) is True

        oci2rootfs_target = FirecrackerRootfsTarget(
            path=str(rootfs_path), size_mb=512, converter="oci2rootfs"
        )
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert oci2rootfs_target.exists(hash="abc123def4567890", client=None) is False
        assert _miss_reasons(caplog) == ["target_params_mismatch"]
        assert _integrity_reasons(caplog) == []

    def test_rootfs_changed_converter_image_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={
                "size_mb": 512,
                "converter": "oci2rootfs",
                "converter_image": "oci2rootfs:v1",
            },
        )
        v1_target = FirecrackerRootfsTarget(
            path=str(rootfs_path),
            size_mb=512,
            converter="oci2rootfs",
            converter_image="oci2rootfs:v1",
        )
        assert v1_target.exists(hash="abc123def4567890", client=None) is True

        v2_target = FirecrackerRootfsTarget(
            path=str(rootfs_path),
            size_mb=512,
            converter="oci2rootfs",
            converter_image="oci2rootfs:v2",
        )
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert v2_target.exists(hash="abc123def4567890", client=None) is False
        assert _miss_reasons(caplog) == ["target_params_mismatch"]
        assert _integrity_reasons(caplog) == []

    @pytest.mark.parametrize("raw_content", ["not valid json", "[]", '"abc123def4567890"', "42"])
    def test_corrupt_or_non_dict_sidecar_returns_false(
        self, tmp_path: Path, raw_content: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        sidecar_path.write_text(raw_content)
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["sidecar_corrupt"]

    def test_hash_mismatch_logs_miss_and_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="differenthash1234",
        )
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _miss_reasons(caplog) == ["hash_mismatch"]
        assert _integrity_reasons(caplog) == []

    def test_unreadable_sidecar_is_an_integrity_failure(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        (tmp_path / "image.tar.containerspec.json").mkdir()
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["sidecar_read_error"]
        assert _miss_reasons(caplog) == []

    def test_cache_rejection_logs_carry_artifact_hash_and_reason(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"original payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        target = OciTarget(path=str(oci_path))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash="0000000000000000", client=None) is False
            oci_path.write_bytes(b"modified payload")
            assert target.exists(hash="abc123def4567890", client=None) is False

        (miss,) = _log_records(caplog, "containerspec.cache.miss")
        (failed,) = _log_records(caplog, "containerspec.cache.integrity_failed")
        assert (getattr(miss, "artifact", ""), getattr(miss, "hash", "")) == (
            str(oci_path),
            "0000000000000000",
        )
        assert getattr(miss, "reason", "") == "hash_mismatch"
        assert miss.levelno == logging.DEBUG
        assert (getattr(failed, "artifact", ""), getattr(failed, "hash", "")) == (
            str(oci_path),
            "abc123def4567890",
        )
        assert getattr(failed, "reason", "") == "artifact_sha256_mismatch"
        assert failed.levelno == logging.WARNING

    @pytest.mark.parametrize("err_no", OPERATIONAL_OSERROR_CODES)
    def test_artifact_stat_operational_oserror_logs_error_and_errno(
        self, tmp_path: Path, err_no: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        real_stat = os.stat
        message = os.strerror(err_no)

        def failing_stat(path: os.PathLike[str] | str, *args: Any, **kwargs: Any) -> os.stat_result:
            if Path(path) == oci_path:
                raise OSError(err_no, message, str(path))
            return real_stat(path, *args, **kwargs)

        with (
            patch("containerspec.targets.os.stat", side_effect=failing_stat),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        assert _miss_reasons(caplog) == []
        (failed,) = _log_records(caplog, "containerspec.cache.integrity_failed")
        assert failed.levelno == logging.WARNING
        assert getattr(failed, "reason", None) == "artifact_read_error"
        assert getattr(failed, "errno", None) == err_no
        assert message in getattr(failed, "error", "")

    @pytest.mark.parametrize("err_no", OPERATIONAL_OSERROR_CODES)
    def test_artifact_read_operational_oserror_logs_error_and_errno(
        self, tmp_path: Path, err_no: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        message = os.strerror(err_no)

        with (
            patch(
                "containerspec.targets.file_sha256",
                side_effect=OSError(err_no, message, str(oci_path)),
            ),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        assert _miss_reasons(caplog) == []
        (failed,) = _log_records(caplog, "containerspec.cache.integrity_failed")
        assert failed.levelno == logging.WARNING
        assert getattr(failed, "reason", None) == "artifact_read_error"
        assert getattr(failed, "errno", None) == err_no
        assert message in getattr(failed, "error", "")

    @pytest.mark.parametrize("err_no", OPERATIONAL_OSERROR_CODES)
    def test_sidecar_read_operational_oserror_logs_error_and_errno(
        self, tmp_path: Path, err_no: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        real_open = Path.open
        message = os.strerror(err_no)

        def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == sidecar_path:
                raise OSError(err_no, message, str(self))
            return real_open(self, *args, **kwargs)

        with (
            patch.object(Path, "open", failing_open),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        assert _miss_reasons(caplog) == []
        (failed,) = _log_records(caplog, "containerspec.cache.integrity_failed")
        assert failed.levelno == logging.WARNING
        assert getattr(failed, "reason", None) == "sidecar_read_error"
        assert getattr(failed, "errno", None) == err_no
        assert message in getattr(failed, "error", "")

    @pytest.mark.parametrize("err_no", OPERATIONAL_OSERROR_CODES)
    def test_post_hash_stat_operational_oserror_logs_error_and_errno(
        self, tmp_path: Path, err_no: int, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        real_stat = os.stat
        message = os.strerror(err_no)
        artifact_stat_calls = 0

        def fail_second_artifact_stat(
            path: os.PathLike[str] | str, *args: Any, **kwargs: Any
        ) -> os.stat_result:
            nonlocal artifact_stat_calls
            if Path(path) == oci_path:
                artifact_stat_calls += 1
                if artifact_stat_calls == 2:
                    raise OSError(err_no, message, str(path))
            return real_stat(path, *args, **kwargs)

        with (
            patch("containerspec.targets.os.stat", side_effect=fail_second_artifact_stat),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        assert _miss_reasons(caplog) == []
        (failed,) = _log_records(caplog, "containerspec.cache.integrity_failed")
        assert failed.levelno == logging.WARNING
        assert getattr(failed, "reason", None) == "artifact_read_error"
        assert getattr(failed, "errno", None) == err_no
        assert message in getattr(failed, "error", "")

    def test_concurrent_file_not_found_during_hashing_is_routine_miss(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )

        with (
            patch(
                "containerspec.targets.file_sha256",
                side_effect=FileNotFoundError(
                    errno.ENOENT, os.strerror(errno.ENOENT), str(oci_path)
                ),
            ),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        (miss,) = _log_records(caplog, "containerspec.cache.miss")
        assert miss.levelno == logging.DEBUG
        assert getattr(miss, "reason", None) == "concurrent_update"
        assert _integrity_reasons(caplog) == []

    def test_artifact_and_sidecar_vanishing_before_stat_is_routine_miss(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        _write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        real_stat = os.stat

        def vanish_then_stat(
            path: os.PathLike[str] | str, *args: Any, **kwargs: Any
        ) -> os.stat_result:
            if Path(path) == oci_path:
                oci_path.unlink(missing_ok=True)
                sidecar_path.unlink(missing_ok=True)
            return real_stat(path, *args, **kwargs)

        with (
            patch("containerspec.targets.os.stat", side_effect=vanish_then_stat),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        (miss,) = _log_records(caplog, "containerspec.cache.miss")
        assert miss.levelno == logging.DEBUG
        assert getattr(miss, "reason", None) == "concurrent_update"
        assert _integrity_reasons(caplog) == []


class TestExportPublicationFailures:
    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_mke2fs_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        rootfs_path, sidecar_before = _publish_existing_rootfs(tmp_path, converter="mke2fs")

        async def produce_invalid(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
            _materialize_fault(fault, dest)

        with (
            patch("containerspec.targets.check_mke2fs"),
            patch("containerspec.targets.create_ext4", side_effect=produce_invalid),
            pytest.raises(expected_error),
        ):
            await FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64).export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=AsyncMock(),
                pull=False,
            )

        _assert_published_artifact_untouched(rootfs_path, sidecar_before)

    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_oci2rootfs_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        rootfs_path, sidecar_before = _publish_existing_rootfs(tmp_path, converter="oci2rootfs")

        async def produce_invalid(
            *, oci_tar_path: str, dest: str, size_mb: int, converter_image: str
        ) -> None:
            _materialize_fault(fault, dest)

        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive
        with (
            patch("containerspec.targets.convert_oci_to_rootfs", side_effect=produce_invalid),
            pytest.raises(expected_error),
        ):
            await FirecrackerRootfsTarget(
                path=str(rootfs_path), size_mb=64, converter="oci2rootfs"
            ).export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(rootfs_path, sidecar_before)

    @pytest.mark.parametrize(("fault", "expected_error"), PRODUCER_OUTPUT_FAULTS)
    @pytest.mark.asyncio
    async def test_oci_invalid_output_preserves_published_artifact(
        self, tmp_path: Path, fault: str, expected_error: type[Exception]
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        backend = AsyncMock()

        async def produce_invalid(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            assert isinstance(output_path, str)
            _materialize_fault(fault, output_path)

        backend.solve_and_export.side_effect = produce_invalid
        with pytest.raises(expected_error):
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_producer_failure_preserves_published_artifact(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        backend = AsyncMock()
        backend.solve_and_export.side_effect = RuntimeError("buildah failed")

        with pytest.raises(RuntimeError, match="buildah failed"):
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_cancelled_export_cleans_staging_and_preserves_published_artifact(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        started = asyncio.Event()
        backend = AsyncMock()

        async def produce_then_hang(**kwargs: object) -> None:
            started.set()
            await asyncio.Event().wait()

        backend.solve_and_export.side_effect = produce_then_hang
        task = asyncio.create_task(
            OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        _assert_published_artifact_untouched(oci_path, sidecar_before)

    @pytest.mark.asyncio
    async def test_cancellation_waits_for_finalization_before_cleanup(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        _publish_existing_artifact(oci_path)
        hash_16 = "abc123def4567890"
        sidecar_started = threading.Event()
        finish_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        def finish_in_background(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert finish_sidecar.wait(timeout=5), "test did not release finalization"
            write_sidecar(path, **kwargs)
            sidecar_finished.set()

        with patch("containerspec.targets.write_sidecar", side_effect=finish_in_background):
            task = asyncio.create_task(
                OciTarget(path=str(oci_path)).export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(sidecar_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)

            try:
                assert not task.done()
                assert list(tmp_path.glob(".containerspec-export-*"))
            finally:
                finish_sidecar.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                assert await asyncio.to_thread(sidecar_finished.wait, 5)

        assert OciTarget(path=str(oci_path)).exists(hash=hash_16, client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_stalled_finalization_times_out_tracks_worker_and_reclaims_export_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        sidecar_started = threading.Event()
        release_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        def stalled_write_sidecar(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert release_sidecar.wait(timeout=5), "test did not release stalled finalization"
            try:
                write_sidecar(path, **kwargs)
            finally:
                sidecar_finished.set()

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)
        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.targets.write_sidecar", side_effect=stalled_write_sidecar),
                pytest.raises(TimeoutError, match="Artifact finalization"),
            ):
                await target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            assert sidecar_started.is_set()
            (slow_log,) = _log_records(caplog, "containerspec.export.finalization_slow")
            assert getattr(slow_log, "operation", None) == "publish_artifact"
            assert getattr(slow_log, "path", None) == str(oci_path)
            retained_dirs = list(tmp_path.glob(".containerspec-export-*"))
            assert len(retained_dirs) == 1
            assert getattr(slow_log, "export_dir", None) == str(retained_dirs[0])
            assert isinstance(getattr(slow_log, "elapsed_seconds", None), float)

            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            # Without the sidecar, cache lookup must fail closed.
            assert target.lookup_cache(hash=hash_16, client=None) is None
        finally:
            release_sidecar.set()
            if sidecar_started.is_set():
                assert await asyncio.to_thread(sidecar_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        assert target.lookup_cache(hash=hash_16, client=None) == OciArtifact(
            path=str(oci_path), hash=hash_16
        )
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancelled_stalled_finalization_raises_cancelled_and_reclaims_export_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        sidecar_started = threading.Event()
        release_sidecar = threading.Event()
        sidecar_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        def stalled_write_sidecar(path: str, **kwargs: Any) -> None:
            sidecar_started.set()
            assert release_sidecar.wait(timeout=5), "test did not release stalled finalization"
            try:
                write_sidecar(path, **kwargs)
            finally:
                sidecar_finished.set()

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)
        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch("containerspec.targets.write_sidecar", side_effect=stalled_write_sidecar),
            ):
                task = asyncio.create_task(
                    target.export(
                        dockerfile="FROM base\n",
                        tag=f"containerspec-oci:sha-{hash_16}",
                        canonical_json='{"base": {}}',
                        client=None,
                        backend=backend,
                        pull=False,
                    )
                )
                assert await asyncio.to_thread(sidecar_started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

            (slow_log,) = _log_records(caplog, "containerspec.export.finalization_slow")
            assert getattr(slow_log, "operation", None) == "publish_artifact"
            assert getattr(slow_log, "path", None) == str(oci_path)
            retained_dirs = list(tmp_path.glob(".containerspec-export-*"))
            assert len(retained_dirs) == 1
            assert getattr(slow_log, "export_dir", None) == str(retained_dirs[0])
            assert isinstance(getattr(slow_log, "elapsed_seconds", None), float)

            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            assert target.lookup_cache(hash=hash_16, client=None) is None
        finally:
            release_sidecar.set()
            if sidecar_started.is_set():
                assert await asyncio.to_thread(sidecar_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        assert target.lookup_cache(hash=hash_16, client=None) == OciArtifact(
            path=str(oci_path), hash=hash_16
        )
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_slow_hashing_beyond_finalization_timeout_succeeds_without_warning(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        hash_started = threading.Event()
        release_hash = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        def slow_hash(staged: Path) -> tuple[int, str]:
            hash_started.set()
            assert release_hash.wait(timeout=5), "test did not release slow hash"
            return validate_and_hash_artifact(staged)

        monkeypatch.setattr("containerspec.targets.ARTIFACT_FINALIZATION_TIMEOUT_SECONDS", 0.05)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.targets.validate_and_hash_artifact", side_effect=slow_hash),
        ):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            try:
                assert await asyncio.to_thread(hash_started.wait, 5)
                # Hold hashing longer than ARTIFACT_FINALIZATION_TIMEOUT_SECONDS to prove
                # hashing runs before the finalization timer begins.
                await asyncio.sleep(0.12)
            finally:
                release_hash.set()
            result = await asyncio.wait_for(task, timeout=5)

        assert result == OciArtifact(path=str(oci_path), hash=hash_16)
        assert target.exists(hash=hash_16, client=None) is True
        assert _log_records(caplog, "containerspec.export.finalization_slow") == []
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancellation_during_hashing_aborts_publish_and_defers_export_cleanup(
        self, tmp_path: Path
    ) -> None:
        from containerspec._process import abandoned_tasks

        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        hash_started = threading.Event()
        release_hash = threading.Event()
        hash_finished = threading.Event()
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        def gated_hash(staged: Path) -> tuple[int, str]:
            hash_started.set()
            assert release_hash.wait(timeout=5), "test did not release hashing worker"
            try:
                return validate_and_hash_artifact(staged)
            finally:
                hash_finished.set()

        before_tasks = set(abandoned_tasks)
        tracked: set[asyncio.Task[Any]] = set()
        try:
            with patch("containerspec.targets.validate_and_hash_artifact", side_effect=gated_hash):
                task = asyncio.create_task(
                    target.export(
                        dockerfile="FROM base\n",
                        tag=f"containerspec-oci:sha-{hash_16}",
                        canonical_json='{"base": {}}',
                        client=None,
                        backend=backend,
                        pull=False,
                    )
                )
                assert await asyncio.to_thread(hash_started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=1)

            assert not hash_finished.is_set()
            assert len(list(tmp_path.glob(".containerspec-export-*"))) == 1
            tracked = abandoned_tasks - before_tasks
            assert len(tracked) == 1
            assert oci_path.read_bytes() == PUBLISHED_BYTES
            assert Path(f"{oci_path}.containerspec.json").read_text() == sidecar_before
        finally:
            release_hash.set()
            if hash_started.is_set():
                assert await asyncio.to_thread(hash_finished.wait, 5)
            if tracked:
                await asyncio.gather(*tracked, return_exceptions=True)
                await asyncio.sleep(0)

        assert not (tracked & abandoned_tasks)
        _assert_published_artifact_untouched(oci_path, sidecar_before)


class TestExportStagingCleanup:
    @pytest.mark.asyncio
    async def test_read_only_rootfs_subtree_is_removed_off_the_event_loop(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Read-only subtrees exported by backends are repaired and removed off-thread."""
        from containerspec._staging import remove_tree

        rootfs_path = tmp_path / "rootfs.ext4"
        backend = AsyncMock()
        loop_thread = threading.get_ident()
        cleanup_threads: list[int] = []

        async def export_tree(**kwargs: object) -> None:
            dest = Path(str(kwargs["output_path"]))
            locked = dest / "proc"
            locked.mkdir(parents=True)
            (locked / "credential").write_bytes(b"secret material from the image")
            os.chmod(locked, 0o555)  # noqa: S103  # exported image directory mode

        backend.solve_and_export.side_effect = export_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_threads.append(threading.get_ident())
            remove_tree(path, event_prefix=event_prefix)

        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch("containerspec.targets.check_mke2fs"),
                patch("containerspec.targets.create_ext4", side_effect=_write_ext4_image),
                patch("containerspec._staging.remove_tree", side_effect=tracked_remove),
            ):
                await FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64).export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            leftovers = sorted(tmp_path.glob(".containerspec-export-*"))
            assert leftovers == []
        finally:
            for leftover in tmp_path.glob(".containerspec-export-*"):
                locked = leftover / "rootfs" / "proc"
                if locked.exists():
                    os.chmod(locked, 0o755)  # noqa: S103  # test cleanup
                shutil.rmtree(leftover, ignore_errors=True)

        warnings = [r.message for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings == []
        assert len(cleanup_threads) == 1
        assert cleanup_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_unremovable_export_staging_logs_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                patch(
                    "containerspec._staging.shutil.rmtree",
                    side_effect=PermissionError("denied"),
                ),
            ):
                await OciTarget(path=str(oci_path)).export(
                    dockerfile="FROM base\n",
                    tag="containerspec-oci:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )

            (leftover,) = list(tmp_path.glob(".containerspec-export-*"))
            (failure,) = _log_records(caplog, "containerspec.export.cleanup_failed")
            assert failure.levelno == logging.WARNING
            assert getattr(failure, "path", None) == str(leftover)
            assert "denied" in getattr(failure, "error", "")
            assert not _log_records(caplog, "containerspec.export.cleaned")
        finally:
            for leftover in tmp_path.glob(".containerspec-export-*"):
                shutil.rmtree(leftover, ignore_errors=True)

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_publish_finishes_then_raises_cancelled(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import remove_tree

        oci_path = tmp_path / "image.tar"
        hash_16 = "abc123def4567890"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = _write_oci_archive

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5), "test did not release export cleanup"
            remove_tree(path, event_prefix=event_prefix)

        with patch("containerspec._staging.remove_tree", side_effect=gated_remove):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag=f"containerspec-oci:sha-{hash_16}",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(cleanup_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            try:
                assert not task.done()
            finally:
                release_cleanup.set()

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert target.exists(hash=hash_16, client=None) is True
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_failure_preserves_primary_error(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import remove_tree

        oci_path = tmp_path / "image.tar"
        sidecar_before = _publish_existing_artifact(oci_path)
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()
        backend.solve_and_export.side_effect = RuntimeError("producer boom")

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5), "test did not release export cleanup"
            remove_tree(path, event_prefix=event_prefix)

        with patch("containerspec._staging.remove_tree", side_effect=gated_remove):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag="containerspec-oci:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(cleanup_started.wait, 5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            try:
                assert not task.done()
            finally:
                release_cleanup.set()

            with pytest.raises(RuntimeError, match="producer boom"):
                await asyncio.wait_for(task, timeout=5)

        _assert_published_artifact_untouched(oci_path, sidecar_before)


class TestConcurrentPublication:
    @pytest.mark.asyncio
    async def test_concurrent_exports_never_certify_mismatched_bytes(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"artifact-a-bytes"
        bytes_b = b"artifact-b-bytes"
        rendezvous = threading.Barrier(2, timeout=5)
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            payload = bytes_a if hash_a in tag else bytes_b
            Path(output_path).write_bytes(payload)
            await asyncio.to_thread(rendezvous.wait)

        backend.solve_and_export.side_effect = produce_for_tag

        async def export(hash_16: str) -> None:
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag=f"containerspec-oci:sha-{hash_16}",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        async with asyncio.TaskGroup() as group:
            group.create_task(export(hash_a))
            group.create_task(export(hash_b))

        final_bytes = oci_path.read_bytes()
        assert final_bytes in {bytes_a, bytes_b}
        artifact_gen = hash_a if final_bytes == bytes_a else hash_b
        other_gen = hash_b if artifact_gen == hash_a else hash_a

        sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
        sidecar_gen = sidecar["hash"]
        assert sidecar_gen == artifact_gen

        target = OciTarget(path=str(oci_path))
        assert target.exists(hash=artifact_gen, client=None) is True
        assert target.exists(hash=other_gen, client=None) is False

        assert list(tmp_path.glob(".containerspec-export-*")) == []

    @pytest.mark.asyncio
    async def test_paused_publisher_cannot_overwrite_newer_sidecar(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"artifact-a-bytes"
        bytes_b = b"artifact-b-bytes"
        a_in_sidecar = threading.Event()
        release_a_sidecar = threading.Event()
        b_entered_publish = threading.Event()
        b_entered_sidecar = threading.Event()
        real_publish = targets_mod._publish_staged_artifact
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            Path(output_path).write_bytes(bytes_a if hash_a in tag else bytes_b)

        backend.solve_and_export.side_effect = produce_for_tag

        def gated_publish(
            staged: Path,
            final_path: Path,
            *,
            hash_16: str,
            spec_json: str,
            artifact_size: int,
            artifact_sha256: str,
            target_params: dict[str, Any] | None,
        ) -> None:
            if hash_16 == hash_b:
                b_entered_publish.set()
            real_publish(
                staged,
                final_path,
                hash_16=hash_16,
                spec_json=spec_json,
                artifact_size=artifact_size,
                artifact_sha256=artifact_sha256,
                target_params=target_params,
            )

        def gated_write_sidecar(path: str, **kwargs: Any) -> None:
            if kwargs.get("hash_16") == hash_a:
                a_in_sidecar.set()
                assert release_a_sidecar.wait(timeout=5), "test did not release publisher A"
            elif kwargs.get("hash_16") == hash_b:
                b_entered_sidecar.set()
            write_sidecar(path, **kwargs)

        async def export(hash_16: str) -> None:
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag=f"containerspec-oci:sha-{hash_16}",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec.targets._publish_staged_artifact", side_effect=gated_publish),
            patch("containerspec.targets.write_sidecar", side_effect=gated_write_sidecar),
        ):
            task_a = asyncio.create_task(export(hash_a))
            task_b: asyncio.Task[None] | None = None
            try:
                assert await asyncio.to_thread(a_in_sidecar.wait, 5)
                task_b = asyncio.create_task(export(hash_b))
                assert await asyncio.to_thread(b_entered_publish.wait, 5)
                await asyncio.sleep(0.05)
                assert not b_entered_sidecar.is_set()
                assert oci_path.read_bytes() == bytes_a
            finally:
                release_a_sidecar.set()
            await asyncio.wait_for(task_a, timeout=5)
            assert task_b is not None
            await asyncio.wait_for(task_b, timeout=5)

            target = OciTarget(path=str(oci_path))
            assert oci_path.read_bytes() == bytes_b
            sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
            assert sidecar["hash"] == hash_b
            assert target.exists(hash=hash_b, client=None) is True
            assert target.exists(hash=hash_a, client=None) is False

        assert _integrity_reasons(caplog) == []
        assert list(tmp_path.glob(".containerspec-export-*")) == []

    def test_cross_process_publications_leave_coherent_artifact_and_sidecar(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        bytes_a = b"process-a-artifact-bytes"
        bytes_b = b"process-b-artifact-bytes"
        staged_a = tmp_path / "staged-a.tar"
        staged_b = tmp_path / "staged-b.tar"
        staged_a.write_bytes(bytes_a)
        staged_b.write_bytes(bytes_b)

        a_in_sidecar = tmp_path / "a_in_sidecar"
        b_entered = tmp_path / "b_entered"
        release_a = tmp_path / "release_a"

        worker_script = "\n".join(
            [
                "import sys, time",
                "from pathlib import Path",
                "import containerspec.targets as t",
                "from containerspec._staging import validate_and_hash_artifact",
                "from containerspec.rootfs import write_sidecar as real_write",
                "mode, staged_s, final_s, hash_16, marker_s, release_s = sys.argv[1:7]",
                "staged, final_path = Path(staged_s), Path(final_s)",
                "marker, release = Path(marker_s), Path(release_s)",
                "size, sha = validate_and_hash_artifact(staged)",
                "if mode == 'pause':",
                "    def gated(path, **kw):",
                "        marker.write_text('ready')",
                "        deadline = time.monotonic() + 5.0",
                "        while not release.exists():",
                "            if time.monotonic() > deadline:",
                "                raise TimeoutError('release signal never arrived')",
                "            time.sleep(0.01)",
                "        real_write(path, **kw)",
                "    t.write_sidecar = gated",
                "else:",
                "    marker.write_text('entered')",
                "t._publish_staged_artifact(",
                "    staged, final_path,",
                "    hash_16=hash_16, spec_json='{}',",
                "    artifact_size=size, artifact_sha256=sha, target_params=None,",
                ")",
            ]
        )

        def _wait_for_path(path: Path, *, timeout: float = 5.0) -> None:
            deadline = time.monotonic() + timeout
            while not path.exists():
                assert time.monotonic() < deadline, f"timed out waiting for {path.name}"
                time.sleep(0.01)

        proc_a = subprocess.Popen(  # noqa: S603  # fixed test script with current Python interpreter
            [
                sys.executable,
                "-c",
                worker_script,
                "pause",
                str(staged_a),
                str(oci_path),
                hash_a,
                str(a_in_sidecar),
                str(release_a),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        proc_b: subprocess.Popen[str] | None = None
        try:
            _wait_for_path(a_in_sidecar)
            proc_b = subprocess.Popen(  # noqa: S603  # fixed test script with current Python interpreter
                [
                    sys.executable,
                    "-c",
                    worker_script,
                    "contend",
                    str(staged_b),
                    str(oci_path),
                    hash_b,
                    str(b_entered),
                    str(release_a),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            _wait_for_path(b_entered)
            time.sleep(0.05)
            assert proc_b.poll() is None, "second process bypassed cross-process publication lock"
            assert oci_path.read_bytes() == bytes_a
        finally:
            release_a.write_text("go")
            for proc in (proc_a, proc_b):
                if proc is None:
                    continue
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)

        out_a, err_a = proc_a.communicate(timeout=5)
        assert proc_b is not None
        out_b, err_b = proc_b.communicate(timeout=5)
        assert proc_a.returncode == 0, f"proc_a failed: stdout={out_a!r} stderr={err_a!r}"
        assert proc_b.returncode == 0, f"proc_b failed: stdout={out_b!r} stderr={err_b!r}"

        target = OciTarget(path=str(oci_path))
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert oci_path.read_bytes() == bytes_b
            sidecar = json.loads((tmp_path / "image.tar.containerspec.json").read_text())
            assert sidecar["hash"] == hash_b
            assert target.exists(hash=hash_b, client=None) is True
            assert target.exists(hash=hash_a, client=None) is False
        assert _integrity_reasons(caplog) == []

    @pytest.mark.asyncio
    async def test_mixed_artifact_and_sidecar_generations_fail_closed(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        hash_a = "aaaaaaaaaaaaaaaa"
        hash_b = "bbbbbbbbbbbbbbbb"
        backend = AsyncMock()

        async def produce_for_tag(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            tag = kwargs["tag"]
            assert isinstance(output_path, str)
            assert isinstance(tag, str)
            payload = b"artifact-a-bytes" if hash_a in tag else b"artifact-b-bytes"
            Path(output_path).write_bytes(payload)

        backend.solve_and_export.side_effect = produce_for_tag
        target = OciTarget(path=str(oci_path))

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_a}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        sidecar_a_text = sidecar_path.read_text()

        await target.export(
            dockerfile="FROM base\n",
            tag=f"containerspec-oci:sha-{hash_b}",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )
        sidecar_path.write_text(sidecar_a_text)

        assert oci_path.read_bytes() == b"artifact-b-bytes"
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash=hash_a, client=None) is False
            assert target.exists(hash=hash_b, client=None) is False
        assert "artifact_sha256_mismatch" in _integrity_reasons(caplog)
        assert list(tmp_path.glob(".containerspec-export-*")) == []


class TestResultTypes:
    def test_built_image_fields(self) -> None:
        r = BuiltImage(tag="x:sha-abc")
        assert r.tag == "x:sha-abc"
        assert r.digest is None
        assert r.hf_home is None
        assert r.uid is None

        r2 = BuiltImage(tag="x:sha-abc", digest="sha256:xyz")
        assert r2.digest == "sha256:xyz"

        r3 = BuiltImage(
            tag="x:sha-abc",
            digest="sha256:xyz",
            hf_home="/home/app/.cache/huggingface",
            uid=1000,
        )
        assert r3.hf_home == "/home/app/.cache/huggingface"
        assert r3.uid == 1000

    def test_firecracker_rootfs_fields(self) -> None:
        r = FirecrackerRootfs(path="/tmp/rootfs.ext4", hash="abc", size_mb=2048)
        assert r.path == "/tmp/rootfs.ext4"
        assert r.hash == "abc"
        assert r.size_mb == 2048

    def test_oci_artifact_fields(self) -> None:
        r = OciArtifact(path="/tmp/tar.tar", hash="abc")
        assert r.path == "/tmp/tar.tar"
        assert r.hash == "abc"
