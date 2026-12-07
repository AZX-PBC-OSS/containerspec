from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from containerspec import (
    BuiltImage,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    OciArtifact,
    OciTarget,
)
from containerspec.rootfs import write_sidecar


class TestDockerTarget:
    def test_name(self) -> None:
        assert DockerTarget(name="warden/vllm").name == "warden/vllm"

    def test_needs_client_true(self) -> None:
        assert DockerTarget(name="x").needs_client is True

    def test_exists_true_when_image_in_daemon(self) -> None:
        client = MagicMock()
        client.images.get.return_value = MagicMock()
        target = DockerTarget(name="warden/test")
        assert target.exists(hash="abc123", client=client) is True

    def test_exists_false_when_not_found(self) -> None:
        client = MagicMock()
        client.images.get.side_effect = Exception("not found")
        target = DockerTarget(name="warden/test")
        assert target.exists(hash="abc123", client=client) is False

    def test_result_from_cache(self) -> None:
        target = DockerTarget(name="warden/test")
        result = target.result_from_cache(hash="abc123def4567890", client=None)
        assert isinstance(result, BuiltImage)
        assert result.tag == "warden/test:sha-abc123def4567890"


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
        write_sidecar(
            str(sidecar),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(rootfs_path),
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

        async def fake_create_ext4(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
            Path(dest).write_bytes(b"ext4-image-bytes")

        with (
            patch("containerspec.rootfs.check_mke2fs"),
            patch("containerspec.rootfs.create_ext4", side_effect=fake_create_ext4),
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
        # Sidecar stores the bare 16-char hash, artifact integrity metadata, and target params.
        sidecar = json.loads((tmp_path / "rootfs.ext4.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert "sha-" not in sidecar["hash"]
        assert sidecar["artifact_size"] == len(b"ext4-image-bytes")
        assert isinstance(sidecar["artifact_sha256"], str)
        assert len(sidecar["artifact_sha256"]) == 64
        assert sidecar["target_params"] == {"size_mb": 64, "converter": "mke2fs"}
        assert target.exists(hash="abc123def4567890", client=None) is True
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
            patch("containerspec.rootfs.check_mke2fs"),
            patch("containerspec.rootfs.create_ext4", new_callable=AsyncMock),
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

        async def fake_convert(
            *,
            oci_tar_path: str,
            dest: str,
            size_mb: int,
            converter_image: str,
        ) -> None:
            Path(dest).write_bytes(b"converted-ext4-bytes")

        with patch(
            "containerspec.rootfs.convert_oci_to_rootfs",
            new_callable=AsyncMock,
            side_effect=fake_convert,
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
        assert conv_kwargs["dest"] == str(rootfs_path)
        assert conv_kwargs["size_mb"] == 128
        assert conv_kwargs["converter_image"] == "myreg/oci2rootfs:v2"
        sidecar = json.loads((tmp_path / "rootfs.ext4.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert sidecar["artifact_size"] == len(b"converted-ext4-bytes")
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
        with patch("containerspec.rootfs.convert_oci_to_rootfs", new_callable=AsyncMock):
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
    async def test_export_offloads_write_sidecar_to_thread(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = AsyncMock()

        async def fake_create_ext4(*, rootfs_dir: str, dest: str, size_mb: int) -> None:
            Path(dest).write_bytes(b"ext4-bytes")

        with (
            patch("containerspec.rootfs.check_mke2fs"),
            patch("containerspec.rootfs.create_ext4", side_effect=fake_create_ext4),
            patch(
                "containerspec.targets.asyncio.to_thread", wraps=asyncio.to_thread
            ) as mock_to_thread,
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        mock_to_thread.assert_awaited_once()
        assert mock_to_thread.call_args.args[0] is write_sidecar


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
        write_sidecar(
            str(sidecar),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(oci_path),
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


class TestOciExport:
    @pytest.mark.asyncio
    async def test_export_passes_labels_and_writes_sidecar(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()

        async def fake_solve_and_export(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            assert isinstance(output_path, str)
            Path(output_path).write_bytes(b"oci-tar-bytes")

        backend.solve_and_export.side_effect = fake_solve_and_export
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
        assert kwargs["output_path"] == str(oci_path)
        # OCI target passes labels (not an empty dict).
        assert kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}
        assert kwargs["pull"] is True
        sidecar = json.loads((tmp_path / "tar.tar.containerspec.json").read_text())
        assert sidecar["hash"] == "abc123def4567890"
        assert sidecar["artifact_size"] == len(b"oci-tar-bytes")
        assert isinstance(sidecar["artifact_sha256"], str)
        assert len(sidecar["artifact_sha256"]) == 64
        assert target.exists(hash="abc123def4567890", client=None) is True
        assert isinstance(result, OciArtifact)
        assert result.hash == "abc123def4567890"
        assert result.path == str(oci_path)

    @pytest.mark.asyncio
    async def test_export_offloads_write_sidecar_to_thread(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        backend = AsyncMock()

        async def fake_solve_and_export(**kwargs: object) -> None:
            output_path = kwargs["output_path"]
            assert isinstance(output_path, str)
            Path(output_path).write_bytes(b"oci-tar-bytes")

        backend.solve_and_export.side_effect = fake_solve_and_export
        with patch(
            "containerspec.targets.asyncio.to_thread", wraps=asyncio.to_thread
        ) as mock_to_thread:
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        mock_to_thread.assert_awaited_once()
        assert mock_to_thread.call_args.args[0] is write_sidecar


def _integrity_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        getattr(rec, "reason", "")
        for rec in caplog.records
        if rec.message == "containerspec.cache.integrity_failed"
    ]


class TestSidecarCacheIntegrity:
    def test_cold_miss_does_not_log_integrity_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="containerspec"):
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
        assert _integrity_reasons(caplog) == []

    def test_missing_artifact_with_matching_sidecar_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(str(sidecar_path), hash_16="abc123def4567890", spec_json="{}")
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        with caplog.at_level(logging.WARNING, logger="containerspec"):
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

    def test_zero_byte_artifact_with_matching_sidecar_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(rootfs_path),
        )
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert target.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["artifact_empty"]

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
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(oci_path),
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

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                FirecrackerRootfsTarget(path=str(rootfs_path)).exists(
                    hash="abc123def4567890", client=None
                )
                is False
            )
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["missing_target_params", "missing_artifact_size"]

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
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["missing_artifact_sha256"]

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
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(oci_path),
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
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(oci_path),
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
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(oci_path),
        )
        with (
            patch("containerspec.targets._file_sha256", side_effect=OSError("io error")),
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
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(rootfs_path),
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        same_size = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        assert same_size.exists(hash="abc123def4567890", client=None) is True

        different_size = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=1024)
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert different_size.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["target_params_mismatch"]

    def test_rootfs_changed_converter_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(rootfs_path),
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        mke2fs_target = FirecrackerRootfsTarget(
            path=str(rootfs_path), size_mb=512, converter="mke2fs"
        )
        assert mke2fs_target.exists(hash="abc123def4567890", client=None) is True

        oci2rootfs_target = FirecrackerRootfsTarget(
            path=str(rootfs_path), size_mb=512, converter="oci2rootfs"
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert oci2rootfs_target.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["target_params_mismatch"]

    def test_rootfs_changed_converter_image_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_sidecar(
            str(sidecar_path),
            hash_16="abc123def4567890",
            spec_json="{}",
            artifact_path=str(rootfs_path),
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
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert v2_target.exists(hash="abc123def4567890", client=None) is False
        assert _integrity_reasons(caplog) == ["target_params_mismatch"]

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
        assert _integrity_reasons(caplog) == ["sidecar_missing_or_corrupt"]

    def test_hash_mismatch_logs_reason_and_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_sidecar(
            str(sidecar_path),
            hash_16="differenthash1234",
            spec_json="{}",
            artifact_path=str(oci_path),
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _integrity_reasons(caplog) == ["hash_mismatch"]


class TestResultTypes:
    def test_built_image_fields(self) -> None:
        r = BuiltImage(tag="x:sha-abc")
        assert r.tag == "x:sha-abc"
        assert r.digest is None
        assert r.hf_home == "/root/.cache/huggingface"
        assert r.uid == 0

        r2 = BuiltImage(tag="x:sha-abc", digest="sha256:xyz")
        assert r2.digest == "sha256:xyz"
        assert r2.hf_home == "/root/.cache/huggingface"
        assert r2.uid == 0

        r3 = BuiltImage(
            tag="x:sha-abc",
            digest="sha256:xyz",
            hf_home="/home/app/.cache/huggingface",
            uid=1000,
        )
        assert r3.hf_home == "/home/app/.cache/huggingface"
        assert r3.uid == 1000

        r4 = BuiltImage(tag="x:sha-abc", uid=None)
        assert r4.uid is None

    def test_firecracker_rootfs_fields(self) -> None:
        r = FirecrackerRootfs(path="/tmp/rootfs.ext4", hash="abc", size_mb=2048)
        assert r.path == "/tmp/rootfs.ext4"
        assert r.hash == "abc"
        assert r.size_mb == 2048

    def test_oci_artifact_fields(self) -> None:
        r = OciArtifact(path="/tmp/tar.tar", hash="abc")
        assert r.path == "/tmp/tar.tar"
        assert r.hash == "abc"
