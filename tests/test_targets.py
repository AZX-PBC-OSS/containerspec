from __future__ import annotations

import asyncio
import dataclasses
import errno
import hashlib
import json
import logging
import os
import re
import threading
import traceback
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast, get_args, get_type_hints
from unittest.mock import AsyncMock, PropertyMock, patch

import pytest
from docker.errors import APIError, ImageNotFound

import containerspec.targets as targets_mod
from containerspec import (
    SPEC_LABEL,
    AtomicCacheTarget,
    BuildahBackend,
    BuildBackend,
    BuildError,
    BuildKitBackend,
    BuildTarget,
    BuiltImage,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    MissingToolError,
    OciArtifact,
    OciTarget,
    PushedImage,
    RegistryTarget,
    SpecValidationError,
)
from containerspec._graph import hash_canonical_json
from containerspec._staging import validate_and_hash_artifact
from containerspec.rootfs import write_sidecar
from tests.conftest import (
    EXT4_IMAGE_BYTES,
    OCI_ARCHIVE_BYTES,
    FakeBackend,
    FakeDockerClient,
    FakeDockerImage,
    LegacyShapeBackend,
    PreMultiTagBackend,
    _sha256_digest,
    export_staging_dirs,
    integrity_reasons,
    log_records,
    make_proc,
    rejected_sequence_shapes,
    write_artifact_sidecar,
    write_ext4_image,
    write_fresh_bytes,
    write_oci_archive,
)

OPERATIONAL_OSERROR_CODES = [
    pytest.param(errno.EACCES, id="eacces"),
    pytest.param(errno.EIO, id="eio"),
    pytest.param(errno.ESTALE, id="estale"),
]

ROOTFS_CLEANUP_LABEL = "buildah.rootfs_cleanup"


_DIGEST = _sha256_digest("ab")

_OCI_IMAGE_MANIFEST = "application/vnd.oci.image.manifest.v1+json"
_OCI_IMAGE_INDEX = "application/vnd.oci.image.index.v1+json"
_DOCKER_V2_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"
_DOCKER_MANIFEST_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"

# A canonical spec payload and the content hash a cached image carries for it.
_SPEC_JSON = '{"base": {"ref": "python:3.12"}}'
_SPEC_HASH_16 = hash_canonical_json(_SPEC_JSON)[:16]
_PARENT_SPEC_JSON = '{"base": {"ref": "python:3.11"}}'


def _client_returning(image: FakeDockerImage) -> FakeDockerClient:
    """Return a fake client whose single image is ``image``, whatever its labels look like."""
    client = FakeDockerClient()

    def get(tag: str) -> FakeDockerImage:
        client.images.get_calls.append(tag)
        return image

    client.images.get = get  # type: ignore[method-assign]  # fixed daemon state
    return client


async def _write_metadata(**call: Any) -> None:
    """Write a Buildx metadata record carrying a valid manifest digest."""
    await asyncio.to_thread(
        Path(call["metadata_file"]).write_text,
        json.dumps({"containerimage.digest": _DIGEST}),
        encoding="utf-8",
    )


def _metadata_with_media_type(media_type: object) -> bytes:
    """Build a metadata record whose descriptor reports ``media_type``."""
    return json.dumps(
        {
            "containerimage.digest": _DIGEST,
            "containerimage.descriptor": {"mediaType": media_type},
        }
    ).encode()


def _metadata_with_descriptor(descriptor: object) -> bytes:
    """Build a metadata record whose ``containerimage.descriptor`` is ``descriptor``."""
    return json.dumps(
        {"containerimage.digest": _DIGEST, "containerimage.descriptor": descriptor}
    ).encode()


def _metadata_payload_writer(payload: bytes) -> Any:
    async def write(**call: Any) -> None:
        await asyncio.to_thread(Path(call["metadata_file"]).write_bytes, payload)

    return write


@pytest.fixture
def rootless_buildah_backend() -> Iterator[BuildahBackend]:
    """A real ``BuildahBackend`` forced onto the rootless Linux path."""
    with patch.object(
        BuildahBackend, "requires_unshare", new_callable=PropertyMock, return_value=True
    ):
        yield BuildahBackend()


@pytest.fixture
def rootful_buildah_backend() -> Iterator[BuildahBackend]:
    """A real ``BuildahBackend`` forced onto the rootful / non-Linux path."""
    with patch.object(
        BuildahBackend, "requires_unshare", new_callable=PropertyMock, return_value=False
    ):
        yield BuildahBackend()


def _cleanup_exec(recorded: list[list[str]], *, returncode: int = 0) -> Any:
    """A subprocess double recording the rootfs cleanup command."""

    def fake_exec(*cmd: str, **_kwargs: object) -> Any:
        recorded.append(list(cmd))
        assert Path(cmd[6]).is_dir(), "namespace cleanup must precede host staging teardown"
        stderr = b"cleanup failed" if returncode else b""
        return make_proc(returncode=returncode, stderr=stderr)

    return fake_exec


def _assert_rootfs_cleanup_command(cmd: list[str], *, rootfs_path: Path) -> None:
    assert cmd[:6] == ["buildah", "unshare", "--", "rm", "-rf", "--"]
    rootfs_dir = Path(cmd[6])
    assert rootfs_dir.name == "rootfs"
    assert rootfs_dir.parent.parent == rootfs_path.parent


async def _write_oci2rootfs_image(
    *, oci_tar_path: str, dest: str, size_mb: int, converter_image: str
) -> None:
    write_fresh_bytes(dest, EXT4_IMAGE_BYTES)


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
        patch("containerspec.targets.file_sha256", autospec=True, side_effect=gated_file_sha256),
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
    assert integrity_reasons(caplog) == []
    assert target.lookup_cache(hash=hash_b, client=None) == expected_hit_b
    assert integrity_reasons(caplog) == []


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
        patch(
            "containerspec.targets.write_sidecar", autospec=True, side_effect=gated_write_sidecar
        ),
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
    assert integrity_reasons(caplog) == []
    assert target.lookup_cache(hash=hash_b, client=None) == expected_hit_b
    assert integrity_reasons(caplog) == []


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

    assert integrity_reasons(caplog) == ["artifact_sha256_mismatch", "artifact_size_mismatch"]
    assert _miss_reasons(caplog) == []


class TestBuildTargetAnnotations:
    @pytest.mark.parametrize(
        "target_type",
        [BuildTarget, DockerTarget, FirecrackerRootfsTarget, OciTarget],
        ids=["protocol", "docker", "rootfs", "oci"],
    )
    def test_export_backend_annotation_resolves_at_runtime(
        self, target_type: type[BuildTarget]
    ) -> None:
        hints = get_type_hints(target_type.export)
        assert hints["backend"] is BuildBackend
        # ``Sequence`` must be imported at runtime, not only for type checking.
        assert hints["no_cache_filter"] == Sequence[str]


class TestDockerTarget:
    def test_name(self) -> None:
        target = DockerTarget(name="warden/vllm")
        assert target.name == "warden/vllm"
        assert isinstance(target, AtomicCacheTarget)

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("", id="empty"),
            pytest.param("--file", id="flag-like"),
            pytest.param("warden/app:latest", id="tag"),
            pytest.param("warden/App", id="uppercase-path"),
            pytest.param("warden app", id="space"),
            pytest.param("a" * 256, id="over-max-length"),
        ],
    )
    def test_rejects_invalid_repository_names(self, name: str) -> None:
        with pytest.raises(ValueError, match="DockerTarget name"):
            DockerTarget(name=name)

    def test_needs_client_true(self) -> None:
        assert DockerTarget(name="x").needs_client is True

    def test_positional_labels_stay_compatible_and_new_options_are_keyword_only(self) -> None:
        target = DockerTarget("warden/test", {"com.example.ci": "123"})

        assert dict(target.labels or {}) == {"com.example.ci": "123"}
        assert target.tag is None
        assert target.attach_spec_label is True

        with pytest.raises(TypeError):
            DockerTarget("warden/test", None, "dev")  # pyright: ignore[reportCallIssue]
        with pytest.raises(TypeError):
            DockerTarget("warden/test", None, ("latest",))  # pyright: ignore[reportCallIssue]
        with pytest.raises(TypeError):
            DockerTarget("warden/test", None, None, False)  # pyright: ignore[reportCallIssue]

    @pytest.mark.parametrize(
        "tag",
        [
            pytest.param("", id="empty"),
            pytest.param("has space", id="space"),
            pytest.param("a/b", id="slash"),
            pytest.param("-leading", id="leading-dash"),
            pytest.param("a" * 129, id="too-long"),
        ],
    )
    def test_rejects_invalid_tags(self, tag: str) -> None:
        with pytest.raises(SpecValidationError, match="DockerTarget tag"):
            DockerTarget(name="warden/test", tag=tag)

    @pytest.mark.parametrize(
        "attach_spec_label",
        [
            pytest.param(1, id="int-one"),
            pytest.param(0, id="int-zero"),
            pytest.param("true", id="string"),
        ],
    )
    def test_rejects_non_bool_attach_spec_label(self, attach_spec_label: object) -> None:
        with pytest.raises(SpecValidationError, match="DockerTarget attach_spec_label"):
            DockerTarget(
                name="warden/test",
                attach_spec_label=attach_spec_label,  # type: ignore[arg-type]  # runtime boundary
            )

    def test_legacy_hash_shapes_survive_the_default_options(self) -> None:
        assert hash(DockerTarget("app")) == hash(("app",))
        assert hash(DockerTarget("app", {"a": "1"})) == hash(("app", (("a", "1"),)))
        assert hash(DockerTarget("app", extra_tags=())) == hash(("app",))
        assert DockerTarget("app", extra_tags=()) == DockerTarget("app")

    def test_non_default_options_compare_and_hash_by_value(self) -> None:
        base = DockerTarget("app")
        explicit = DockerTarget("app", tag="dev")
        detached = DockerTarget("app", attach_spec_label=False)
        aliased = DockerTarget("app", extra_tags=("latest",))

        assert len({base, explicit, detached, aliased}) == 4
        assert explicit == DockerTarget("app", tag="dev")
        assert hash(explicit) == hash(DockerTarget("app", tag="dev"))
        assert detached == DockerTarget("app", attach_spec_label=False)
        assert aliased == DockerTarget("app", extra_tags=("latest",))
        assert hash(aliased) == hash(DockerTarget("app", extra_tags=("latest",)))

    @pytest.mark.parametrize(
        "extra_tags",
        [
            pytest.param(None, id="none"),
            pytest.param("latest", id="bare-string"),
            *rejected_sequence_shapes(),
        ],
    )
    def test_extra_tags_reject_non_sequence_containers(self, extra_tags: object) -> None:
        with pytest.raises(TypeError, match="DockerTarget extra_tags"):
            DockerTarget(
                name="warden/test",
                extra_tags=extra_tags,  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("", id="empty"),
            pytest.param("has space", id="space"),
            pytest.param("a/b", id="slash"),
            pytest.param("-leading", id="leading-dash"),
            pytest.param("a" * 129, id="too-long"),
            pytest.param(123, id="non-string"),
        ],
    )
    def test_extra_tags_reject_invalid_entries(self, entry: object) -> None:
        with pytest.raises(SpecValidationError, match=r"DockerTarget extra_tags entry"):
            DockerTarget(
                name="warden/test",
                extra_tags=[entry],  # type: ignore[list-item]  # runtime type boundary
            )

    def test_extra_tags_deduplicate_case_sensitively_in_caller_order(self) -> None:
        target = DockerTarget(
            name="warden/test", extra_tags=["latest", "Latest", "latest", "ci-scan"]
        )

        assert target.extra_tags == ("latest", "Latest", "ci-scan")
        assert isinstance(target.extra_tags, tuple)

    def test_extra_tags_isolate_the_caller_sequence(self) -> None:
        caller_tags = ["latest"]
        target = DockerTarget(name="warden/test", extra_tags=caller_tags)

        caller_tags.append("ci-scan")

        assert target.extra_tags == ("latest",)

    def test_extra_tags_preserve_primary_overlap_until_tag_resolution(self) -> None:
        target = DockerTarget("warden/test", tag="dev", extra_tags=("dev", "latest"))

        assert target.extra_tags == ("dev", "latest")

    def test_resolve_tag_uses_the_explicit_tag_or_the_content_hash(self) -> None:
        assert DockerTarget("warden/test").resolve_tag("abc123def4567890") == (
            "warden/test:sha-abc123def4567890"
        )
        assert DockerTarget("warden/test", tag="dev").resolve_tag("abc123def4567890") == (
            "warden/test:dev"
        )

    @pytest.mark.parametrize("attach_spec_label", [True, False])
    def test_explicit_tag_never_reads_or_writes_the_local_cache(
        self, attach_spec_label: bool
    ) -> None:
        tag = "warden/test:dev"
        client = FakeDockerClient(
            local_images={tag: "sha256:stale"},
            local_image_labels={tag: {SPEC_LABEL: _SPEC_JSON}},
        )
        target = DockerTarget(name="warden/test", tag="dev", attach_spec_label=attach_spec_label)

        assert target.lookup_cache(hash=_SPEC_HASH_16, client=client) is None
        assert target.exists(hash=_SPEC_HASH_16, client=client) is False
        with pytest.raises(RuntimeError, match="explicit tag"):
            target.result_from_cache(hash=_SPEC_HASH_16, client=None)

        assert client.images.get_calls == []
        assert client.images.build_calls == []

    @pytest.mark.parametrize(
        ("spec_label", "expected_hit"),
        [
            pytest.param(_SPEC_JSON, True, id="own-label"),
            pytest.param(None, False, id="unlabeled"),
            pytest.param(123, False, id="non-string"),
            pytest.param(_PARENT_SPEC_JSON, False, id="inherited-parent-label"),
            pytest.param("not-canonical-json", False, id="malformed-label"),
        ],
    )
    def test_attaching_target_hits_only_on_an_image_carrying_its_own_label(
        self, spec_label: object, expected_hit: bool
    ) -> None:
        labels = {} if spec_label is None else {SPEC_LABEL: spec_label}
        client = _client_returning(
            FakeDockerImage(
                id="sha256:img",
                labels=cast(dict[str, str], labels),  # runtime boundary for the fake daemon
            )
        )
        target = DockerTarget(name="warden/test")

        result = target.lookup_cache(hash=_SPEC_HASH_16, client=client)

        assert (result is not None) is expected_hit
        assert target.exists(hash=_SPEC_HASH_16, client=client) is expected_hit
        assert client.images.get_calls == [
            f"warden/test:sha-{_SPEC_HASH_16}",
            f"warden/test:sha-{_SPEC_HASH_16}",
        ]

    def test_attaching_target_misses_when_image_labels_are_not_a_mapping(self) -> None:
        client = _client_returning(
            FakeDockerImage(id="sha256:img", labels=cast(dict[str, str], "not-a-mapping"))
        )

        assert DockerTarget("warden/test").lookup_cache(hash=_SPEC_HASH_16, client=client) is None

    @pytest.mark.parametrize(
        ("labels", "expected_hit"),
        [
            pytest.param({SPEC_LABEL: _SPEC_JSON}, False, id="own-label-from-attaching-build"),
            pytest.param({}, True, id="unlabeled"),
            pytest.param({SPEC_LABEL: _PARENT_SPEC_JSON}, True, id="inherited-parent-label"),
            pytest.param({SPEC_LABEL: 123}, True, id="non-string"),
        ],
    )
    def test_detached_target_blocks_an_image_carrying_its_own_label(
        self, labels: dict[str, object], expected_hit: bool
    ) -> None:
        client = _client_returning(
            FakeDockerImage(
                id="sha256:img",
                labels=cast(dict[str, str], labels),
            )
        )
        target = DockerTarget(name="warden/test", attach_spec_label=False)

        result = target.lookup_cache(hash=_SPEC_HASH_16, client=client)

        assert (result is not None) is expected_hit
        assert target.exists(hash=_SPEC_HASH_16, client=client) is expected_hit

    def test_detached_target_treats_non_mapping_labels_as_no_self_label(self) -> None:
        client = _client_returning(
            FakeDockerImage(id="sha256:img", labels=cast(dict[str, str], "not-a-mapping"))
        )
        target = DockerTarget(name="warden/test", attach_spec_label=False)

        result = target.lookup_cache(hash=_SPEC_HASH_16, client=client)

        assert result == BuiltImage(
            tag=f"warden/test:sha-{_SPEC_HASH_16}",
            digest="sha256:img",
            cached=True,
        )
        assert target.exists(hash=_SPEC_HASH_16, client=client) is True

    def test_cache_reads_never_apply_extra_tags(self) -> None:
        tag = f"warden/test:sha-{_SPEC_HASH_16}"
        client = FakeDockerClient(
            local_images={tag: "sha256:img"},
            local_image_labels={tag: {SPEC_LABEL: _SPEC_JSON}},
        )
        target = DockerTarget(name="warden/test", extra_tags=("latest",))

        assert target.lookup_cache(hash=_SPEC_HASH_16, client=client) is not None
        assert target.exists(hash=_SPEC_HASH_16, client=client) is True
        assert target.result_from_cache(hash=_SPEC_HASH_16, client=client) == BuiltImage(
            tag=tag,
            digest="sha256:img",
            cached=True,
        )

        assert client.images.tag_calls == []
        assert "warden/test:latest" not in client.images.local_images

    def test_exists_true_when_image_in_daemon(self) -> None:
        tag = f"warden/test:sha-{_SPEC_HASH_16}"
        client = FakeDockerClient(
            local_images={tag: "sha256:img"},
            local_image_labels={tag: {SPEC_LABEL: _SPEC_JSON}},
        )
        target = DockerTarget(name="warden/test")
        assert target.exists(hash=_SPEC_HASH_16, client=client) is True

    def test_exists_false_when_not_found(self) -> None:
        client = FakeDockerClient()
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
        client = FakeDockerClient(get_error=exc)
        target = DockerTarget(name="warden/test")
        with pytest.raises(type(exc)):
            target.exists(hash="abc123", client=client)

    def test_lookup_cache_returns_built_image_in_one_lookup(self) -> None:
        tag = f"warden/test:sha-{_SPEC_HASH_16}"
        client = FakeDockerClient(
            local_images={tag: "sha256:local-image-id"},
            local_image_labels={tag: {SPEC_LABEL: _SPEC_JSON}},
        )
        target = DockerTarget(name="warden/test")

        result = target.lookup_cache(hash=_SPEC_HASH_16, client=client)

        assert result == BuiltImage(
            tag=tag,
            digest="sha256:local-image-id",
            cached=True,
        )
        assert client.images.get_calls == [tag]

    def test_lookup_cache_returns_none_on_miss_or_no_client(self) -> None:
        client = FakeDockerClient()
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
        client = FakeDockerClient(get_error=exc)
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
        client = FakeDockerClient()
        target = DockerTarget(name="warden/test")
        with pytest.raises(ImageNotFound):
            target.result_from_cache(hash="abc123def4567890", client=client)

    @pytest.mark.asyncio
    async def test_export_reports_local_daemon_digest_off_the_event_loop_thread(self) -> None:
        loop_thread = threading.get_ident()
        lookup_threads: list[int] = []
        client = FakeDockerClient(
            local_images={"warden/test:sha-abc123def4567890": "sha256:local-image-id"}
        )
        real_get = client.images.get

        def tracked_get(tag: str) -> Any:
            lookup_threads.append(threading.get_ident())
            return real_get(tag)

        client.images.get = tracked_get  # type: ignore[method-assign]
        target = DockerTarget(name="warden/test")

        result = await target.export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=client,
            backend=FakeBackend(),
            pull=False,
        )

        assert result.digest == "sha256:local-image-id"
        assert len(lookup_threads) == 1
        assert lookup_threads[0] != loop_thread
        assert client.images.get_calls == ["warden/test:sha-abc123def4567890"]

    def test_result_from_cache_reports_local_daemon_digest(self) -> None:
        client = FakeDockerClient(
            local_images={"warden/test:sha-abc123def4567890": "sha256:local-image-id"}
        )

        result = DockerTarget(name="warden/test").result_from_cache(
            hash="abc123def4567890", client=client
        )

        assert result.tag == "warden/test:sha-abc123def4567890"
        assert result.digest == "sha256:local-image-id"
        assert client.images.get_calls == ["warden/test:sha-abc123def4567890"]

    @pytest.mark.asyncio
    async def test_export_digest_lookup_failure_warns_and_omits_digest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = FakeDockerClient(get_error=RuntimeError("image vanished"))

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            result = await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=client,
                backend=FakeBackend(),
                pull=False,
            )

        assert result.digest is None
        records = log_records(caplog, "containerspec.docker.digest_unavailable")
        assert len(records) == 1
        assert getattr(records[0], "tag", None) == "warden/test:sha-abc123def4567890"
        assert "image vanished" in getattr(records[0], "error", "")

    def test_result_from_cache_reports_cached(self) -> None:
        result = DockerTarget(name="warden/test").result_from_cache(hash="abc123", client=None)

        assert result.cached is True

    @pytest.mark.parametrize("labels", [None, {}])
    def test_absent_runtime_labels_normalize_to_none_and_keep_hashing_stable(
        self, labels: dict[str, str] | None
    ) -> None:
        target = DockerTarget(name="warden/test", labels=labels)

        assert target.labels is None
        assert target == DockerTarget(name="warden/test")
        assert hash(target) == hash(DockerTarget(name="warden/test"))
        # The original one-field frozen dataclass hashed as ``hash((name,))``.
        assert hash(target) == hash((target.name,))

    def test_runtime_labels_are_validated_frozen_and_sorted(self) -> None:
        target = DockerTarget(
            name="warden/test", labels={"z.example": "last", "a.example": "first"}
        )

        assert isinstance(target.labels, MappingProxyType)
        assert list(target.labels or {}) == ["a.example", "z.example"]
        with pytest.raises(TypeError):
            cast(dict[str, str], target.labels)["new.example"] = "x"

    def test_runtime_labels_freeze_a_copy_of_the_caller_mapping(self) -> None:
        source = {"com.example.ci": "123"}

        target = DockerTarget(name="warden/test", labels=source)
        source["com.example.ci"] = "456"

        assert dict(target.labels or {}) == {"com.example.ci": "123"}

    def test_runtime_labels_are_hashable_by_value(self) -> None:
        first = DockerTarget(name="warden/test", labels={"com.example.ci": "123"})
        same = DockerTarget(name="warden/test", labels={"com.example.ci": "123"})
        other = DockerTarget(name="warden/test", labels={"com.example.ci": "456"})

        assert first == same
        assert hash(first) == hash(same)
        assert first != other
        assert len({first, same, other}) == 2

    def test_runtime_labels_reject_the_reserved_containerspec_namespace(self) -> None:
        with pytest.raises(SpecValidationError, match="reserved"):
            DockerTarget(name="warden/test", labels={"containerspec.runtime": "x"})

    def test_runtime_labels_reject_a_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="mapping"):
            DockerTarget(
                name="warden/test",
                labels=["com.example.ci"],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_runtime_labels_reject_non_str_values(self) -> None:
        with pytest.raises(ValueError, match=r"label value for 'com\.example\.ci'"):
            DockerTarget(
                name="warden/test",
                labels={"com.example.ci": 123},  # type: ignore[dict-item]  # runtime type boundary
            )

    @pytest.mark.asyncio
    async def test_export_merges_runtime_labels_before_the_spec_label(self) -> None:
        backend = LegacyShapeBackend()
        target = DockerTarget(
            name="warden/test", labels={"z.example": "last", "a.example": "first"}
        )

        result = await target.export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=cast(BuildBackend, backend),
            pull=False,
        )

        # Fixed order: sorted runtime labels first, the canonical spec label last and
        # therefore unoverridable. ``LegacyShapeBackend`` accepts none of the optional
        # invocation inputs, so a default export must not forward them.
        assert list(backend.calls[0]["labels"].items()) == [
            ("a.example", "first"),
            ("z.example", "last"),
            ("containerspec.image_spec", '{"base": {}}'),
        ]
        assert result.cached is False

    @pytest.mark.asyncio
    async def test_export_omits_the_spec_label_when_detached(self) -> None:
        backend = LegacyShapeBackend()
        target = DockerTarget(
            name="warden/test",
            labels={"z.example": "last", "a.example": "first"},
            attach_spec_label=False,
        )

        await target.export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=cast(BuildBackend, backend),
            pull=False,
        )

        assert list(backend.calls[0]["labels"].items()) == [
            ("a.example", "first"),
            ("z.example", "last"),
        ]

    @pytest.mark.asyncio
    async def test_export_without_runtime_labels_or_the_spec_label_sends_no_labels(
        self,
    ) -> None:
        backend = FakeBackend()

        await DockerTarget(name="warden/test", attach_spec_label=False).export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert backend.calls[0]["labels"] == {}

    @pytest.mark.asyncio
    async def test_export_redacts_sensitive_runtime_labels_from_command_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "runtime-label-secret"
        target = DockerTarget(
            name="warden/test",
            labels={"com.example.api_token": secret, "com.example.ci": "123"},
        )

        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=lambda *_args, **_kwargs: make_proc(),
            ) as execute,
            caplog.at_level(logging.INFO, logger="containerspec"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=BuildKitBackend(),
                pull=False,
            )

        assert f"com.example.api_token={secret}" in execute.call_args.args
        (record,) = log_records(caplog, "containerspec.buildx.run")
        logged_cmd = getattr(record, "cmd", None)
        assert isinstance(logged_cmd, list)
        assert "com.example.api_token=<redacted>" in logged_cmd
        assert secret not in " ".join(logged_cmd)
        assert "com.example.ci=123" in logged_cmd

    @pytest.mark.asyncio
    async def test_export_rejects_an_empty_non_mapping_build_args_value(self) -> None:
        # Falsey invalid containers are not the same as an empty mapping: they
        # must still reach validation instead of disappearing from the call.
        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=lambda *_args, **_kwargs: make_proc(),
            ) as execute,
            pytest.raises(TypeError, match="build_args"),
        ):
            await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=BuildKitBackend(),
                pull=False,
                build_args=[],  # type: ignore[arg-type]  # runtime type boundary
            )

        execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_export_forwards_invocation_options_when_present(self) -> None:
        backend = FakeBackend()

        await DockerTarget(name="warden/test").export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
            build_args={"APP_VERSION": "1.2.3"},
            platform="linux/arm64",
            no_cache_filter=("builder", "runtime"),
        )

        call = backend.calls[0]
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["no_cache_filter"] == ("builder", "runtime")

    @pytest.mark.asyncio
    async def test_export_forwards_target_stage_and_whole_build_cache_bypass(self) -> None:
        backend = FakeBackend()

        await DockerTarget(name="warden/test").export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
            target_stage="builder",
            no_cache=True,
        )

        call = backend.calls[0]
        assert call["target_stage"] == "builder"
        assert call["no_cache"] is True

    @pytest.mark.asyncio
    async def test_export_omits_default_cache_controls_for_a_backend_that_predates_them(
        self,
    ) -> None:
        backend = LegacyShapeBackend()

        result = await DockerTarget(name="warden/test").export(
            dockerfile="FROM base\n",
            tag="warden/test:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=cast(BuildBackend, backend),
            pull=False,
        )

        assert backend.calls[0]["tag"] == "warden/test:sha-abc123def4567890"
        assert result == BuiltImage(tag="warden/test:sha-abc123def4567890", digest=None)

    @pytest.mark.asyncio
    async def test_export_with_extra_tags_fails_before_the_backend_without_a_client(
        self,
    ) -> None:
        backend = FakeBackend()
        target = DockerTarget(name="warden/test", extra_tags=("latest",))

        with pytest.raises(BuildError, match="requires a Docker client"):
            await target.export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json=_SPEC_JSON,
                client=None,
                backend=backend,
                pull=False,
            )

        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_export_applies_missing_aliases_and_skips_ones_already_present(
        self,
    ) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient(
            local_images={tag: "sha256:img", "warden/test:nightly": "sha256:img"},
            local_image_labels={tag: {SPEC_LABEL: _SPEC_JSON}},
        )
        target = DockerTarget(name="warden/test", extra_tags=("nightly", "latest"))

        result = await target.export(
            dockerfile="FROM base\n",
            tag=tag,
            canonical_json=_SPEC_JSON,
            client=client,
            backend=FakeBackend(),
            pull=False,
        )

        assert result == BuiltImage(tag=tag, digest="sha256:img")
        # One daemon read serves both the alias check and the digest.
        assert client.images.get_calls == [tag]
        assert client.images.tag_calls == [("warden/test", "latest")]
        assert client.images.local_images["warden/test:latest"] == "sha256:img"

    @pytest.mark.asyncio
    async def test_export_applies_extra_tags_with_a_legacy_shape_backend(self) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient(local_images={tag: "sha256:img"})
        backend = LegacyShapeBackend()

        await DockerTarget(name="warden/test", extra_tags=("latest",)).export(
            dockerfile="FROM base\n",
            tag=tag,
            canonical_json=_SPEC_JSON,
            client=client,
            backend=cast(BuildBackend, backend),
            pull=False,
        )

        assert backend.calls[0]["tag"] == tag
        assert client.images.tag_calls == [("warden/test", "latest")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("tag", "extra_tags"),
        [
            pytest.param("warden/test:dev", ("dev", "latest"), id="explicit-tag"),
            pytest.param(
                f"warden/test:sha-{_SPEC_HASH_16}",
                (f"sha-{_SPEC_HASH_16}", "latest"),
                id="content-hashed-tag",
            ),
        ],
    )
    async def test_export_drops_an_alias_that_spells_the_primary_tag(
        self, tag: str, extra_tags: tuple[str, ...]
    ) -> None:
        client = FakeDockerClient(local_images={tag: "sha256:img"})

        await DockerTarget(name="warden/test", extra_tags=extra_tags).export(
            dockerfile="FROM base\n",
            tag=tag,
            canonical_json=_SPEC_JSON,
            client=client,
            backend=FakeBackend(),
            pull=False,
        )

        assert client.images.tag_calls == [("warden/test", "latest")]

    @pytest.mark.asyncio
    async def test_export_with_only_an_overlapping_alias_keeps_the_advisory_digest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tag = f"warden/test:sha-{_SPEC_HASH_16}"
        client = FakeDockerClient(get_error=RuntimeError("image vanished"))

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            result = await DockerTarget(
                name="warden/test", extra_tags=(f"sha-{_SPEC_HASH_16}",)
            ).export(
                dockerfile="FROM base\n",
                tag=tag,
                canonical_json=_SPEC_JSON,
                client=client,
                backend=FakeBackend(),
                pull=False,
            )

        assert result.digest is None
        assert client.images.tag_calls == []
        assert len(log_records(caplog, "containerspec.docker.digest_unavailable")) == 1

    @pytest.mark.asyncio
    async def test_export_fails_closed_when_the_built_image_cannot_be_read(self) -> None:
        cause = RuntimeError("daemon unavailable")
        client = FakeDockerClient(get_error=cause)

        with pytest.raises(BuildError, match="Could not read") as exc_info:
            await DockerTarget(name="warden/test", extra_tags=("latest",)).export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json=_SPEC_JSON,
                client=client,
                backend=FakeBackend(),
                pull=False,
            )

        assert exc_info.value.__cause__ is cause

    @pytest.mark.asyncio
    async def test_export_fails_closed_when_an_alias_cannot_be_tagged(self) -> None:
        tag = "warden/test:sha-abc123def4567890"
        cause = RuntimeError("daemon refused")
        client = FakeDockerClient(local_images={tag: "sha256:img"}, tag_error=cause)

        with pytest.raises(BuildError, match=f"{tag} as warden/test:latest") as exc_info:
            await DockerTarget(name="warden/test", extra_tags=("latest",)).export(
                dockerfile="FROM base\n",
                tag=tag,
                canonical_json=_SPEC_JSON,
                client=client,
                backend=FakeBackend(),
                pull=False,
            )

        assert exc_info.value.__cause__ is cause
        assert "earlier extra_tags aliases may already have been applied" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_export_fails_closed_when_docker_does_not_confirm_an_alias(self) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient(local_images={tag: "sha256:img"}, tag_return=False)

        with pytest.raises(BuildError, match="did not confirm tagging") as exc_info:
            await DockerTarget(name="warden/test", extra_tags=("latest",)).export(
                dockerfile="FROM base\n",
                tag=tag,
                canonical_json=_SPEC_JSON,
                client=client,
                backend=FakeBackend(),
                pull=False,
            )

        assert exc_info.value.__cause__ is None

    @pytest.mark.asyncio
    async def test_export_uses_the_docker_backend_client_for_extra_tags(self) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient()

        result = await DockerTarget(name="warden/test", extra_tags=("latest",)).export(
            dockerfile="FROM base\n",
            tag=tag,
            canonical_json=_SPEC_JSON,
            client=None,
            backend=DockerBackend(client=client),
            pull=False,
        )

        assert result.tag == tag
        assert client.images.get_calls == [tag]
        assert client.images.tag_calls == [("warden/test", "latest")]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "extra_tags",
        [
            pytest.param((), id="no-aliases"),
            pytest.param(("sha-abc123def4567890",), id="duplicate-primary-tag"),
        ],
    )
    async def test_export_resolves_the_advisory_digest_from_the_docker_backend_client(
        self, extra_tags: tuple[str, ...]
    ) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient(local_images={tag: "sha256:img"})

        result = await DockerTarget(name="warden/test", extra_tags=extra_tags).export(
            dockerfile="FROM base\n",
            tag=tag,
            canonical_json=_SPEC_JSON,
            client=None,
            backend=DockerBackend(client=client),
            pull=False,
        )

        assert result == BuiltImage(tag=tag, digest="sha256:img")
        assert client.images.get_calls == [tag]

    @pytest.mark.asyncio
    async def test_export_keeps_the_build_when_the_backend_client_cannot_report_the_digest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tag = "warden/test:sha-abc123def4567890"
        client = FakeDockerClient(get_error=RuntimeError("daemon unavailable"))

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            result = await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag=tag,
                canonical_json=_SPEC_JSON,
                client=None,
                backend=DockerBackend(client=client),
                pull=False,
            )

        assert result == BuiltImage(tag=tag, digest=None)
        assert len(log_records(caplog, "containerspec.docker.digest_unavailable")) == 1

    @pytest.mark.asyncio
    async def test_export_without_a_docker_client_reports_no_digest(self) -> None:
        with (
            patch(
                # No client and no aliases: the export must not schedule a lookup
                # that could only return ``None``.
                "containerspec.targets._resolve_local_image_digest",
                side_effect=AssertionError("a local digest lookup needs a client"),
            ),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=lambda *_args, **_kwargs: make_proc(),
            ),
        ):
            result = await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json=_SPEC_JSON,
                client=None,
                backend=BuildKitBackend(),
                pull=False,
            )

        assert result == BuiltImage(tag="warden/test:sha-abc123def4567890", digest=None)

    @pytest.mark.asyncio
    async def test_export_rejects_conflicting_explicit_and_docker_backend_clients(self) -> None:
        explicit_client = FakeDockerClient()
        backend_client = FakeDockerClient()

        with pytest.raises(SpecValidationError, match="Conflicting Docker clients"):
            await DockerTarget(name="warden/test").export(
                dockerfile="FROM base\n",
                tag="warden/test:sha-abc123def4567890",
                canonical_json=_SPEC_JSON,
                client=explicit_client,
                backend=DockerBackend(client=backend_client),
                pull=False,
            )

        assert explicit_client.images.build_calls == []
        assert backend_client.images.build_calls == []


class TestPushedImage:
    def test_validates_and_preserves_the_manifest_digest(self) -> None:
        pushed = PushedImage(
            tag="registry.example.com/app:v1",
            digest=_DIGEST,
            digest_ref=f"registry.example.com/app@{_DIGEST}",
            spec_hash="abc123def4567890",
        )

        assert pushed.digest == _DIGEST
        assert pushed.cached is False
        assert pushed.hf_home is None
        assert pushed.uid is None

    def test_rejects_a_malformed_digest(self) -> None:
        with pytest.raises(SpecValidationError, match="PushedImage digest"):
            PushedImage(
                tag="registry.example.com/app:v1",
                digest="not-a-digest",
                digest_ref="registry.example.com/app@not-a-digest",
                spec_hash="abc123def4567890",
            )

    def test_keeps_positional_construction_and_existing_field_order(self) -> None:
        pushed = PushedImage(
            "registry.example.com/app:v1",
            _DIGEST,
            f"registry.example.com/app@{_DIGEST}",
            "abc123def4567890",
            "/home/app/.cache/huggingface",
            1000,
            True,
        )

        assert pushed.media_type is None
        assert pushed.uid == 1000
        assert pushed.cached is True
        assert dataclasses.replace(pushed, cached=False).media_type is None

    def test_preserves_a_media_type_through_construction_and_replacement(self) -> None:
        pushed = PushedImage(
            tag="registry.example.com/app:v1",
            digest=_DIGEST,
            digest_ref=f"registry.example.com/app@{_DIGEST}",
            spec_hash="abc123def4567890",
            media_type=_OCI_IMAGE_INDEX,
        )

        assert pushed.media_type == _OCI_IMAGE_INDEX
        assert dataclasses.replace(pushed, uid=1000).media_type == _OCI_IMAGE_INDEX

    @pytest.mark.parametrize(
        "media_type",
        [
            pytest.param(_OCI_IMAGE_MANIFEST, id="oci-image-manifest"),
            pytest.param(_DOCKER_V2_MANIFEST, id="docker-v2-manifest"),
            pytest.param(_OCI_IMAGE_INDEX, id="oci-image-index"),
            pytest.param(_DOCKER_MANIFEST_LIST, id="docker-manifest-list"),
            pytest.param("Application/VND.OCI.Image.Index.V1+JSON", id="preserved-casing"),
        ],
    )
    def test_accepts_any_valid_media_type(self, media_type: str) -> None:
        pushed = PushedImage(
            tag="registry.example.com/app:v1",
            digest=_DIGEST,
            digest_ref=f"registry.example.com/app@{_DIGEST}",
            spec_hash="abc123def4567890",
            media_type=media_type,
        )

        assert pushed.media_type == media_type

    @pytest.mark.parametrize(
        "media_type",
        [
            pytest.param("", id="empty"),
            pytest.param("text/plain; charset=utf-8", id="mime-parameters"),
            pytest.param("not-a-media-type", id="missing-separator"),
            pytest.param("text/plain/extra", id="extra-separator"),
            pytest.param("t\nxt/plain", id="control-character"),
            pytest.param(7, id="not-a-string"),
        ],
    )
    def test_rejects_a_malformed_media_type(self, media_type: Any) -> None:
        with pytest.raises(SpecValidationError, match="PushedImage media_type"):
            PushedImage(
                tag="registry.example.com/app:v1",
                digest=_DIGEST,
                digest_ref=f"registry.example.com/app@{_DIGEST}",
                spec_hash="abc123def4567890",
                media_type=media_type,
            )


class TestRegistryTarget:
    def test_zero_config_push_target_resolves_the_content_hashed_tag(self) -> None:
        target = RegistryTarget(name="registry.example.com/team/app")

        assert target.tag is None
        assert target.oci_mediatypes is None
        assert target.labels is None
        assert target.attach_spec_label is True
        assert target.needs_client is False
        assert target.resolve_tag("abc123def4567890") == (
            "registry.example.com/team/app:sha-abc123def4567890"
        )

    def test_explicit_tag_wins_over_the_content_hashed_tag(self) -> None:
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1.2.3")

        assert target.resolve_tag("abc123def4567890") == "registry.example.com/team/app:v1.2.3"

    def test_keeps_five_positional_arguments_and_rejects_a_sixth(self) -> None:
        target = RegistryTarget(
            "registry.example.com/team/app", "v1", False, {"com.example.ci": "42"}, False
        )

        assert (target.name, target.tag, target.oci_mediatypes) == (
            "registry.example.com/team/app",
            "v1",
            False,
        )
        assert dict(target.labels or {}) == {"com.example.ci": "42"}
        assert target.attach_spec_label is False
        assert target.extra_tags == ()

        with pytest.raises(TypeError):
            # A sixth positional argument is rejected now that the options after
            # ``attach_spec_label`` are keyword-only.
            RegistryTarget("registry.example.com/team/app", "v1", False, None, False, ())  # pyright: ignore[reportCallIssue]

    @pytest.mark.parametrize(
        "extra_tags",
        [
            pytest.param(None, id="none"),
            pytest.param("latest", id="bare-string"),
            *rejected_sequence_shapes(),
        ],
    )
    def test_extra_tags_reject_non_sequence_containers(self, extra_tags: object) -> None:
        with pytest.raises(TypeError, match="RegistryTarget extra_tags"):
            RegistryTarget(
                name="registry.example.com/team/app",
                extra_tags=extra_tags,  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("", id="empty"),
            pytest.param("has space", id="space"),
            pytest.param("a/b", id="slash"),
            pytest.param("-leading", id="leading-dash"),
            pytest.param("a" * 129, id="too-long"),
            pytest.param(123, id="non-string"),
        ],
    )
    def test_extra_tags_reject_invalid_entries(self, entry: object) -> None:
        with pytest.raises(SpecValidationError, match=r"RegistryTarget extra_tags entry"):
            RegistryTarget(
                name="registry.example.com/team/app",
                extra_tags=[entry],  # type: ignore[list-item]  # runtime type boundary
            )

    def test_extra_tags_deduplicate_case_sensitively_in_caller_order(self) -> None:
        target = RegistryTarget(
            name="registry.example.com/team/app",
            extra_tags=["latest", "Latest", "latest", "ci-scan"],
        )

        assert target.extra_tags == ("latest", "Latest", "ci-scan")
        assert isinstance(target.extra_tags, tuple)

    def test_extra_tags_isolate_the_caller_sequence(self) -> None:
        caller_tags = ["latest"]
        target = RegistryTarget(name="registry.example.com/team/app", extra_tags=caller_tags)

        caller_tags.append("ci-scan")

        assert target.extra_tags == ("latest",)

    def test_extra_tags_preserve_primary_overlap_until_tag_resolution(self) -> None:
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", extra_tags=("v1", "latest")
        )

        assert target.extra_tags == ("v1", "latest")

    def test_legacy_hash_shape_survives_the_default_extra_tags(self) -> None:
        name = "registry.example.com/team/app"

        assert hash(RegistryTarget(name)) == hash((name, None, None, (), True))
        assert RegistryTarget(name, extra_tags=()) == RegistryTarget(name)

    def test_extra_tags_distinguish_otherwise_identical_targets(self) -> None:
        name = "registry.example.com/team/app"
        aliased = RegistryTarget(name, extra_tags=("latest",))

        assert len({RegistryTarget(name), aliased}) == 2
        assert aliased == RegistryTarget(name, extra_tags=("latest",))
        assert hash(aliased) == hash((name, None, None, (), True, ("latest",)))

    def test_exists_is_always_false(self) -> None:
        assert (
            RegistryTarget(name="registry.example.com/team/app").exists(hash="abc123", client=None)
            is False
        )

    def test_local_cache_lookup_is_unsupported(self) -> None:
        with pytest.raises(RuntimeError, match="does not support local cache lookup"):
            RegistryTarget(name="registry.example.com/team/app").result_from_cache(
                hash="abc123", client=None
            )

    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("", id="empty"),
            pytest.param("Registry/App", id="uppercase-path"),
            pytest.param("registry.example.com/app:latest", id="tagged"),
            pytest.param("registry.example.com/app@sha256:abc", id="digested"),
            pytest.param("   ", id="whitespace"),
        ],
    )
    def test_rejects_invalid_repository_names(self, name: str) -> None:
        with pytest.raises(SpecValidationError, match="RegistryTarget name"):
            RegistryTarget(name=name)

    @pytest.mark.parametrize(
        "tag",
        [
            pytest.param("", id="empty"),
            pytest.param("has space", id="space"),
            pytest.param("a" * 129, id="too-long"),
            pytest.param("-leading", id="leading-dash"),
            pytest.param("a/b", id="slash"),
        ],
    )
    def test_rejects_invalid_tags(self, tag: str) -> None:
        with pytest.raises(SpecValidationError, match="RegistryTarget tag"):
            RegistryTarget(name="registry.example.com/team/app", tag=tag)

    @pytest.mark.parametrize(
        "oci_mediatypes",
        [
            pytest.param(1, id="int-one"),
            pytest.param(0, id="int-zero"),
            pytest.param("true", id="string"),
        ],
    )
    def test_rejects_non_bool_oci_mediatypes(self, oci_mediatypes: object) -> None:
        with pytest.raises(SpecValidationError, match="RegistryTarget oci_mediatypes"):
            RegistryTarget(
                name="registry.example.com/team/app",
                oci_mediatypes=oci_mediatypes,  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        "attach_spec_label",
        [
            pytest.param(1, id="int"),
            pytest.param("false", id="string"),
        ],
    )
    def test_rejects_non_bool_attach_spec_label(self, attach_spec_label: object) -> None:
        with pytest.raises(SpecValidationError, match="RegistryTarget attach_spec_label"):
            RegistryTarget(
                name="registry.example.com/team/app",
                attach_spec_label=attach_spec_label,  # type: ignore[arg-type]  # runtime boundary
            )

    @pytest.mark.parametrize("labels", [None, {}])
    def test_absent_runtime_labels_normalize_to_none(self, labels: dict[str, str] | None) -> None:
        target = RegistryTarget(name="registry.example.com/team/app", labels=labels)

        assert target.labels is None
        assert target == RegistryTarget(name="registry.example.com/team/app")

    def test_runtime_labels_are_validated_frozen_and_hashable_by_value(self) -> None:
        first = RegistryTarget(
            name="registry.example.com/team/app",
            labels={"z.example": "last", "a.example": "first"},
        )
        same = RegistryTarget(
            name="registry.example.com/team/app",
            labels={"a.example": "first", "z.example": "last"},
        )
        other = RegistryTarget(name="registry.example.com/team/app", labels={"a.example": "other"})

        assert isinstance(first.labels, MappingProxyType)
        assert list(first.labels or {}) == ["a.example", "z.example"]
        with pytest.raises(TypeError):
            cast(dict[str, str], first.labels)["new.example"] = "x"
        assert first == same
        assert hash(first) == hash(same)
        assert first != other
        assert len({first, same, other}) == 2

    def test_runtime_labels_reject_the_reserved_containerspec_namespace(self) -> None:
        with pytest.raises(SpecValidationError, match="reserved"):
            RegistryTarget(
                name="registry.example.com/team/app", labels={"containerspec.runtime": "x"}
            )

    def test_runtime_labels_reject_a_non_mapping(self) -> None:
        with pytest.raises(TypeError, match="mapping"):
            RegistryTarget(
                name="registry.example.com/team/app",
                labels=["com.example.ci"],  # type: ignore[arg-type]  # runtime boundary
            )

    @pytest.mark.asyncio
    async def test_export_pushes_one_image_and_verifies_the_metadata_digest(self) -> None:
        initial_metadata_states: list[tuple[int, bool]] = []

        async def write_metadata(**call: Any) -> None:
            metadata_path = Path(call["metadata_file"])
            initial_metadata_states.append(
                await asyncio.to_thread(
                    lambda: (metadata_path.parent.stat().st_mode & 0o777, metadata_path.exists())
                )
            )
            await _write_metadata(**call)

        backend = FakeBackend(on_export=write_metadata)
        target = RegistryTarget(
            name="registry.example.com/team/app",
            labels={"z.example": "last", "a.example": "first"},
        )

        result = await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        call = backend.calls[0]
        assert call["output_type"] == "image"
        assert call["output_path"] is None
        assert call["push"] is True
        assert "oci_mediatypes" not in call
        assert "extra_tags" not in call
        assert Path(call["metadata_file"]).name == "metadata.json"
        assert list(call["labels"].items()) == [
            ("a.example", "first"),
            ("z.example", "last"),
            (SPEC_LABEL, '{"base": {}}'),
        ]
        assert result == PushedImage(
            tag="registry.example.com/team/app:sha-abc123def4567890",
            digest=_DIGEST,
            digest_ref=f"registry.example.com/team/app@{_DIGEST}",
            spec_hash=hashlib.sha256(b'{"base": {}}').hexdigest()[:16],
        )
        # The builder alone creates metadata inside a private directory, which is
        # removed after verification.
        assert initial_metadata_states == [(0o700, False)]
        assert not Path(call["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    async def test_export_omits_the_canonical_label_when_not_attached(self) -> None:
        backend = FakeBackend(on_export=_write_metadata)
        target = RegistryTarget(
            name="registry.example.com/team/app",
            labels={"com.example.ci": "42"},
            attach_spec_label=False,
        )

        await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert backend.calls[0]["labels"] == {"com.example.ci": "42"}

    @pytest.mark.asyncio
    async def test_export_publishes_effective_extra_tags_as_full_references(self) -> None:
        backend = FakeBackend(on_export=_write_metadata)
        target = RegistryTarget(
            name="registry.example.com/team/app",
            tag="v1",
            extra_tags=("latest", "v1", "release"),
        )

        await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        # The tag that spells the primary reference is skipped, and the rest keep
        # their caller order as full references.
        assert backend.calls[0]["extra_tags"] == (
            "registry.example.com/team/app:latest",
            "registry.example.com/team/app:release",
        )

    @pytest.mark.asyncio
    async def test_export_omits_extra_tags_when_every_tag_spells_the_primary(self) -> None:
        backend = PreMultiTagBackend(on_export=_write_metadata)
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1", extra_tags=("v1",))

        await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=cast(BuildBackend, backend),
            pull=False,
        )

        # Nothing survives primary-tag filtering, so a backend written before
        # multi-tag pushes receives no ``extra_tags`` keyword at all.
        assert "extra_tags" not in backend.calls[0]

    @pytest.mark.asyncio
    async def test_export_fails_closed_when_the_backend_predates_extra_tags(self) -> None:
        backend = PreMultiTagBackend()
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", extra_tags=("latest",)
        )

        with pytest.raises(TypeError, match="extra_tags"):
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=cast(BuildBackend, backend),
                pull=False,
            )

    @pytest.mark.asyncio
    async def test_export_logs_pushed_extra_tags_before_the_digest_is_read(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", extra_tags=("latest",)
        )

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="may have been pushed"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=FakeBackend(),
                pull=False,
            )

        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "tag", None) == "registry.example.com/team/app:v1"
        assert getattr(pushed, "extra_tags", None) == ["registry.example.com/team/app:latest"]

    @pytest.mark.asyncio
    async def test_export_forwards_oci_mediatypes_and_invocation_options(self) -> None:
        backend = FakeBackend(on_export=_write_metadata)
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=True)

        await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=True,
            build_args={"APP_VERSION": "1.2.3"},
            platform="linux/arm64",
            target_stage="builder",
            no_cache_filter=("builder",),
        )

        call = backend.calls[0]
        assert call["oci_mediatypes"] is True
        assert call["pull"] is True
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["target_stage"] == "builder"
        assert call["no_cache_filter"] == ("builder",)

    @pytest.mark.asyncio
    async def test_export_cleans_up_metadata_when_the_export_fails(self) -> None:
        backend = FakeBackend(error=RuntimeError("registry rejected the push"))
        target = RegistryTarget(name="registry.example.com/team/app")

        with pytest.raises(RuntimeError, match="registry rejected the push"):
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    async def test_export_reports_a_missing_metadata_file_after_a_possible_push(self) -> None:
        backend = FakeBackend()
        target = RegistryTarget(name="registry.example.com/team/app")

        with pytest.raises(BuildError, match="may have been pushed") as exc_info:
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        assert isinstance(exc_info.value.__cause__, FileNotFoundError)
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.parametrize(
        ("payload", "reason"),
        [
            pytest.param(b"not json", "not valid JSON", id="malformed-json"),
            pytest.param(b"[]", "does not contain a JSON object", id="not-an-object"),
            pytest.param(
                json.dumps({"containerimage.config.digest": _DIGEST}).encode(),
                "no string 'containerimage.digest'",
                id="config-digest-is-not-a-fallback",
            ),
            pytest.param(
                json.dumps({"containerimage.digest": "not-a-digest"}).encode(),
                "not a valid OCI digest",
                id="invalid-digest",
            ),
            pytest.param(
                json.dumps(
                    {"containerimage.digest": "not-a-digest", "containerimage.descriptor": None}
                ).encode(),
                "not a valid OCI digest",
                id="invalid-digest-before-descriptor",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_export_rejects_unusable_metadata_without_echoing_it(
        self, payload: bytes, reason: str
    ) -> None:
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))
        target = RegistryTarget(name="registry.example.com/team/app")

        with pytest.raises(BuildError) as exc_info:
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        message = str(exc_info.value)
        assert reason in message
        assert "may have been pushed" in message
        assert payload.decode(errors="replace") not in message
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(b'{"containerimage.digest":"metadata-secret",}', id="malformed-json"),
            pytest.param(
                b'{"containerimage.digest":"metadata-secret","value":"\xff"}',
                id="invalid-encoding",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_invalid_json_is_not_echoed_through_the_exception_chain(
        self, payload: bytes
    ) -> None:
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))

        with pytest.raises(BuildError) as exc_info:
            await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        assert str(exc_info.value).startswith("Could not verify the pushed image digest")
        cause = exc_info.value.__cause__
        assert isinstance(cause, SpecValidationError)
        assert str(cause) == "build metadata file is not valid JSON"
        rendered_exception = "".join(traceback.format_exception(exc_info.value))
        assert "0xff" not in rendered_exception
        assert "metadata-secret" not in rendered_exception
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    async def test_invalid_metadata_digest_is_not_echoed_through_the_exception_chain(
        self,
    ) -> None:
        invalid_digest = "metadata-secret-that-is-not-an-oci-digest"
        payload = json.dumps({"containerimage.digest": invalid_digest}).encode()
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))

        with pytest.raises(BuildError) as exc_info:
            await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        assert isinstance(exc_info.value.__cause__, SpecValidationError)
        assert invalid_digest not in "".join(traceback.format_exception(exc_info.value))

    @pytest.mark.asyncio
    async def test_export_bounds_the_metadata_read(self) -> None:
        cap = 64
        backend = FakeBackend(
            on_export=_metadata_payload_writer(
                json.dumps({"containerimage.digest": _DIGEST, "padding": "x" * cap}).encode()
            )
        )
        target = RegistryTarget(name="registry.example.com/team/app")

        with (
            patch.object(targets_mod, "_MAX_METADATA_FILE_BYTES", cap),
            pytest.raises(BuildError, match=f"exceeds the {cap} byte limit"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

    @pytest.mark.asyncio
    async def test_export_reads_the_metadata_off_the_event_loop_thread(self) -> None:
        loop_thread = threading.get_ident()
        read_threads: list[int] = []
        real_read = targets_mod._read_pushed_image_metadata

        def record_thread(meta_path: Path) -> targets_mod._PushedImageMetadata:
            read_threads.append(threading.get_ident())
            return real_read(meta_path)

        with patch.object(targets_mod, "_read_pushed_image_metadata", side_effect=record_thread):
            result = await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=FakeBackend(on_export=_write_metadata),
                pull=False,
            )

        assert result.digest == _DIGEST
        assert read_threads != []
        assert read_threads[0] != loop_thread

    @pytest.mark.asyncio
    async def test_export_cleans_up_metadata_when_the_export_is_cancelled(self) -> None:
        export_started = asyncio.Event()
        never = asyncio.Event()

        async def block(**call: Any) -> None:
            export_started.set()
            await never.wait()

        backend = FakeBackend(on_export=block)
        target = RegistryTarget(name="registry.example.com/team/app")
        task = asyncio.create_task(
            target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        )
        await export_started.wait()
        meta_dir = Path(backend.calls[0]["metadata_file"]).parent
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert not meta_dir.exists()

    @pytest.mark.asyncio
    async def test_cancelling_metadata_read_defers_cleanup_until_the_worker_exits(self) -> None:
        read_started = threading.Event()
        release_read = threading.Event()
        cleanup_done = threading.Event()
        real_remove_tree_async = targets_mod.remove_tree_async

        def blocking_read(meta_path: Path) -> targets_mod._PushedImageMetadata:
            with meta_path.open("rb"):
                read_started.set()
                assert release_read.wait(timeout=5), "test did not release the metadata read"
            return targets_mod._PushedImageMetadata(digest=_DIGEST)

        async def record_cleanup(*args: Any, **kwargs: Any) -> None:
            await real_remove_tree_async(*args, **kwargs)
            cleanup_done.set()

        backend = FakeBackend(on_export=_write_metadata)
        target = RegistryTarget(name="registry.example.com/team/app")
        with (
            patch.object(targets_mod, "_read_pushed_image_metadata", side_effect=blocking_read),
            patch.object(targets_mod, "remove_tree_async", side_effect=record_cleanup),
        ):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag="registry.example.com/team/app:v1",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=backend,
                    pull=False,
                )
            )
            assert await asyncio.to_thread(read_started.wait, 5)
            meta_dir = Path(backend.calls[0]["metadata_file"]).parent
            try:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                # The worker still has the file open. In particular, Windows cannot
                # reclaim this directory until that worker has exited.
                assert meta_dir.exists()
            finally:
                release_read.set()
                assert await asyncio.to_thread(cleanup_done.wait, 5)

        assert not meta_dir.exists()

    @pytest.mark.asyncio
    async def test_cleanup_cancellation_after_success_is_raised(self) -> None:
        async def cancel_cleanup(*args: Any, **kwargs: Any) -> None:
            raise asyncio.CancelledError

        with (
            patch.object(targets_mod, "remove_tree_async", side_effect=cancel_cleanup),
            pytest.raises(asyncio.CancelledError),
        ):
            await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=FakeBackend(on_export=_write_metadata),
                pull=False,
            )

    @pytest.mark.asyncio
    async def test_cleanup_cancellation_does_not_mask_a_primary_failure(self) -> None:
        async def cancel_cleanup(*args: Any, **kwargs: Any) -> None:
            raise asyncio.CancelledError

        backend = FakeBackend(error=RuntimeError("registry rejected the push"))

        with (
            patch.object(targets_mod, "remove_tree_async", side_effect=cancel_cleanup),
            pytest.raises(RuntimeError, match="registry rejected the push"),
        ):
            await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

    @pytest.mark.asyncio
    async def test_single_manifest_requires_disabled_attestations_before_staging(self) -> None:
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        with (
            patch.object(
                targets_mod.tempfile,
                "mkdtemp",
                side_effect=AssertionError("metadata directory must not be created"),
            ) as mkdtemp,
            patch("containerspec.backends.asyncio.create_subprocess_exec") as execute,
            pytest.raises(SpecValidationError, match="oci_mediatypes=False"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=BuildKitBackend(),
                pull=False,
            )

        mkdtemp.assert_not_called()
        execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_single_manifest_is_accepted_with_disabled_attestations(self) -> None:
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=lambda *_args, **_kwargs: make_proc(),
            ) as execute,
            patch.object(
                targets_mod,
                "_read_pushed_image_metadata",
                return_value=targets_mod._PushedImageMetadata(digest=_DIGEST),
            ),
        ):
            result = await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=BuildKitBackend(provenance=False, sbom=False),
                pull=False,
            )

        cmd = list(execute.call_args.args)
        output = cmd[cmd.index("--output") + 1]
        assert "oci-mediatypes=false" in output
        assert "--provenance=false" in cmd
        assert result.digest == _DIGEST
        assert result.media_type is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "media_type",
        [
            pytest.param(_OCI_IMAGE_MANIFEST, id="oci-image-manifest"),
            pytest.param(_DOCKER_V2_MANIFEST, id="docker-v2-manifest"),
            pytest.param(_OCI_IMAGE_INDEX, id="oci-image-index"),
            pytest.param(_DOCKER_MANIFEST_LIST, id="docker-manifest-list"),
            pytest.param("application/vnd.example.artifact.v2+json", id="unregistered"),
            pytest.param("Application/VND.OCI.Image.Index.V1+JSON", id="preserved-casing"),
        ],
    )
    async def test_export_reports_the_descriptor_media_type_verbatim(self, media_type: str) -> None:
        backend = FakeBackend(
            on_export=_metadata_payload_writer(_metadata_with_media_type(media_type))
        )

        result = await RegistryTarget(name="registry.example.com/team/app").export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert result.media_type == media_type
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            pytest.param(json.dumps({"containerimage.digest": _DIGEST}).encode(), id="no-key"),
            pytest.param(
                _metadata_with_descriptor({"digest": _DIGEST, "size": 1234}),
                id="descriptor-without-media-type",
            ),
        ],
    )
    async def test_export_reports_no_media_type_when_the_builder_reports_none(
        self, payload: bytes
    ) -> None:
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))

        result = await RegistryTarget(name="registry.example.com/team/app").export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert result.media_type is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("payload", "reason"),
        [
            pytest.param(
                _metadata_with_descriptor(None),
                "'containerimage.descriptor' is not a JSON object",
                id="null-descriptor",
            ),
            pytest.param(
                _metadata_with_descriptor([_OCI_IMAGE_MANIFEST]),
                "'containerimage.descriptor' is not a JSON object",
                id="list-descriptor",
            ),
            pytest.param(
                _metadata_with_descriptor("descriptor-secret"),
                "'containerimage.descriptor' is not a JSON object",
                id="string-descriptor",
            ),
            pytest.param(
                _metadata_with_descriptor({"mediaType": None}),
                "'containerimage.descriptor.mediaType' is not a string",
                id="null-media-type",
            ),
            pytest.param(
                _metadata_with_descriptor({"mediaType": 42}),
                "'containerimage.descriptor.mediaType' is not a string",
                id="numeric-media-type",
            ),
            pytest.param(
                _metadata_with_media_type("text/plain; charset=utf-8"),
                "'containerimage.descriptor.mediaType' is not a valid OCI media type",
                id="mime-parameters",
            ),
            pytest.param(
                _metadata_with_media_type("not-a-media-type"),
                "'containerimage.descriptor.mediaType' is not a valid OCI media type",
                id="missing-separator",
            ),
        ],
    )
    @pytest.mark.parametrize("oci_mediatypes", [None, True, False], ids=lambda v: f"oci={v}")
    async def test_export_rejects_unusable_descriptor_metadata_without_echoing_it(
        self, payload: bytes, reason: str, oci_mediatypes: bool | None
    ) -> None:
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=oci_mediatypes)

        with pytest.raises(BuildError) as exc_info:
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        message = str(exc_info.value)
        assert message.startswith("Could not verify the pushed image metadata")
        assert reason in message
        assert "may have been pushed" in message
        # The digest was verified; only the descriptor metadata was unusable.
        assert "digest could not be verified" not in message
        assert payload.decode(errors="replace") not in message
        assert payload.decode(errors="replace") not in "".join(
            traceback.format_exception(exc_info.value)
        )
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    async def test_invalid_media_type_has_a_safe_validation_cause(self) -> None:
        secret = "registry-token-0123456789"
        payload = _metadata_with_media_type(f"{secret}/plain; charset=utf-8")
        backend = FakeBackend(on_export=_metadata_payload_writer(payload))

        with pytest.raises(BuildError) as exc_info:
            await RegistryTarget(name="registry.example.com/team/app").export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        cause = exc_info.value.__cause__
        assert isinstance(cause, SpecValidationError)
        assert str(cause) == "containerimage.descriptor.mediaType is not a valid OCI media type"
        assert secret not in "".join(traceback.format_exception(exc_info.value))
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "media_type",
        [
            pytest.param(_OCI_IMAGE_INDEX, id="oci-image-index"),
            pytest.param(_DOCKER_MANIFEST_LIST, id="docker-manifest-list"),
            pytest.param("Application/VND.OCI.Image.Index.V1+JSON", id="mixed-casing"),
        ],
    )
    async def test_export_rejects_an_image_index_for_a_single_manifest_request(
        self, media_type: str
    ) -> None:
        backend = FakeBackend(
            on_export=_metadata_payload_writer(_metadata_with_media_type(media_type))
        )
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        with pytest.raises(BuildError) as exc_info:
            await target.export(
                dockerfile="FROM base\n",
                tag="registry.example.com/team/app:v1",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )

        message = str(exc_info.value)
        assert "oci_mediatypes=False requires a single manifest" in message
        assert "may already have been pushed to the registry as an image index" in message
        # Only the closed-set canonical spelling is quoted, never the builder's casing.
        assert f"the image as {media_type.lower()}" in message
        if media_type != media_type.lower():
            assert media_type not in message
        assert not Path(backend.calls[0]["metadata_file"]).parent.exists()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("oci_mediatypes", [None, True], ids=lambda v: f"oci={v}")
    async def test_export_preserves_an_image_index_when_media_types_are_not_forced(
        self, oci_mediatypes: bool | None
    ) -> None:
        backend = FakeBackend(
            on_export=_metadata_payload_writer(_metadata_with_media_type(_OCI_IMAGE_INDEX))
        )
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=oci_mediatypes)

        result = await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert result.media_type == _OCI_IMAGE_INDEX

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "media_type",
        [
            pytest.param(_DOCKER_V2_MANIFEST, id="docker-v2-manifest"),
            pytest.param(_OCI_IMAGE_MANIFEST, id="oci-image-manifest"),
            pytest.param("application/vnd.example.artifact.v2+json", id="unregistered"),
        ],
    )
    async def test_single_manifest_request_accepts_non_index_media_types(
        self, media_type: str
    ) -> None:
        backend = FakeBackend(
            on_export=_metadata_payload_writer(_metadata_with_media_type(media_type))
        )
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        result = await target.export(
            dockerfile="FROM base\n",
            tag="registry.example.com/team/app:v1",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
        )

        assert result.media_type == media_type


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
        write_artifact_sidecar(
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
        assert result.cached is True

    def test_lookup_cache_conforms_to_atomic_cache_target(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=512)
        assert isinstance(target, AtomicCacheTarget)
        assert target.lookup_cache(hash="abc123def4567890", client=None) is None

        rootfs_path.write_bytes(b"fake ext4")
        write_artifact_sidecar(
            tmp_path / "rootfs.ext4.containerspec.json",
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
            target_params={"size_mb": 512, "converter": "mke2fs"},
        )
        assert target.lookup_cache(hash="abc123def4567890", client=None) == FirecrackerRootfs(
            path=str(rootfs_path), hash="abc123def4567890", size_mb=512, cached=True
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
                path=str(rootfs_path), hash="bbbbbbbbbbbbbbbb", size_mb=512, cached=True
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
                path=str(rootfs_path), hash="bbbbbbbbbbbbbbbb", size_mb=512, cached=True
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

    @pytest.mark.asyncio
    async def test_export_omits_build_options_for_a_backend_that_predates_them(
        self, tmp_path: Path
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = LegacyShapeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=cast(BuildBackend, backend),
                pull=False,
            )

        # The backend accepts none of these invocation options, so forwarding any
        # would raise TypeError exactly as a real backend predating them would.
        assert "build_args" not in backend.calls[0]
        assert "platform" not in backend.calls[0]
        assert "target_stage" not in backend.calls[0]
        assert "no_cache" not in backend.calls[0]
        assert "no_cache_filter" not in backend.calls[0]

    @pytest.mark.asyncio
    async def test_export_forwards_invocation_options_to_the_backend(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
                build_args={"APP_VERSION": "1.2.3"},
                platform="linux/arm64",
                target_stage="builder",
                no_cache=True,
            )

        call = backend.calls[0]
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["target_stage"] == "builder"
        assert call["no_cache"] is True


class TestFirecrackerRootfsConverter:
    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("", id="empty"),
            pytest.param("   ", id="whitespace"),
            pytest.param("/", id="root"),
            pytest.param(".", id="dot"),
            pytest.param("..", id="dot-dot"),
            pytest.param("out/rootfs.ext4/", id="trailing-slash"),
            pytest.param("out/rootfs.ext4/.", id="trailing-dot"),
            pytest.param("a\nb", id="newline"),
        ],
    )
    def test_rejects_invalid_artifact_paths(self, path: str) -> None:
        with pytest.raises(ValueError, match="FirecrackerRootfsTarget path"):
            FirecrackerRootfsTarget(path=path)

    @pytest.mark.parametrize(
        "converter_image",
        [
            pytest.param("", id="empty"),
            pytest.param("bad image", id="space"),
            pytest.param("img\nUSER root", id="newline-injection"),
            pytest.param("img@", id="missing-digest"),
        ],
    )
    def test_rejects_invalid_converter_images(self, converter_image: str) -> None:
        with pytest.raises(ValueError, match="converter_image"):
            FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter_image=converter_image)

    def test_preflight_checks_publish_lock_before_mke2fs(self, tmp_path: Path) -> None:
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)

        with (
            patch("containerspec.targets._fcntl", None),
            patch("containerspec.targets.check_mke2fs", autospec=True) as check,
            pytest.raises(RuntimeError, match=r"POSIX fcntl\.flock"),
        ):
            target.preflight_export()

        check.assert_not_called()

    def test_preflight_reports_missing_mke2fs(self, tmp_path: Path) -> None:
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)

        with (
            patch(
                "containerspec.targets.check_mke2fs",
                side_effect=MissingToolError("mke2fs not found"),
            ),
            pytest.raises(MissingToolError, match="mke2fs not found"),
        ):
            target.preflight_export()

    def test_oci2rootfs_preflight_does_not_require_mke2fs(self, tmp_path: Path) -> None:
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="oci2rootfs"
        )

        with patch("containerspec.targets.check_mke2fs", autospec=True) as check:
            target.preflight_export()

        check.assert_not_called()

    def test_default_converter_is_mke2fs(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4")
        assert t.converter == "mke2fs"

    def test_oci2rootfs_converter(self) -> None:
        t = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter="oci2rootfs")
        assert t.converter == "oci2rootfs"
        assert t.converter_image == "oci2rootfs:latest"

    def test_rootfs_converter_alias_covers_exactly_the_supported_modes(self) -> None:
        from containerspec.targets import RootfsConverter

        modes = get_args(RootfsConverter.__value__)
        assert set(modes) == {"mke2fs", "oci2rootfs"}
        for mode in modes:
            target = FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", converter=mode)
            assert target.converter == mode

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

    @pytest.mark.parametrize(
        "converter",
        ["", "tar", "docker", "MKE2FS"],
        ids=["empty", "tar", "docker", "uppercase"],
    )
    def test_rejects_unknown_converter(self, converter: str) -> None:
        with pytest.raises(ValueError, match="converter"):
            FirecrackerRootfsTarget(
                path="/tmp/rootfs.ext4",
                converter=converter,  # type: ignore[arg-type]  # rejected at runtime
            )

    @pytest.mark.parametrize(
        "size_mb",
        [0, -1, -512, True, False],
        ids=["zero", "negative-one", "negative", "bool-true", "bool-false"],
    )
    def test_rejects_non_positive_or_bool_size_mb(self, size_mb: object) -> None:
        with pytest.raises(ValueError, match="size_mb"):
            FirecrackerRootfsTarget(path="/tmp/rootfs.ext4", size_mb=size_mb)  # type: ignore[arg-type]


class TestFirecrackerRootfsExport:
    @pytest.mark.asyncio
    async def test_export_extracts_bare_hash_and_writes_sidecar(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch(
                "containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image
            ) as create,
        ):
            result = await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
            )
        assert len(backend.calls) == 1
        kwargs = backend.calls[0]
        assert kwargs["output_type"] == "local"
        assert kwargs["pull"] is False
        assert kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}
        assert kwargs["context_path"] == "."
        # Staging happens in a same-parent directory, and the exported tree stays
        # separate from the ext4 image it is packed into.
        create_kwargs = create.call_args.kwargs
        assert create_kwargs["buildah_unshare"] is False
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
        assert result.cached is False
        assert export_staging_dirs(tmp_path) == []
        # Result carries the bare hash, consistent with result_from_cache.
        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == "abc123def4567890"
        assert result.path == str(rootfs_path)
        assert result.size_mb == 64

    @pytest.mark.asyncio
    async def test_rootless_export_creates_ext4_in_namespace_and_cleans_rootfs_tree(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock) as solve,
            patch(
                "containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image
            ) as create,
            patch("asyncio.create_subprocess_exec", side_effect=_cleanup_exec(recorded)),
        ):
            result = await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootless_buildah_backend,
                pull=False,
            )

        assert solve.await_count == 1
        assert solve.call_args.kwargs["output_type"] == "local"
        assert create.call_args.kwargs["buildah_unshare"] is True
        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert result.hash == "abc123def4567890"
        assert rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_rootless_export_cleans_rootfs_tree_when_export_fails(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        async def failing_solve(**_kwargs: object) -> None:
            raise BuildError("buildah bud exploded")

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(
                BuildahBackend,
                "solve_and_export",
                new_callable=AsyncMock,
                side_effect=failing_solve,
            ),
            patch("asyncio.create_subprocess_exec", side_effect=_cleanup_exec(recorded)),
            pytest.raises(BuildError, match="buildah bud exploded"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootless_buildah_backend,
                pull=False,
            )

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert not rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_rootless_export_cleans_rootfs_tree_when_ext4_creation_fails(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        async def failing_create(**_kwargs: object) -> None:
            raise BuildError("mke2fs exploded")

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=failing_create),
            patch("asyncio.create_subprocess_exec", side_effect=_cleanup_exec(recorded)),
            pytest.raises(BuildError, match="mke2fs exploded"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootless_buildah_backend,
                pull=False,
            )

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert not rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_rootless_export_cleanup_failure_preserves_primary_error(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        async def failing_create(**_kwargs: object) -> None:
            raise BuildError("mke2fs exploded")

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=failing_create),
            patch(
                "asyncio.create_subprocess_exec",
                side_effect=_cleanup_exec(recorded, returncode=1),
            ),
            pytest.raises(BuildError, match="mke2fs exploded"),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootless_buildah_backend,
                pull=False,
            )

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)

    @pytest.mark.asyncio
    async def test_rootless_export_cleanup_failure_after_success_is_raised(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
            patch(
                "asyncio.create_subprocess_exec",
                side_effect=_cleanup_exec(recorded, returncode=1),
            ),
            pytest.raises(BuildError, match=re.escape(ROOTFS_CLEANUP_LABEL)),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootless_buildah_backend,
                pull=False,
            )

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert not rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_rootless_export_runs_cleanup_when_cancelled(
        self, tmp_path: Path, rootless_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []
        create_started = asyncio.Event()

        async def slow_create(**_kwargs: object) -> None:
            create_started.set()
            await asyncio.Event().wait()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=slow_create),
            patch("asyncio.create_subprocess_exec", side_effect=_cleanup_exec(recorded)),
        ):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=rootless_buildah_backend,
                    pull=False,
                )
            )
            await asyncio.wait_for(create_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert not rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_rootless_export_cleanup_cancellation_after_success_is_raised(
        self,
        tmp_path: Path,
        rootless_buildah_backend: BuildahBackend,
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_proc = make_proc(returncode=0)

        async def wait_for_release() -> int:
            cleanup_started.set()
            await release_cleanup.wait()
            return 0

        cleanup_proc.wait = AsyncMock(side_effect=wait_for_release)

        async def fake_exec(*cmd: str, **_kwargs: object) -> Any:
            recorded.append(list(cmd))
            return cleanup_proc

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        ):
            task = asyncio.create_task(
                target.export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    canonical_json='{"base": {}}',
                    client=None,
                    backend=rootless_buildah_backend,
                    pull=False,
                )
            )
            await asyncio.wait_for(cleanup_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            release_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        (cleanup_cmd,) = recorded
        _assert_rootfs_cleanup_command(cleanup_cmd, rootfs_path=rootfs_path)
        assert not rootfs_path.exists()

    @pytest.mark.asyncio
    async def test_rootful_export_skips_in_namespace_cleanup(
        self, tmp_path: Path, rootful_buildah_backend: BuildahBackend
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        recorded: list[list[str]] = []

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch.object(BuildahBackend, "solve_and_export", new_callable=AsyncMock),
            patch(
                "containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image
            ) as create,
            patch("asyncio.create_subprocess_exec", side_effect=_cleanup_exec(recorded)),
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=rootful_buildah_backend,
                pull=False,
            )

        assert create.call_args.kwargs["buildah_unshare"] is False
        assert recorded == []
        assert rootfs_path.exists()
        assert export_staging_dirs(tmp_path) == []

    @pytest.mark.asyncio
    async def test_mke2fs_export_forwards_custom_context_path(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        context_dir = tmp_path / "staged-context"
        context_dir.mkdir()
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = FakeBackend()
        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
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
        kwargs = backend.calls[0]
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
        backend = FakeBackend(on_export=write_oci_archive)

        with patch(
            "containerspec.targets.convert_oci_to_rootfs",
            autospec=True,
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
        assert len(backend.calls) == 1
        solve_kwargs = backend.calls[0]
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
    async def test_oci2rootfs_export_forwards_invocation_options(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64, converter="oci2rootfs")
        backend = FakeBackend(on_export=write_oci_archive)

        with patch(
            "containerspec.targets.convert_oci_to_rootfs",
            autospec=True,
            side_effect=_write_oci2rootfs_image,
        ):
            await target.export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
                build_args={"APP_VERSION": "1.2.3"},
                platform="linux/arm64",
                target_stage="builder",
                no_cache_filter=("runtime",),
            )

        call = backend.calls[0]
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["target_stage"] == "builder"
        assert call["no_cache_filter"] == ("runtime",)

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
        backend = FakeBackend(on_export=write_oci_archive)
        with patch(
            "containerspec.targets.convert_oci_to_rootfs",
            autospec=True,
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
        solve_kwargs = backend.calls[0]
        assert solve_kwargs["context_path"] == str(context_dir)
        assert solve_kwargs["labels"] == {"containerspec.image_spec": '{"base": {}}'}

    @pytest.mark.asyncio
    async def test_export_writes_sidecar_off_the_event_loop_thread(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        backend = FakeBackend()
        loop_thread = threading.get_ident()
        sidecar_threads: list[int] = []

        def record_thread(path: str, **kwargs: Any) -> None:
            sidecar_threads.append(threading.get_ident())
            write_sidecar(path, **kwargs)

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
            patch("containerspec.targets.write_sidecar", autospec=True, side_effect=record_thread),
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
    @pytest.mark.parametrize(
        "path",
        [
            pytest.param("", id="empty"),
            pytest.param("   ", id="whitespace"),
            pytest.param("/", id="root"),
            pytest.param(".", id="dot"),
            pytest.param("..", id="dot-dot"),
            pytest.param("out/app.oci.tar/", id="trailing-slash"),
            pytest.param("out/app.oci.tar/.", id="trailing-dot"),
            pytest.param("a\x00b", id="nul"),
        ],
    )
    def test_rejects_invalid_artifact_paths(self, path: str) -> None:
        with pytest.raises(ValueError, match="OciTarget path"):
            OciTarget(path=path)

    def test_needs_client_false(self) -> None:
        assert OciTarget(path="/tmp/tar.tar").needs_client is False

    def test_exists_false_when_no_sidecar(self, tmp_path: Path) -> None:
        target = OciTarget(path=str(tmp_path / "tar.tar"))
        assert target.exists(hash="abc123", client=None) is False

    def test_exists_true_when_sidecar_hash_matches(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        oci_path.write_bytes(b"fake tar")
        sidecar = tmp_path / "tar.tar.containerspec.json"
        write_artifact_sidecar(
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
        assert result.cached is True

    def test_lookup_cache_conforms_to_atomic_cache_target(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        assert isinstance(target, AtomicCacheTarget)
        assert target.lookup_cache(hash="abc123def4567890", client=None) is None

        oci_path.write_bytes(b"fake tar")
        write_artifact_sidecar(
            tmp_path / "tar.tar.containerspec.json",
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        assert target.lookup_cache(hash="abc123def4567890", client=None) == OciArtifact(
            path=str(oci_path), hash="abc123def4567890", cached=True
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
            expected_hit_b=OciArtifact(path=str(oci_path), hash="bbbbbbbbbbbbbbbb", cached=True),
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
            expected_hit_b=OciArtifact(path=str(oci_path), hash="bbbbbbbbbbbbbbbb", cached=True),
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
        backend = FakeBackend(on_export=write_oci_archive)

        result = await target.export(
            dockerfile="FROM base\n",
            tag="containerspec-oci:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=True,
        )
        kwargs = backend.calls[0]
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
        assert export_staging_dirs(tmp_path) == []
        assert isinstance(result, OciArtifact)
        assert result.hash == "abc123def4567890"
        assert result.path == str(oci_path)
        assert result.cached is False

    @pytest.mark.asyncio
    async def test_export_creates_missing_parent_directories(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "nested" / "artifacts" / "image.tar"
        backend = FakeBackend(on_export=write_oci_archive)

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
        backend = FakeBackend(on_export=write_oci_archive)
        loop_thread = threading.get_ident()
        sidecar_threads: list[int] = []

        def record_thread(path: str, **kwargs: Any) -> None:
            sidecar_threads.append(threading.get_ident())
            write_sidecar(path, **kwargs)

        with patch("containerspec.targets.write_sidecar", autospec=True, side_effect=record_thread):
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

    @pytest.mark.asyncio
    async def test_export_forwards_invocation_options_to_the_backend(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        backend = FakeBackend(on_export=write_oci_archive)

        await OciTarget(path=str(oci_path)).export(
            dockerfile="FROM base\n",
            tag="containerspec-oci:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=backend,
            pull=False,
            build_args={"APP_VERSION": "1.2.3"},
            platform="linux/arm64",
            target_stage="builder",
            no_cache=True,
        )

        call = backend.calls[0]
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["target_stage"] == "builder"
        assert call["no_cache"] is True

    @pytest.mark.asyncio
    async def test_export_rejects_invalid_cache_controls_before_exporting(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "tar.tar"
        backend = FakeBackend(on_export=write_oci_archive)

        with pytest.raises(SpecValidationError, match="no_cache=True cannot be combined"):
            await OciTarget(path=str(oci_path)).export(
                dockerfile="FROM base\n",
                tag="containerspec-oci:sha-abc123def4567890",
                canonical_json='{"base": {}}',
                client=None,
                backend=backend,
                pull=False,
                no_cache=True,
                no_cache_filter=("builder",),
            )

        assert backend.calls == []
        assert not oci_path.exists()

    @pytest.mark.asyncio
    async def test_export_omits_empty_build_options_for_a_backend_that_predates_them(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "tar.tar"
        backend = LegacyShapeBackend(on_export=write_oci_archive)

        # The double accepts none of these invocation options, so forwarding even
        # an empty mapping or explicit None would break an existing custom backend.
        await OciTarget(path=str(oci_path)).export(
            dockerfile="FROM base\n",
            tag="containerspec-oci:sha-abc123def4567890",
            canonical_json='{"base": {}}',
            client=None,
            backend=cast(BuildBackend, backend),
            pull=False,
            build_args={},
            platform=None,
            target_stage=None,
            no_cache=False,
            no_cache_filter=(),
        )

        assert "build_args" not in backend.calls[0]
        assert "platform" not in backend.calls[0]
        assert "target_stage" not in backend.calls[0]
        assert "no_cache" not in backend.calls[0]
        assert "no_cache_filter" not in backend.calls[0]


def _miss_reasons(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [getattr(rec, "reason", "") for rec in log_records(caplog, "containerspec.cache.miss")]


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
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == [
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
        assert integrity_reasons(caplog) == []

    def test_zero_byte_artifact_with_matching_sidecar_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(EXT4_IMAGE_BYTES)
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=rootfs_path,
            hash_16="abc123def4567890",
        )
        rootfs_path.write_bytes(b"")
        target = FirecrackerRootfsTarget(path=str(rootfs_path))
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash="abc123def4567890", client=None) is False
        assert integrity_reasons(caplog) == ["artifact_empty"]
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
        assert integrity_reasons(caplog) == ["artifact_missing_or_not_file"]

    def test_valid_untouched_artifact_returns_true(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid oci archive payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is True
            )
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == ["artifact_sha256_mismatch"]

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
        assert integrity_reasons(caplog) == ["artifact_size_mismatch"]

    def test_modified_size_artifact_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"original artifact content")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        oci_path.write_bytes(b"truncated")
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert integrity_reasons(caplog) == ["artifact_size_mismatch"]

    def test_same_size_tampered_bytes_artifact_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"AAAA-original-payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        oci_path.write_bytes(b"BBBB-original-payload")
        with caplog.at_level(logging.WARNING, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert integrity_reasons(caplog) == ["artifact_sha256_mismatch"]

    def test_artifact_read_error_logs_reason_and_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        with (
            patch(
                "containerspec.targets.file_sha256",
                autospec=True,
                side_effect=OSError("io error"),
            ),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert integrity_reasons(caplog) == ["artifact_read_error"]

    def test_rootfs_changed_size_mb_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_artifact_sidecar(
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
        assert integrity_reasons(caplog) == []

    def test_rootfs_changed_converter_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_artifact_sidecar(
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
        assert integrity_reasons(caplog) == []

    def test_rootfs_changed_converter_image_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"ext4-bytes")
        sidecar_path = tmp_path / "rootfs.ext4.containerspec.json"
        write_artifact_sidecar(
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
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == ["sidecar_corrupt"]

    def test_hash_mismatch_logs_miss_and_returns_false(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="differenthash1234",
        )
        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )
        assert _miss_reasons(caplog) == ["hash_mismatch"]
        assert integrity_reasons(caplog) == []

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
        assert integrity_reasons(caplog) == ["sidecar_read_error"]
        assert _miss_reasons(caplog) == []

    def test_cache_rejection_logs_carry_artifact_hash_and_reason(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"original payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        target = OciTarget(path=str(oci_path))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            assert target.exists(hash="0000000000000000", client=None) is False
            oci_path.write_bytes(b"modified payload")
            assert target.exists(hash="abc123def4567890", client=None) is False

        (miss,) = log_records(caplog, "containerspec.cache.miss")
        (failed,) = log_records(caplog, "containerspec.cache.integrity_failed")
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
        write_artifact_sidecar(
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
        (failed,) = log_records(caplog, "containerspec.cache.integrity_failed")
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
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )
        message = os.strerror(err_no)

        with (
            patch(
                "containerspec.targets.file_sha256",
                autospec=True,
                side_effect=OSError(err_no, message, str(oci_path)),
            ),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        assert _miss_reasons(caplog) == []
        (failed,) = log_records(caplog, "containerspec.cache.integrity_failed")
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
        write_artifact_sidecar(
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
        (failed,) = log_records(caplog, "containerspec.cache.integrity_failed")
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
        write_artifact_sidecar(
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
        (failed,) = log_records(caplog, "containerspec.cache.integrity_failed")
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
        write_artifact_sidecar(
            sidecar_path,
            artifact_path=oci_path,
            hash_16="abc123def4567890",
        )

        with (
            patch(
                "containerspec.targets.file_sha256",
                autospec=True,
                side_effect=FileNotFoundError(
                    errno.ENOENT, os.strerror(errno.ENOENT), str(oci_path)
                ),
            ),
            caplog.at_level(logging.DEBUG, logger="containerspec"),
        ):
            assert (
                OciTarget(path=str(oci_path)).exists(hash="abc123def4567890", client=None) is False
            )

        (miss,) = log_records(caplog, "containerspec.cache.miss")
        assert miss.levelno == logging.DEBUG
        assert getattr(miss, "reason", None) == "concurrent_update"
        assert integrity_reasons(caplog) == []

    def test_artifact_and_sidecar_vanishing_before_stat_is_routine_miss(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        oci_path = tmp_path / "image.tar"
        oci_path.write_bytes(b"valid payload")
        sidecar_path = tmp_path / "image.tar.containerspec.json"
        write_artifact_sidecar(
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

        (miss,) = log_records(caplog, "containerspec.cache.miss")
        assert miss.levelno == logging.DEBUG
        assert getattr(miss, "reason", None) == "concurrent_update"
        assert integrity_reasons(caplog) == []


class TestResultTypes:
    @pytest.mark.parametrize(
        ("result", "field"),
        [
            pytest.param(BuiltImage(tag="x:sha-abc"), "tag", id="built-image"),
            pytest.param(
                FirecrackerRootfs(path="/tmp/rootfs.ext4", hash="abc", size_mb=1),
                "hash",
                id="firecracker-rootfs",
            ),
            pytest.param(OciArtifact(path="/tmp/tar.tar", hash="abc"), "hash", id="oci-artifact"),
            pytest.param(
                PushedImage(
                    tag="registry.example.com/app:v1",
                    digest=_DIGEST,
                    digest_ref=f"registry.example.com/app@{_DIGEST}",
                    spec_hash="abc123def4567890",
                ),
                "tag",
                id="pushed-image",
            ),
            pytest.param(DockerTarget(name="warden/test"), "name", id="docker-target"),
            pytest.param(
                RegistryTarget(name="registry.example.com/app"), "name", id="registry-target"
            ),
        ],
    )
    def test_targets_and_results_are_immutable(self, result: object, field: str) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(result, field, "changed")

    def test_pushed_image_fields(self) -> None:
        assert [field.name for field in dataclasses.fields(PushedImage)] == [
            "tag",
            "digest",
            "digest_ref",
            "spec_hash",
            "hf_home",
            "uid",
            "cached",
            "media_type",
        ]

    def test_built_image_fields(self) -> None:
        r = BuiltImage(tag="x:sha-abc")
        assert r.tag == "x:sha-abc"
        assert r.digest is None
        assert r.hf_home is None
        assert r.uid is None
        assert r.cached is False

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
        assert r.cached is False

    def test_oci_artifact_fields(self) -> None:
        r = OciArtifact(path="/tmp/tar.tar", hash="abc")
        assert r.path == "/tmp/tar.tar"
        assert r.hash == "abc"
        assert r.cached is False
