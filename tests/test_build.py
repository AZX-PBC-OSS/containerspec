from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import stat
import sys
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from docker.errors import APIError

from containerspec import (
    SPEC_LABEL,
    AtomicCacheTarget,
    BindMount,
    BuildahBackend,
    BuildError,
    BuildKitBackend,
    BuildTarget,
    BuiltImage,
    CacheMount,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    ImageSpec,
    MissingToolError,
    OciArtifact,
    OciTarget,
    RegistryTarget,
    SecretMount,
    SpecValidationError,
)
from containerspec._graph import hash_canonical_json
from tests.conftest import (
    EXT4_IMAGE_BYTES,
    OCI_ARCHIVE_BYTES,
    FakeBackend,
    FakeClock,
    FakeDockerClient,
    FakeDockerImage,
    FakeRegistryData,
    _sha256_digest,
    cleanup_build_context,
    docker_cache_hit_client,
    log_records,
    make_proc,
    record_local_image,
    write_artifact_sidecar,
    write_ext4_image,
    write_oci_archive,
)


def _path_exists(path: str | Path) -> bool:
    return Path(path).exists()


def _is_file(path: str | Path) -> bool:
    return Path(path).is_file()


def _observe_client_close(client: FakeDockerClient) -> threading.Event:
    """Wrap ``client.close`` so a test can await the close it observes."""
    closed = threading.Event()
    real_close = client.close

    def close() -> None:
        real_close()
        closed.set()

    client.close = close  # type: ignore[method-assign]  # observable close barrier
    return closed


class TestBuildStringShortcut:
    @pytest.mark.asyncio
    async def test_string_target_normalizes_to_docker_target_cache_hit(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"HF_HOME": "/data/hf"})
            .user(uid=1000, gid=1000, name="app")
        )
        hash_16 = spec.content_hash(client=None)[:16]
        client = docker_cache_hit_client(spec, image_id="sha256:cached")
        backend = FakeBackend()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == f"warden/test:sha-{hash_16}"
        assert result.cached is True
        assert client.images.get_calls == [f"warden/test:sha-{hash_16}"]
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_string_target_cache_miss_dispatches_to_backend(self) -> None:
        client = FakeDockerClient()
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=client)[:16]
        backend = FakeBackend()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == f"warden/test:sha-{hash_16}"
        assert result.cached is False
        assert len(backend.calls) == 1
        kwargs = backend.calls[0]
        assert kwargs["output_type"] == "docker"
        assert kwargs["output_path"] is None
        assert kwargs["tag"] == f"warden/test:sha-{hash_16}"
        assert kwargs["pull"] is True


class TestBuildDockerTargetSpecLabelCache:
    """The local target cache honours the target's spec-label policy in both directions."""

    @pytest.mark.asyncio
    async def test_attaching_target_reuses_an_image_carrying_its_own_label(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = docker_cache_hit_client(spec, image_id="sha256:cached")
        backend = FakeBackend()

        result = await spec.build(DockerTarget("warden/test"), client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert backend.calls == []

    @pytest.mark.parametrize(
        "labels",
        [
            pytest.param({}, id="unlabeled"),
            pytest.param(
                {SPEC_LABEL: '{"base": {"ref": "parent:1"}}'},
                id="inherited-parent-label",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_attaching_target_rebuilds_without_its_own_label(
        self, labels: dict[str, str]
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(
            local_images={tag: "sha256:stale"}, local_image_labels={tag: labels}
        )
        backend = FakeBackend()

        result = await spec.build(DockerTarget("warden/test"), client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.cached is False
        assert len(backend.calls) == 1
        assert backend.calls[0]["labels"] == {SPEC_LABEL: spec._canonical_json(client=None)}

    @pytest.mark.asyncio
    async def test_detached_target_reuses_an_unlabeled_cache_entry(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        async def record_export(**call: object) -> None:
            record_local_image(client, call)

        backend = FakeBackend(on_export=record_export)
        target = DockerTarget("warden/test", attach_spec_label=False)

        first = await spec.build(target, client=client, backend=backend)
        second = await spec.build(target, client=client, backend=backend)

        assert isinstance(first, BuiltImage)
        assert isinstance(second, BuiltImage)
        assert first.cached is False
        assert second.cached is True
        assert first.tag == second.tag == spec.tag("warden/test", client=client)
        assert len(backend.calls) == 1
        assert backend.calls[0]["labels"] == {}

    @pytest.mark.asyncio
    async def test_switching_to_a_detached_target_rebuilds_an_attached_image(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = docker_cache_hit_client(spec)
        backend = FakeBackend()

        result = await spec.build(
            DockerTarget("warden/test", attach_spec_label=False), client=client, backend=backend
        )

        assert isinstance(result, BuiltImage)
        assert result.cached is False
        assert len(backend.calls) == 1
        assert backend.calls[0]["labels"] == {}


class TestBuildDockerTargetExtraTags:
    """Extra local aliases apply on fresh exports and cache hits without changing identity."""

    @pytest.mark.asyncio
    async def test_fresh_build_applies_aliases_and_logs_them(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        async def record_export(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:fresh")

        backend = FakeBackend(on_export=record_export)
        target = DockerTarget("warden/test", extra_tags=("latest", "ci-scan"))

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(target, client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.cached is False
        assert result.digest == "sha256:fresh"
        # Aliases never change the content-hashed primary reference.
        assert result.tag == spec.tag("warden/test", client=None)
        assert client.images.tag_calls == [
            ("warden/test", "latest"),
            ("warden/test", "ci-scan"),
        ]
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "extra_tags", None) == [
            "warden/test:latest",
            "warden/test:ci-scan",
        ]
        assert log_records(caplog, "containerspec.build.cache_hit") == []

    @pytest.mark.asyncio
    async def test_cache_hit_moves_a_stale_alias_without_rebuilding(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(
            local_images={tag: "sha256:cached", "warden/test:latest": "sha256:stale"},
            local_image_labels={tag: {SPEC_LABEL: spec._canonical_json(client=None)}},
        )
        backend = FakeBackend()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                DockerTarget("warden/test", extra_tags=("latest",)),
                client=client,
                backend=backend,
            )

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.digest == "sha256:cached"
        assert backend.calls == []
        assert client.images.get_calls == [tag]
        assert client.images.tag_calls == [("warden/test", "latest")]
        assert client.images.local_images["warden/test:latest"] == "sha256:cached"
        (hit,) = log_records(caplog, "containerspec.build.cache_hit")
        assert getattr(hit, "extra_tags", None) == ["warden/test:latest"]

    @pytest.mark.asyncio
    async def test_cache_hit_tags_the_validated_image_when_primary_tag_moves_concurrently(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(
            local_images={tag: "sha256:validated"},
            local_image_labels={tag: {}},
        )
        real_get = client.images.get

        def get_and_retag(ref: str) -> FakeDockerImage:
            image = real_get(ref)
            # Simulate a concurrent build retagging the primary ref to an unvalidated
            # image carrying the self spec label that attach_spec_label=False rejects.
            client.images.local_images[tag] = "sha256:newcomer"
            client.images.local_image_labels[tag] = {SPEC_LABEL: spec._canonical_json(client=None)}
            return image

        client.images.get = get_and_retag  # type: ignore[method-assign]  # simulate concurrent retag
        backend = FakeBackend()

        result = await spec.build(
            DockerTarget("warden/test", extra_tags=("latest",), attach_spec_label=False),
            client=client,
            backend=backend,
        )

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.digest == "sha256:validated"
        assert backend.calls == []
        assert client.images.get_calls == [tag]
        assert client.images.tag_calls == [("warden/test", "latest")]
        assert client.images.local_images["warden/test:latest"] == "sha256:validated"

    @pytest.mark.asyncio
    async def test_cache_hit_subclass_lookup_fails_closed_if_primary_tag_changed(
        self,
    ) -> None:
        class CustomLookupDockerTarget(DockerTarget):
            def lookup_cache(self, *, hash: str, client: Any | None) -> BuiltImage | None:
                hit = super().lookup_cache(hash=hash, client=client)
                if hit is not None and isinstance(client, FakeDockerClient):
                    client.images.local_images[hit.tag] = "sha256:newcomer"
                return hit

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(
            local_images={tag: "sha256:validated"},
            local_image_labels={tag: {SPEC_LABEL: spec._canonical_json(client=None)}},
        )

        with pytest.raises(BuildError, match="changed after cache validation"):
            await spec.build(
                CustomLookupDockerTarget("warden/test", extra_tags=("latest",)),
                client=client,
                backend=FakeBackend(),
            )

        assert client.images.tag_calls == []
        assert "warden/test:latest" not in client.images.local_images

    @pytest.mark.asyncio
    async def test_fresh_export_alias_failure_does_not_save_a_failed_dockerfile(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        cause = RuntimeError("daemon refused")
        client = FakeDockerClient(tag_error=cause)

        async def record_export(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:fresh")

        backend = FakeBackend(on_export=record_export)

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="warden/test:latest") as exc_info,
        ):
            await spec.build(
                DockerTarget("warden/test", extra_tags=("latest",)),
                client=client,
                backend=backend,
            )

        assert exc_info.value.dockerfile_path is None
        assert "Failed Dockerfile saved" not in str(exc_info.value)
        assert isinstance(exc_info.value.__cause__, BuildError)
        assert exc_info.value.__cause__.__cause__ is cause
        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert not hasattr(failed, "dockerfile")
        assert log_records(caplog, "containerspec.build.complete") == []

    @pytest.mark.asyncio
    async def test_cache_hit_skips_an_alias_already_pointing_at_the_image(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(
            local_images={tag: "sha256:cached", "warden/test:latest": "sha256:cached"},
            local_image_labels={tag: {SPEC_LABEL: spec._canonical_json(client=None)}},
        )

        result = await spec.build(
            DockerTarget("warden/test", extra_tags=("latest",)),
            client=client,
            backend=FakeBackend(),
        )

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert client.images.tag_calls == []

    @pytest.mark.asyncio
    async def test_cache_hit_without_extra_tags_keeps_the_default_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = docker_cache_hit_client(spec)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(DockerTarget("warden/test"), client=client, backend=FakeBackend())

        # A single cache probe, with no alias reads or writes.
        assert client.images.get_calls == [tag]
        assert client.images.tag_calls == []
        (hit,) = log_records(caplog, "containerspec.build.cache_hit")
        assert not hasattr(hit, "extra_tags")

    @pytest.mark.asyncio
    async def test_cache_hit_with_only_a_primary_alias_keeps_ordinary_cache_behaviour(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        client = docker_cache_hit_client(spec)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                DockerTarget("warden/test", extra_tags=(f"sha-{hash_16}",)),
                client=client,
                backend=FakeBackend(),
            )

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert client.images.get_calls == [result.tag]
        assert client.images.tag_calls == []
        (hit,) = log_records(caplog, "containerspec.build.cache_hit")
        assert not hasattr(hit, "extra_tags")

    @pytest.mark.asyncio
    async def test_cache_hit_alias_failure_fails_the_build(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        cause = RuntimeError("daemon refused")
        client = FakeDockerClient(
            local_images={tag: "sha256:cached"},
            local_image_labels={tag: {SPEC_LABEL: spec._canonical_json(client=None)}},
            tag_error=cause,
        )
        backend = FakeBackend()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="warden/test:latest") as exc_info,
        ):
            await spec.build(
                DockerTarget("warden/test", extra_tags=("latest",)),
                client=client,
                backend=backend,
            )

        assert exc_info.value.__cause__ is cause
        assert backend.calls == []
        assert log_records(caplog, "containerspec.build.cache_hit") == []
        assert log_records(caplog, "containerspec.build.complete") == []
        assert len(log_records(caplog, "containerspec.build.failed")) == 1

    @pytest.mark.asyncio
    async def test_explicit_tag_still_applies_extra_aliases(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        async def record_export(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:fresh")

        backend = FakeBackend(on_export=record_export)

        result = await spec.build(
            DockerTarget("warden/test", tag="dev", extra_tags=("latest",)),
            client=client,
            backend=backend,
        )

        assert isinstance(result, BuiltImage)
        assert result.tag == "warden/test:dev"
        assert result.cached is False
        assert client.images.get_calls == ["warden/test:dev"]
        assert client.images.tag_calls == [("warden/test", "latest")]


class TestBuildStagedContextHandoff:
    @pytest.mark.asyncio
    async def test_staged_copy_build_renders_the_requested_syntax(self, tmp_path: Path) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = FakeDockerClient()
        backend = FakeBackend()
        syntax = "docker/dockerfile:1.10"

        result = await spec.build("warden/test", client=client, backend=backend, syntax=syntax)

        assert backend.calls[0]["dockerfile"].startswith(f"# syntax={syntax}\n")
        assert result.tag == spec.tag("warden/test", client=client, syntax=syntax)

    @pytest.mark.parametrize(
        "content_hash", [None, "sha256:abc123"], ids=["auto-hashed", "explicit-hash"]
    )
    @pytest.mark.asyncio
    async def test_backend_receives_rewritten_dockerfile_for_copy_layers(
        self, tmp_path: Path, content_hash: str | None
    ) -> None:
        """Backends must get the context-rewritten Dockerfile, not the original.

        The staged context contains copied sources under ``ctx_*`` names; a
        Dockerfile still COPYing the original paths cannot build from it. An
        explicit ``content_hash=`` skips hashing but not staging.
        """
        src_file = tmp_path / "app.py"
        src_file.write_text("print('hi')\n")
        client = FakeDockerClient()
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_file), "/app/app.py", content_hash=content_hash
        )
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        kwargs = backend.calls[0]
        assert kwargs["context_path"] != "."
        assert f"COPY {src_file}" not in kwargs["dockerfile"]
        assert "COPY ctx_" in kwargs["dockerfile"]

    @pytest.mark.asyncio
    async def test_source_root_mode_change_passes_staged_hash_verification(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "tree"
        source.mkdir()
        (source / "app.py").write_text("print('hi')\n")
        source.chmod(0o755)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(source), "/app")
        backend = FakeBackend()
        source.chmod(0o700)

        await spec.build("warden/test", client=FakeDockerClient(), backend=backend)

        assert len(backend.calls) == 1
        assert "COPY ctx_" in backend.calls[0]["dockerfile"]

    @pytest.mark.asyncio
    async def test_missing_explicit_hash_source_fails_before_backend(self, tmp_path: Path) -> None:
        """A source that is not on disk cannot be staged, so build() fails loudly."""
        client = FakeDockerClient()
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tmp_path / "artifact.tar"), "/app/artifact.tar", content_hash="sha256:abc123"
        )
        backend = FakeBackend()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            await spec.build("warden/test", client=client, backend=backend)

        assert backend.calls == []

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    @pytest.mark.asyncio
    async def test_uv_sync_no_cache_conflict_fails_before_cache_or_backend(
        self, buildkit: bool
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).uv_sync(
            no_cache=True, mounts=[CacheMount("/root/.cache/uv")]
        )
        client = FakeDockerClient()
        backend = FakeBackend(supports_buildkit=buildkit)

        with pytest.raises(SpecValidationError, match=r"uv_sync\(no_cache=True\).*CacheMount"):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.get_calls == []
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_a_disk_free_spec_stages_local_sources_without_a_drift_check(
        self, tmp_path: Path
    ) -> None:
        """The policy skips construction-time hashing, never build-time staging."""
        source = tmp_path / "app.py"
        source.write_text("print('v1')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, hash_copies=False).copy(
            str(source), "/app/app.py"
        )
        client = FakeDockerClient()
        backend = FakeBackend()
        source.write_text("print('v2')\n")

        result = await spec.build("warden/test", client=client, backend=backend)

        assert result.tag == spec.tag("warden/test", client=client)
        assert "COPY ctx_" in backend.calls[0]["dockerfile"]

    @pytest.mark.asyncio
    async def test_a_disk_free_spec_still_fails_when_a_local_source_is_missing(
        self, tmp_path: Path
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, hash_copies=False).copy(
            str(tmp_path / "artifact.tar"), "/app/artifact.tar"
        )
        backend = FakeBackend()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            await spec.build("warden/test", client=FakeDockerClient(), backend=backend)

        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_a_disk_free_warm_cache_hit_does_not_read_the_source(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "app.py"
        source.write_text("print('v1')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, hash_copies=False).copy(
            str(source), "/app/app.py"
        )
        client = docker_cache_hit_client(spec, image_id="sha256:cached")
        backend = FakeBackend()
        source.unlink()

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.digest == "sha256:cached"
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_buildkit_build_stages_a_bind_source_and_renders_it(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )
        client = FakeDockerClient()
        backend = FakeBackend(supports_buildkit=True)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        dockerfile = backend.calls[0]["dockerfile"]
        assert "--mount=type=bind,source=ctx_" in dockerfile
        assert str(lock) not in dockerfile
        comment = next(
            line for line in dockerfile.splitlines() if line.startswith("# run_commands")
        )
        assert 'mounts=[BindMount(target="/app/uv.lock", source="ctx_' in comment


class TestBuildCopyCacheKey:
    @pytest.mark.asyncio
    async def test_relocated_copy_sources_hit_the_same_image_cache(self, tmp_path: Path) -> None:
        """A fresh scratch parent per run must still be a cache hit, not a rebuild."""
        specs = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            (run / "app.py").write_text("print('hi')\n")
            specs.append(
                ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
                    str(run / "app.py"), "/app/app.py"
                )
            )
        client = FakeDockerClient()

        async def record_built_image(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:built-image")

        backend = FakeBackend(on_export=record_built_image)

        first = await specs[0].build("warden/test", client=client, backend=backend)
        second = await specs[1].build("warden/test", client=client, backend=backend)

        assert second.tag == first.tag
        assert len(client.images.get_calls) == 3
        assert len(backend.calls) == 1


class TestBuildCopyParents:
    @pytest.mark.asyncio
    async def test_custom_buildkit_backend_stages_and_renders_parent_preserving_copies(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        (repo / "packages" / "a").mkdir(parents=True)
        (repo / "packages" / "b").mkdir()
        (repo / "packages" / "a" / "pyproject.toml").write_text("name = 'a'\n")
        (repo / "packages" / "b" / "pyproject.toml").write_text("name = 'b'\n")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo).copy(
            ["packages/a/pyproject.toml", "packages/b/pyproject.toml"],
            "/app/",
            parents=True,
        )
        staged_manifests: dict[str, str] = {}

        async def inspect_staged_context(**kwargs: object) -> None:
            context = Path(str(kwargs["context_path"]))
            for name in ("a", "b"):
                staged_manifests[name] = (
                    context / "packages" / name / "pyproject.toml"
                ).read_text()

        client = FakeDockerClient()
        backend = FakeBackend(on_export=inspect_staged_context)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == spec.tag("warden/test", client=client)
        assert backend.calls[0]["dockerfile"].startswith("# syntax=docker/dockerfile:1.20\n")
        assert (
            "COPY --parents packages/a/pyproject.toml packages/b/pyproject.toml /app/"
            in backend.calls[0]["dockerfile"]
        )
        assert staged_manifests == {"a": "name = 'a'\n", "b": "name = 'b'\n"}

    @pytest.mark.asyncio
    async def test_glob_expanded_sources_stage_and_verify_like_enumerated_literals(
        self, tmp_path: Path
    ) -> None:
        """Expansion happens before hashing, so build-time re-verification agrees with it."""
        repo = tmp_path / "repo"
        for name in ("a", "b"):
            package = repo / "packages" / name
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text(f"name = '{name}'\n")
        base = ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo)
        globbed = base.copy("packages/*/pyproject.toml", "/app/", parents=True)
        enumerated = base.copy(
            ("packages/a/pyproject.toml", "packages/b/pyproject.toml"), "/app/", parents=True
        )
        staged_manifests: dict[str, str] = {}

        async def inspect_staged_context(**kwargs: object) -> None:
            context = Path(str(kwargs["context_path"]))
            for name in ("a", "b"):
                staged_manifests[name] = (
                    context / "packages" / name / "pyproject.toml"
                ).read_text()

        client = FakeDockerClient()
        backend = FakeBackend(on_export=inspect_staged_context)

        result = await globbed.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == enumerated.tag("warden/test", client=client)
        assert (
            "COPY --parents packages/a/pyproject.toml packages/b/pyproject.toml /app/"
            in backend.calls[0]["dockerfile"]
        )
        assert staged_manifests == {"a": "name = 'a'\n", "b": "name = 'b'\n"}

    @pytest.mark.asyncio
    async def test_warm_cache_hit_skips_glob_revalidation_and_staging(self, tmp_path: Path) -> None:
        """Warm cache hits return the cached artifact without revalidating or staging globs."""
        repo = tmp_path / "repo"
        for name in ("a", "b"):
            package = repo / "packages" / name
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text(f"name = '{name}'\n")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo).copy(
            "packages/*/pyproject.toml", "/app/", parents=True
        )
        client = docker_cache_hit_client(spec, image_id="sha256:cached")
        backend = FakeBackend()

        (repo / "packages" / "c").mkdir()
        (repo / "packages" / "c" / "pyproject.toml").write_text("name = 'c'\n")

        with patch.object(
            ImageSpec,
            "_prepare_build_context",
            autospec=True,
            side_effect=AssertionError("staging must not run"),
        ):
            result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.tag == spec.tag("warden/test", client=client)
        assert result.digest == "sha256:cached"
        assert backend.calls == []


class TestBuildContextCleanup:
    @pytest.mark.asyncio
    async def test_removes_read_only_staged_tree(self, tmp_path: Path) -> None:
        """Staging copies the source's mode bits, so a read-only tree lands read-only.

        A plain rmtree cannot empty that, which would leak a full copy of the
        user's sources.
        """
        src_dir = tmp_path / "assets"
        nested = src_dir / "nested"
        nested.mkdir(parents=True)
        (nested / "weights.bin").write_bytes(b"data")
        os.chmod(nested / "weights.bin", 0o444)
        # Fixture inside pytest's per-test tmp dir; no mode here is group- or world-writable.
        os.chmod(nested, 0o555)  # noqa: S103
        os.chmod(src_dir, 0o555)  # noqa: S103
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_dir), "/app/assets"
        )
        client = FakeDockerClient()
        backend = FakeBackend()

        try:
            await spec.build("warden/test", client=client, backend=backend)
        finally:
            os.chmod(nested / "weights.bin", 0o644)
            os.chmod(nested, 0o755)  # noqa: S103
            os.chmod(src_dir, 0o755)  # noqa: S103

        staged = Path(backend.calls[0]["context_path"])
        # Path(".") always exists, so this also proves a context was staged.
        assert not _path_exists(staged)

    @pytest.mark.asyncio
    async def test_removing_a_read_only_tree_leaves_symlink_targets_untouched(
        self, tmp_path: Path
    ) -> None:
        """A read-only staged tree containing a symlink is removed without touching sources."""
        src_dir = tmp_path / "assets"
        src_dir.mkdir()
        payload = src_dir / "payload.bin"
        payload.write_bytes(b"data")
        os.chmod(payload, 0o640)
        os.symlink("payload.bin", src_dir / "link.bin")
        os.chmod(src_dir, 0o555)  # noqa: S103
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src_dir), "/app/assets"
        )
        client = FakeDockerClient()
        backend = FakeBackend()

        try:
            await spec.build("warden/test", client=client, backend=backend)
        finally:
            os.chmod(src_dir, 0o755)  # noqa: S103

        staged = Path(backend.calls[0]["context_path"])
        assert not _path_exists(staged)
        # chmod follows symlinks; cleanup must never reach the user's own files.
        assert stat.S_IMODE(payload.stat().st_mode) == 0o640

    def test_cleanup_never_changes_the_context_parent_permissions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec._staging import remove_tree

        context = tmp_path / "containerspec-context-test"
        context.mkdir()
        (context / "payload").write_bytes(b"data")
        original_mode = stat.S_IMODE(tmp_path.stat().st_mode)
        real_rmdir = os.rmdir
        real_chmod = os.chmod
        chmod_paths: list[Path] = []

        def deny_context_root(path: str, *, dir_fd: int | None = None) -> None:
            if Path(path) == context:
                raise PermissionError("denied")
            real_rmdir(path, dir_fd=dir_fd)

        def track_chmod(path: str, mode: int) -> None:
            chmod_paths.append(Path(path))
            real_chmod(path, mode)

        monkeypatch.setattr("containerspec._staging.os.rmdir", deny_context_root)
        monkeypatch.setattr("containerspec._staging.os.chmod", track_chmod)
        try:
            remove_tree(str(context))
            assert tmp_path not in chmod_paths
            assert stat.S_IMODE(tmp_path.stat().st_mode) == original_mode
        finally:
            real_chmod(tmp_path, original_mode)

    @pytest.mark.asyncio
    async def test_reports_failed_cleanup_without_claiming_success(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = FakeDockerClient()
        backend = FakeBackend()
        # A volume that refuses removal (e.g. an immutable or exhausted mount)
        # cannot be repaired by chmod, so the failure has to be reported.
        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("containerspec._staging.shutil.rmtree", side_effect=PermissionError("denied")),
        ):
            await spec.build("warden/test", client=client, backend=backend)

        staged = Path(backend.calls[0]["context_path"])
        try:
            (failure,) = log_records(caplog, "containerspec.context.cleanup_failed")
            assert getattr(failure, "path", None) == str(staged)
            assert "denied" in getattr(failure, "error", "")
            assert not log_records(caplog, "containerspec.context.cleaned")
        finally:
            cleanup_build_context(str(staged))


class TestZeroCopyBuildContext:
    """A spec without ``Copy`` layers still gets an isolated, disposable context."""

    @pytest.mark.asyncio
    async def test_stages_an_empty_temp_context_and_removes_it_after_success(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        observed: dict[str, object] = {}

        def snapshot(context: str) -> tuple[bool, list[str]]:
            return os.path.isdir(context), os.listdir(context)

        async def inspect(**kwargs: object) -> None:
            context = str(kwargs["context_path"])
            observed["is_dir"], observed["entries"] = await asyncio.to_thread(snapshot, context)

        backend = FakeBackend(on_export=inspect)
        await spec.build("warden/test", client=FakeDockerClient(), backend=backend)

        kwargs = backend.calls[0]
        staged = Path(kwargs["context_path"])
        assert staged != Path(".")
        assert staged.name.startswith("containerspec-context-")
        assert observed == {"is_dir": True, "entries": []}
        assert kwargs["dockerfile"] == spec.to_dockerfile(buildkit=True)
        assert not _path_exists(staged)

    @pytest.mark.asyncio
    async def test_removes_the_temp_context_after_an_export_failure(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        backend = FakeBackend(error=BuildError("build failed"))

        with pytest.raises(BuildError, match="build failed"):
            await spec.build("warden/test", client=FakeDockerClient(), backend=backend)

        staged = Path(backend.calls[0]["context_path"])
        assert staged != Path(".")
        assert not _path_exists(staged)

    @pytest.mark.asyncio
    async def test_removes_the_temp_context_after_export_cancellation(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        export_started = asyncio.Event()

        async def hold(**kwargs: object) -> None:
            export_started.set()
            await asyncio.Event().wait()

        backend = FakeBackend(on_export=hold)
        task = asyncio.create_task(
            spec.build("warden/test", client=FakeDockerClient(), backend=backend)
        )
        await export_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        staged = Path(backend.calls[0]["context_path"])
        assert staged != Path(".")
        assert not _path_exists(staged)


class TestBuildContextDockerfileEmbedding:
    """Only a backend that reads the Dockerfile from the context gets it embedded.

    The classic builder resolves the Dockerfile inside the uploaded context, so a
    context-root ``COPY .`` must fall back to a synthetic path. BuildKit and
    Buildah hand the staged Dockerfile to the builder themselves, so the context
    root stays free and ``COPY .`` keeps its repository path.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("backend_name", "embedded"),
        [
            pytest.param("docker", True, id="classic-docker"),
            pytest.param("custom", True, id="custom-backend"),
            pytest.param("buildkit", False, id="buildkit"),
            pytest.param("buildah", False, id="buildah"),
        ],
    )
    async def test_sets_the_embed_flag_for_each_backend_kind(
        self, tmp_path: Path, backend_name: str, embedded: bool
    ) -> None:
        root = tmp_path / "repo"
        root.mkdir()
        (root / "app.py").write_text("print('hi')\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ".", "/app"
        )
        observed: list[tuple[bool, str]] = []

        async def record_export(*_args: Any, **kwargs: Any) -> None:
            context_path = Path(str(kwargs["context_path"]))
            observed.append(
                (
                    (context_path / "Dockerfile").is_file(),
                    str(kwargs["dockerfile"]),
                )
            )
            output_path = kwargs.get("output_path")
            if output_path is not None:
                await asyncio.to_thread(Path(str(output_path)).write_bytes, OCI_ARCHIVE_BYTES)

        client = FakeDockerClient()
        match backend_name:
            case "custom":
                await spec.build(
                    "warden/test", client=client, backend=FakeBackend(on_export=record_export)
                )
            case "docker":
                with patch.object(
                    DockerBackend, "solve_and_export", autospec=True, side_effect=record_export
                ):
                    await spec.build(
                        "warden/test", client=client, backend=DockerBackend(client=client)
                    )
            case "buildkit":
                with patch.object(
                    BuildKitBackend, "solve_and_export", autospec=True, side_effect=record_export
                ):
                    await spec.build("warden/test", client=client, backend=BuildKitBackend())
            case _:
                with (
                    patch.object(
                        BuildahBackend, "solve_and_export", autospec=True, side_effect=record_export
                    ),
                    patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
                ):
                    await spec.build(
                        OciTarget(path=str(tmp_path / "image.tar")),
                        client=None,
                        backend=BuildahBackend(),
                    )

        ((context_has_dockerfile, dockerfile),) = observed
        assert context_has_dockerfile is embedded
        if embedded:
            # The Dockerfile occupies the context root, so ``COPY .`` falls back.
            assert "COPY ctx_" in dockerfile
        else:
            assert "COPY . /app" in dockerfile

    @pytest.mark.asyncio
    async def test_the_embedding_switch_is_not_a_public_flag(self) -> None:
        """Automatic staging stays internal: no public build surface accepts its switch."""
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        # Each call is a deliberate type error: the switch must stay internal.
        with pytest.raises(TypeError):
            await spec.build(
                "warden/test",
                client=None,
                embed_dockerfile=False,  # pyright: ignore[reportCallIssue]
            )
        with pytest.raises(TypeError):
            BuildKitBackend(embed_dockerfile=False)  # pyright: ignore[reportCallIssue]
        with pytest.raises(TypeError):
            DockerTarget(
                name="warden/test",
                embed_dockerfile=False,  # pyright: ignore[reportCallIssue]
            )
        with pytest.raises(TypeError):
            RegistryTarget(
                name="warden/test",
                embed_dockerfile=False,  # pyright: ignore[reportCallIssue]
            )


class TestBuildStagingCancellation:
    @pytest.mark.asyncio
    async def test_cancelling_mid_staging_leaves_no_context_directory(self, tmp_path: Path) -> None:
        """A worker thread cannot be interrupted, so it must clean up after itself."""
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = FakeDockerClient()
        backend = FakeBackend()

        from containerspec._staging import remove_tree

        real_prepare = ImageSpec._prepare_build_context
        staged_dirs: list[str] = []
        staged = threading.Event()
        released = threading.Event()

        def gated_prepare(*args: Any, **kwargs: Any) -> tuple[str, str]:
            context_dir, rewritten = real_prepare(*args, **kwargs)
            staged_dirs.append(context_dir)
            staged.set()
            assert released.wait(timeout=5)
            return context_dir, rewritten

        removals: list[str] = []
        removed = threading.Event()

        def tracking_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            removals.append(path)
            try:
                remove_tree(path, event_prefix=event_prefix)
            finally:
                removed.set()

        with (
            patch.object(
                ImageSpec, "_prepare_build_context", autospec=True, side_effect=gated_prepare
            ),
            patch("containerspec._staging.remove_tree", autospec=True, side_effect=tracking_remove),
        ):
            task = asyncio.create_task(spec.build("warden/test", client=client, backend=backend))
            assert await asyncio.to_thread(staged.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            released.set()
            assert await asyncio.to_thread(removed.wait, 5)

        (staged_dir,) = staged_dirs
        assert removals == [staged_dir]
        assert not _path_exists(staged_dir)
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_staging_failure_after_cancellation_is_logged(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A staging worker that raises after caller cancellation must log its failure."""
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )

        loop = asyncio.get_running_loop()
        started = threading.Event()
        release = threading.Event()
        worker_done = threading.Event()
        failure_logged = asyncio.Event()

        def failing_prepare(*_args: Any, **_kwargs: Any) -> tuple[str, str]:
            try:
                started.set()
                assert release.wait(timeout=5)
                raise ValueError("copy() source '/tmp/app.py' changed after spec construction")
            finally:
                worker_done.set()

        class _FailureObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    loop.call_soon_threadsafe(failure_logged.set)

        observer = _FailureObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch.object(
                    ImageSpec, "_prepare_build_context", autospec=True, side_effect=failing_prepare
                ),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())
                )
                assert await asyncio.to_thread(started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                release.set()
                assert await asyncio.to_thread(worker_done.wait, 5)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(failure_logged.wait(), timeout=1.0)
        finally:
            release.set()
            cs_logger.removeHandler(observer)

        (failure,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(failure, "operation", None) == "stage_build_context"
        assert "changed after spec construction" in getattr(failure, "error", "")

    @pytest.mark.asyncio
    async def test_cancelling_export_removes_the_handed_off_context(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Once staging hands over ownership, build() still cleans up before logging cancel."""
        from containerspec._staging import remove_tree_async as real_remove_tree_async

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = FakeDockerClient()
        export_started = asyncio.Event()
        events: list[str] = []

        async def export(**kwargs: object) -> None:
            export_started.set()
            await asyncio.Event().wait()

        async def tracking_remove(
            path: str, *, event_prefix: str = "containerspec.context"
        ) -> None:
            await real_remove_tree_async(path, event_prefix=event_prefix)
            events.append("cleanup_done")

        class _EventRecorder(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.cancelled":
                    events.append("cancelled_logged")

        recorder = _EventRecorder()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(recorder)
        backend = FakeBackend(on_export=export)
        try:
            with (
                caplog.at_level(logging.INFO, logger="containerspec"),
                patch(
                    "containerspec._build.remove_tree_async",
                    autospec=True,
                    side_effect=tracking_remove,
                ),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=client, backend=backend)
                )
                await asyncio.wait_for(export_started.wait(), timeout=5)
                staged = Path(backend.calls[0]["context_path"])

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
        finally:
            cs_logger.removeHandler(recorder)

        assert not _path_exists(staged)
        assert events == ["cleanup_done", "cancelled_logged"]
        (cancelled_log,) = log_records(caplog, "containerspec.build.cancelled")
        assert getattr(cancelled_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(cancelled_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(cancelled_log, "target", None) == "DockerTarget"
        assert not log_records(caplog, "containerspec.build.complete")

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_after_failure_does_not_log_build_cancelled(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._staging import remove_tree

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        client = FakeDockerClient()
        backend = FakeBackend(error=BuildError("boom"))

        cleanup_started = threading.Event()
        release_cleanup = threading.Event()

        def gated_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            cleanup_started.set()
            assert release_cleanup.wait(timeout=5)
            remove_tree(path, event_prefix=event_prefix)

        try:
            with (
                caplog.at_level(logging.INFO, logger="containerspec"),
                patch(
                    "containerspec._staging.remove_tree", autospec=True, side_effect=gated_remove
                ),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=client, backend=backend)
                )
                assert await asyncio.to_thread(cleanup_started.wait, 5)
                task.cancel()
                await asyncio.sleep(0)
                release_cleanup.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

            assert len(log_records(caplog, "containerspec.build.failed")) == 1
            assert not log_records(caplog, "containerspec.build.cancelled")
        finally:
            release_cleanup.set()

    @pytest.mark.asyncio
    async def test_cancelling_docker_py_build_keeps_context_until_worker_exits(
        self, tmp_path: Path
    ) -> None:
        """docker-py runs on an uninterruptible worker thread that reads the staged context.

        Cancelling ``build()`` must surface ``CancelledError`` promptly while keeping
        the staged directory intact until that worker finishes and cleans it up.
        """
        from containerspec._staging import remove_tree

        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )

        worker_started = threading.Event()
        release_worker = threading.Event()
        worker_done = threading.Event()
        cleanup_done = threading.Event()
        context_seen: list[Path] = []
        worker_error: list[BaseException] = []
        files_read: list[str] = []

        def fake_build(**kwargs: object) -> tuple[FakeDockerImage, list[object]]:
            context = Path(str(kwargs["path"]))
            context_seen.append(context)
            worker_started.set()
            try:
                assert release_worker.wait(timeout=5), "test did not release docker-py worker"
                for entry in sorted(p for p in context.rglob("*") if p.is_file()):
                    entry.read_bytes()
                    files_read.append(entry.name)
            except BaseException as exc:
                worker_error.append(exc)
            finally:
                worker_done.set()
            return FakeDockerImage(), []

        def tracking_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                remove_tree(path, event_prefix=event_prefix)
            finally:
                cleanup_done.set()

        client = FakeDockerClient(on_build=fake_build)
        backend = DockerBackend(client=client)

        with patch(
            "containerspec._staging.remove_tree", autospec=True, side_effect=tracking_remove
        ):
            task = asyncio.create_task(spec.build("warden/test", client=client, backend=backend))
            assert await asyncio.to_thread(worker_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

            (context,) = context_seen
            try:
                assert not worker_done.is_set()
                assert context.exists()
            finally:
                release_worker.set()

            assert await asyncio.to_thread(worker_done.wait, 5)
            assert await asyncio.to_thread(cleanup_done.wait, 5)

        assert worker_error == []
        assert "Dockerfile" in files_read
        assert "app.py" in files_read
        assert not context.exists()
        assert client.closed is False


class TestBuildRootfsTarget:
    @pytest.mark.asyncio
    async def test_dispatches_to_backend_with_local_output(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        assert len(backend.calls) == 1
        kwargs = backend.calls[0]
        assert kwargs["output_type"] == "local"
        assert kwargs["output_path"] is not None
        assert kwargs["labels"] == {"containerspec.image_spec": spec._canonical_json(client=None)}
        staged_dir = Path(kwargs["context_path"])
        # A zero-Copy build still gets an isolated, empty context instead of the host
        # working directory, and build() removes it once the export finishes.
        assert not _path_exists(staged_dir)
        assert staged_dir.name.startswith("containerspec-context-")
        assert kwargs["pull"] is True
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        assert isinstance(result, FirecrackerRootfs)
        assert result.path == str(rootfs_path)
        assert result.hash == hash_16
        assert result.size_mb == 64

    @pytest.mark.asyncio
    async def test_rootfs_with_copy_passes_staged_context_and_rewritten_dockerfile(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "init.sh"
        src.write_text("#!/bin/sh\necho boot\n")
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            str(src), "/etc/init.sh"
        )
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        assert isinstance(result, FirecrackerRootfs)
        kwargs = backend.calls[0]
        assert kwargs["context_path"] != "."
        assert f"COPY {src}" not in kwargs["dockerfile"]
        assert "COPY ctx_" in kwargs["dockerfile"]
        assert "/etc/init.sh" in kwargs["dockerfile"]

    @pytest.mark.asyncio
    async def test_cache_hit_skips_backend(self, tmp_path: Path) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(b"fake ext4")
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        write_artifact_sidecar(
            tmp_path / "rootfs.ext4.containerspec.json",
            artifact_path=rootfs_path,
            hash_16=hash_16,
            spec_json=spec._canonical_json(client=None),
            target_params={"size_mb": 64, "converter": "mke2fs"},
        )
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            result = await spec.build(target, client=None, backend=backend)

        assert backend.calls == []
        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == hash_16
        assert result.path == str(rootfs_path)


class TestBuildOciTarget:
    @pytest.mark.asyncio
    async def test_dispatches_to_backend_with_oci_output(self, tmp_path: Path) -> None:
        oci_path = tmp_path / "tar.tar"
        target = OciTarget(path=str(oci_path))
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        hash_16 = spec.content_hash(client=None)[:16]
        backend = FakeBackend(on_export=write_oci_archive)

        result = await spec.build(target, client=None, backend=backend)

        assert len(backend.calls) == 1
        kwargs = backend.calls[0]
        assert kwargs["output_type"] == "oci"
        assert Path(kwargs["output_path"]).parent.parent == oci_path.parent
        assert "containerspec.image_spec" in kwargs["labels"]
        assert kwargs["pull"] is True
        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert (tmp_path / "tar.tar.containerspec.json").is_file()
        assert isinstance(result, OciArtifact)
        assert result.path == str(oci_path)
        assert result.hash == hash_16


class TestResolvedDigestsDockerfile:
    @pytest.mark.asyncio
    async def test_pins_from_with_digest_when_pin_digest_true(self) -> None:
        base_digest = _sha256_digest("ab")
        client = FakeDockerClient(registry_digests={"base": base_digest})
        spec = ImageSpec.from_registry("base", pin_digest=True).uv_pip_install("vllm")
        digests = await spec.resolve_digests(client=client)
        df = spec.to_dockerfile(resolved_digests=digests)
        assert f"FROM base@{base_digest}" in df

    @pytest.mark.asyncio
    async def test_no_digest_pin_when_pin_digest_false(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        digests = await spec.resolve_digests(client=FakeDockerClient())
        assert digests == {}
        df = spec.to_dockerfile(resolved_digests=digests)
        assert "FROM base\n" in df
        assert "@" not in df


class TestBuildClientAndBackendResolution:
    @pytest.mark.asyncio
    async def test_backend_detection_runs_before_the_internal_client_is_opened(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)
        base_digest = _sha256_digest("a1")
        fake_client = FakeDockerClient(registry_digests={"python:3.12": base_digest})
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = fake_client
        backend = FakeBackend()
        clients_open_during_detection: list[int] = []

        def detect(*, target: Any = None, client: Any = None) -> Any:
            clients_open_during_detection.append(fake_docker.from_env.call_count)
            return backend

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            patch(
                "containerspec._build.auto_detect_backend",
                autospec=True,
                side_effect=detect,
            ) as detect_mock,
        ):
            result = await spec.build("warden/test", client=None, backend=None)

        assert isinstance(result, BuiltImage)
        assert len(backend.calls) == 1
        # Detecting the backend is CLI-only work, so it happens before any daemon
        # connection exists; the conservative path opens one only afterwards.
        assert clients_open_during_detection == [0]
        assert detect_mock.call_args.kwargs["client"] is None
        assert isinstance(detect_mock.call_args.kwargs["target"], DockerTarget)
        fake_docker.from_env.assert_called_once_with()
        assert fake_client.images.registry_calls == ["python:3.12"]
        assert fake_client.closed is True

    @pytest.mark.asyncio
    async def test_backend_detection_receives_the_callers_client(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        backend = FakeBackend()

        with patch(
            "containerspec._build.auto_detect_backend",
            autospec=True,
            return_value=backend,
        ) as detect:
            await spec.build("warden/test", client=client, backend=None)

        assert detect.call_args.kwargs["client"] is client
        assert client.closed is False

    @pytest.mark.asyncio
    async def test_backend_detection_failure_after_cancellation_is_logged(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A backend-detection failure settling after cancellation must not be dropped."""
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        loop = asyncio.get_running_loop()
        started = threading.Event()
        release = threading.Event()
        worker_done = threading.Event()
        failure_logged = asyncio.Event()

        def failing_detect(*, target: Any = None, client: Any = None) -> Any:
            try:
                started.set()
                assert release.wait(timeout=5)
                raise BuildError(
                    "docker buildx version probe timed out after 30s; "
                    "pass backend=DockerBackend() to opt into the classic builder explicitly"
                )
            finally:
                worker_done.set()

        class _FailureObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    loop.call_soon_threadsafe(failure_logged.set)

        observer = _FailureObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with (
                caplog.at_level(logging.WARNING, logger="containerspec"),
                patch(
                    "containerspec._build.auto_detect_backend",
                    autospec=True,
                    side_effect=failing_detect,
                ),
            ):
                task = asyncio.create_task(
                    spec.build("warden/test", client=FakeDockerClient(), backend=None)
                )
                assert await asyncio.to_thread(started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                release.set()
                assert await asyncio.to_thread(worker_done.wait, 5)
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(failure_logged.wait(), timeout=1.0)
        finally:
            release.set()
            cs_logger.removeHandler(observer)

        (failure,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(failure, "operation", None) == "detect_backend"
        assert "docker buildx version probe timed out" in getattr(failure, "error", "")


class TestBuildDeferredDockerClient:
    """A built-in Docker target opens a daemon connection only for a daemon operation."""

    name = "warden/test"

    @staticmethod
    def _spec(
        digest_kind: str, *, multi_stage: bool = False
    ) -> tuple[ImageSpec, dict[str, str] | None]:
        """Return a spec whose digests are already pinned, supplied, or simply not pinned."""
        base_digest = _sha256_digest("a1")
        spec = ImageSpec.from_registry(
            f"python:3.12@{base_digest}" if digest_kind == "pinned-base" else "python:3.12",
            pin_digest=digest_kind != "unpinned",
        )
        if multi_stage:
            builder = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("builder")
            spec = spec.copy_from_stage(builder, "/app", "/app")
        resolved_digests = (
            {"python:3.12": base_digest} if digest_kind == "resolved-digests" else None
        )
        return spec, resolved_digests

    @staticmethod
    def _run_buildx_fake() -> Any:
        return patch(
            "containerspec.backends.asyncio.create_subprocess_exec",
            side_effect=lambda *_args, **_kwargs: make_proc(),
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("digest_kind", ["pinned-base", "resolved-digests", "unpinned"])
    @pytest.mark.parametrize(
        "bypass_kind",
        [
            "explicit-tag",
            "overlapping-alias",
            "dynamic-overlapping-alias",
            "no-cache",
            "no-cache-filter",
        ],
    )
    async def test_client_free_builds_succeed_without_importing_docker(
        self, digest_kind: str, bypass_kind: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """No digest resolution, a bypassed cache, and no effective aliases need no ``docker``."""
        multi_stage = bypass_kind == "no-cache-filter"
        spec, resolved_digests = self._spec(digest_kind, multi_stage=multi_stage)
        if bypass_kind == "explicit-tag":
            target = DockerTarget(self.name, tag="dev")
            build_kwargs: dict[str, Any] = {}
            expected_tag = f"{self.name}:dev"
        elif bypass_kind == "overlapping-alias":
            # An extra tag that spells the primary tag is not an effective alias.
            target = DockerTarget(self.name, tag="dev", extra_tags=("dev",))
            build_kwargs = {}
            expected_tag = f"{self.name}:dev"
        elif bypass_kind == "dynamic-overlapping-alias":
            expected_tag = spec.tag(self.name, resolved_digests=resolved_digests)
            target = DockerTarget(
                self.name,
                extra_tags=(expected_tag.rsplit(":", 1)[1],),
            )
            build_kwargs = {"no_cache": True}
        elif bypass_kind == "no-cache":
            target = DockerTarget(self.name)
            build_kwargs = {"no_cache": True}
            expected_tag = spec.tag(self.name, resolved_digests=resolved_digests)
        else:
            target = DockerTarget(self.name)
            build_kwargs = {"no_cache_filter": ("builder",)}
            expected_tag = spec.tag(self.name, resolved_digests=resolved_digests)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch.dict(sys.modules, {"docker": None}),
            self._run_buildx_fake() as execute,
        ):
            result = await spec.build(
                target,
                backend=BuildKitBackend(),
                resolved_digests=resolved_digests,
                **build_kwargs,
            )

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        assert result.digest is None
        assert result.cached is False
        # Pinning is disabled, already pinned, or completely supplied, so no warning is due.
        assert log_records(caplog, "containerspec.hash.pin_digest_skipped") == []
        # The exported image identity and ``--pull`` policy are the same ones a
        # client-backed build produces for these inputs.
        command = list(execute.call_args.args)
        expected_hash = spec.content_hash(resolved_digests=resolved_digests)[:16]
        labels = [
            command[index + 1] for index, argument in enumerate(command) if argument == "--label"
        ]
        (spec_label,) = [label for label in labels if label.startswith(f"{SPEC_LABEL}=")]
        assert hash_canonical_json(spec_label.split("=", 1)[1])[:16] == expected_hash
        # ``--pull`` follows the tag-only references the build still carries: an
        # unpinned base, or the tag-only builder stage of the multi-stage spec.
        assert ("--pull" in command) is (digest_kind == "unpinned" or multi_stage)

    @pytest.mark.asyncio
    async def test_auto_detected_buildkit_supports_a_client_free_build(self) -> None:
        spec, _ = self._spec("pinned-base")

        with (
            patch.dict(sys.modules, {"docker": None}),
            patch(
                "containerspec._build.auto_detect_backend",
                autospec=True,
                return_value=BuildKitBackend(),
            ) as detect,
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ) as open_client,
            self._run_buildx_fake(),
        ):
            result = await spec.build(DockerTarget(self.name, tag="dev"), backend=None)

        assert isinstance(result, BuiltImage)
        assert result.digest is None
        assert detect.call_args.kwargs["client"] is None
        open_client.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_incomplete_supplied_digests_fail_without_opening_a_client(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ) as open_client,
            self._run_buildx_fake(),
            pytest.raises(SpecValidationError, match="missing digest"),
        ):
            await spec.build(
                DockerTarget(self.name, tag="dev"),
                backend=BuildKitBackend(),
                resolved_digests={},
            )

        open_client.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unpinned_base_acquires_one_client_for_digest_resolution(self) -> None:
        spec = ImageSpec.from_registry("python:3.12")
        base_digest = _sha256_digest("a1")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(
            registry_digests={"python:3.12": base_digest},
            local_images={tag: "sha256:exported"},
        )

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            result = await spec.build(DockerTarget(self.name, tag="dev"), backend=BuildKitBackend())

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:exported"
        open_client.assert_awaited_once_with()
        assert client.images.registry_calls == ["python:3.12"]
        assert client.images.get_calls == [tag]
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_content_hashed_build_acquires_one_client_for_the_cache_lookup(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = docker_cache_hit_client(spec, name=self.name, image_id="sha256:cached")

        with patch("containerspec._build.open_docker_client", return_value=client) as open_client:
            result = await spec.build(DockerTarget(self.name), backend=BuildKitBackend())

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.digest == "sha256:cached"
        open_client.assert_awaited_once_with()
        assert client.images.get_calls == [spec.tag(self.name)]
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_explicit_tag_with_extra_aliases_acquires_one_client(self) -> None:
        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(local_images={tag: "sha256:exported"})

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            result = await spec.build(
                DockerTarget(self.name, tag="dev", extra_tags=("latest",)),
                backend=BuildKitBackend(),
            )

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:exported"
        open_client.assert_awaited_once_with()
        # The alias is the only daemon operation, so nothing resolves digests first.
        assert client.images.registry_calls == []
        assert client.images.tag_calls == [(self.name, "latest")]
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_docker_target_subclass_keeps_the_conservative_client(self) -> None:
        class CustomDockerTarget(DockerTarget):
            pass

        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(local_images={tag: "sha256:exported"})

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            await spec.build(CustomDockerTarget(self.name, tag="dev"), backend=BuildKitBackend())

        open_client.assert_awaited_once_with()
        assert client.images.get_calls == [tag]
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_custom_backend_keeps_the_conservative_client(self) -> None:
        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(local_images={tag: "sha256:exported"})

        with patch("containerspec._build.open_docker_client", return_value=client) as open_client:
            await spec.build(DockerTarget(self.name, tag="dev"), backend=FakeBackend())

        open_client.assert_awaited_once_with()
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_buildkit_backend_subclass_keeps_the_conservative_client(self) -> None:
        class CustomBuildKitBackend(BuildKitBackend):
            pass

        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(local_images={tag: "sha256:exported"})

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            result = await spec.build(
                DockerTarget(self.name, tag="dev"), backend=CustomBuildKitBackend()
            )

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:exported"
        open_client.assert_awaited_once_with()
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_client_acquired_for_extra_aliases_closes_after_a_tag_failure(self) -> None:
        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(
            local_images={tag: "sha256:exported"},
            tag_error=RuntimeError("daemon refused"),
        )

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
            pytest.raises(BuildError, match="Could not tag"),
        ):
            await spec.build(
                DockerTarget(self.name, tag="dev", extra_tags=("latest",)),
                backend=BuildKitBackend(),
            )

        open_client.assert_awaited_once_with()
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_client_acquired_for_digests_waits_for_a_cancelled_lookup_worker(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)
        client = FakeDockerClient()
        client_closed = _observe_client_close(client)
        lookup_started = threading.Event()
        release_lookup = threading.Event()
        lookup_finished = threading.Event()
        client_state_during_lookup: list[bool] = []

        def get_registry_data(ref: str) -> FakeRegistryData:
            lookup_started.set()
            try:
                assert release_lookup.wait(timeout=5)
                client_state_during_lookup.append(client.closed)
                return FakeRegistryData(id=_sha256_digest("a1"))
            finally:
                lookup_finished.set()

        client.images.get_registry_data = get_registry_data  # type: ignore[method-assign]  # observable blocking lookup
        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            task = asyncio.create_task(
                spec.build(DockerTarget(self.name, tag="dev"), backend=BuildKitBackend())
            )
            assert await asyncio.to_thread(lookup_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert client.closed is False
            release_lookup.set()
            assert await asyncio.to_thread(lookup_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        open_client.assert_awaited_once_with()
        assert client_state_during_lookup == [False]

    @pytest.mark.asyncio
    async def test_client_acquired_after_the_hash_waits_for_a_cancelled_alias_worker(
        self,
    ) -> None:
        spec, _ = self._spec("pinned-base")
        tag = f"{self.name}:dev"
        client = FakeDockerClient(local_images={tag: "sha256:exported"})
        client_closed = _observe_client_close(client)
        tag_started = threading.Event()
        release_tag = threading.Event()
        tag_finished = threading.Event()
        real_get = client.images.get

        def get(lookup_tag: str) -> FakeDockerImage:
            image = real_get(lookup_tag)
            real_tag = image.tag

            def blocking_tag(repository: str, tag: str) -> bool:
                tag_started.set()
                try:
                    assert release_tag.wait(timeout=5)
                    return real_tag(repository, tag)
                finally:
                    tag_finished.set()

            image.tag = blocking_tag  # type: ignore[method-assign]  # observable blocking tag RPC
            return image

        client.images.get = get  # type: ignore[method-assign]  # instrument image from lookup
        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            self._run_buildx_fake(),
        ):
            task = asyncio.create_task(
                spec.build(
                    DockerTarget(self.name, tag="dev", extra_tags=("latest",)),
                    backend=BuildKitBackend(),
                )
            )
            assert await asyncio.to_thread(tag_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert client.closed is False
            release_tag.set()
            assert await asyncio.to_thread(tag_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        open_client.assert_awaited_once_with()
        assert client.images.tag_calls == [(self.name, "latest")]


class TestBuildClientLifetime:
    """``build()`` owns every Docker client it creates and never one it was given."""

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_a_cache_hit(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = docker_cache_hit_client(spec, image_id="sha256:cached")
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client

        with patch.dict(sys.modules, {"docker": fake_docker}):
            result = await spec.build("warden/test", client=None, backend=FakeBackend())

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:cached"
        fake_docker.from_env.assert_called_once_with()
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_a_successful_build(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client

        with patch.dict(sys.modules, {"docker": fake_docker}):
            await spec.build("warden/test", client=None, backend=FakeBackend())

        fake_docker.from_env.assert_called_once_with()
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_a_build_failure(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        backend = FakeBackend(error=BuildError("buildx failed", cmd=["docker", "buildx"]))

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(BuildError, match="buildx failed"),
        ):
            await spec.build("warden/test", client=None, backend=backend)

        assert client.closed is True

    @pytest.mark.asyncio
    async def test_close_failure_after_a_successful_build_is_not_reported_as_success(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        client.close = MagicMock(side_effect=RuntimeError("close failed"))
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(RuntimeError, match="close failed"),
        ):
            await spec.build("warden/test", backend=FakeBackend())

        client.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_close_failure_does_not_mask_the_build_failure(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        client.close = MagicMock(side_effect=RuntimeError("close failed"))
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        backend = FakeBackend(error=BuildError("build failed"))

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(BuildError, match="build failed") as exc_info,
        ):
            await spec.build("warden/test", backend=backend)

        assert "close failed" not in str(exc_info.value)
        client.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_digest_resolution_failure(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)
        client = FakeDockerClient(registry_error=RuntimeError("registry unavailable"))
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        backend = FakeBackend()

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(RuntimeError, match="registry unavailable"),
        ):
            await spec.build("warden/test", client=None, backend=backend)

        assert client.closed is True
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_a_preflight_failure(
        self, tmp_path: Path
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="oci2rootfs"
        )
        client = FakeDockerClient()
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            patch("containerspec.targets._fcntl", None),
            pytest.raises(BuildError, match=r"POSIX fcntl\.flock"),
        ):
            await spec.build(target, client=None, backend=FakeBackend())

        assert client.closed is True

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_post_acquisition_cancellation(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        export_started = asyncio.Event()

        async def hold(**kwargs: object) -> None:
            export_started.set()
            await asyncio.Event().wait()

        backend = FakeBackend(on_export=hold)
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(spec.build("warden/test", client=None, backend=backend))
            await export_started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert client.closed is True

    @pytest.mark.asyncio
    async def test_mid_acquisition_cancellation_closes_the_late_client_exactly_once(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        started = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        late_client = MagicMock()
        late_client.close.side_effect = closed.set
        fake_docker = MagicMock()

        def from_env() -> MagicMock:
            started.set()
            assert release.wait(timeout=5)
            return late_client

        fake_docker.from_env.side_effect = from_env
        backend = FakeBackend()
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(spec.build("warden/test", client=None, backend=backend))
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            release.set()
            assert await asyncio.to_thread(closed.wait, 5)

        late_client.close.assert_called_once_with()
        late_client.images.build.assert_not_called()
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_cancellation_does_not_close_a_client_while_its_build_is_running(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        build_started = threading.Event()
        release_build = threading.Event()
        build_finished = threading.Event()
        client_state_during_build: list[bool] = []
        client: FakeDockerClient

        def build(**kwargs: Any) -> tuple[FakeDockerImage, list[object]]:
            build_started.set()
            try:
                assert release_build.wait(timeout=5)
                client_state_during_build.append(client.closed)
                return FakeDockerImage(), []
            finally:
                build_finished.set()

        client = FakeDockerClient(on_build=build)
        client_closed = _observe_client_close(client)
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(
                spec.build("warden/test", client=None, backend=DockerBackend())
            )
            assert await asyncio.to_thread(build_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            release_build.set()
            assert await asyncio.to_thread(build_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        assert client_state_during_build == [False]

    @pytest.mark.asyncio
    async def test_cancellation_does_not_close_a_client_while_a_digest_lookup_is_running(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)
        lookup_started = threading.Event()
        release_lookup = threading.Event()
        lookup_finished = threading.Event()
        client_state_during_lookup: list[bool] = []
        client = FakeDockerClient()
        client_closed = _observe_client_close(client)

        def get_registry_data(ref: str) -> MagicMock:
            lookup_started.set()
            try:
                assert release_lookup.wait(timeout=5)
                client_state_during_lookup.append(client.closed)
                return MagicMock(id="sha256:" + "1" * 64)
            finally:
                lookup_finished.set()

        client.images.get_registry_data = get_registry_data  # type: ignore[method-assign]  # observable blocking lookup
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(
                spec.build("warden/test", client=None, backend=FakeBackend())
            )
            assert await asyncio.to_thread(lookup_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            release_lookup.set()
            assert await asyncio.to_thread(lookup_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        assert client_state_during_lookup == [False]
        assert client.images.build_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "blocking_lookup",
        [1, 2],
        ids=["cache-lookup", "post-build-digest-lookup"],
    )
    async def test_cancellation_defers_client_close_for_image_lookup_workers(
        self, blocking_lookup: int
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        lookup_started = threading.Event()
        release_lookup = threading.Event()
        lookup_finished = threading.Event()
        client_closed = threading.Event()
        client_state_during_lookup: list[bool] = []
        client = FakeDockerClient()
        real_get = client.images.get
        real_close = client.close
        lookup_count = 0
        close_count = 0

        def get(tag: str) -> FakeDockerImage:
            nonlocal lookup_count
            lookup_count += 1
            if lookup_count != blocking_lookup:
                return real_get(tag)
            lookup_started.set()
            try:
                assert release_lookup.wait(timeout=5)
                client_state_during_lookup.append(client.closed)
                return FakeDockerImage(id="sha256:local-image")
            finally:
                lookup_finished.set()

        def close() -> None:
            nonlocal close_count
            close_count += 1
            real_close()
            client_closed.set()

        client.images.get = get  # type: ignore[method-assign]  # observable blocking lookup
        client.close = close  # type: ignore[method-assign]  # observable close barrier
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        backend = FakeBackend()
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(spec.build("warden/test", client=None, backend=backend))
            assert await asyncio.to_thread(lookup_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert client.closed is False
            release_lookup.set()
            assert await asyncio.to_thread(lookup_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        assert client_state_during_lookup == [False]
        assert close_count == 1
        assert len(backend.calls) == (blocking_lookup - 1)

    @pytest.mark.asyncio
    async def test_cancellation_defers_client_close_for_extra_tag_workers(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = docker_cache_hit_client(spec)
        real_get = client.images.get
        client_closed = _observe_client_close(client)
        tag_started = threading.Event()
        release_tag = threading.Event()
        tag_finished = threading.Event()
        client_state_during_tag: list[bool] = []

        def get(tag: str) -> FakeDockerImage:
            image = real_get(tag)
            real_tag = image.tag

            def blocking_tag(repository: str, tag: str) -> bool:
                tag_started.set()
                try:
                    assert release_tag.wait(timeout=5)
                    client_state_during_tag.append(client.closed)
                    return real_tag(repository, tag)
                finally:
                    tag_finished.set()

            image.tag = blocking_tag  # type: ignore[method-assign]  # observable blocking tag RPC
            return image

        client.images.get = get  # type: ignore[method-assign]  # instrument image returned by lookup
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = client
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(
                spec.build(
                    DockerTarget("warden/test", extra_tags=("latest",)),
                    client=None,
                    backend=FakeBackend(),
                )
            )
            assert await asyncio.to_thread(tag_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            assert client.closed is False
            release_tag.set()
            assert await asyncio.to_thread(tag_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        assert client_state_during_tag == [False]
        assert client.images.get_calls == [spec.tag("warden/test", client=None)]
        assert client.images.tag_calls == [("warden/test", "latest")]
        assert client.images.local_images["warden/test:latest"] == "sha256:cached"

    @pytest.mark.asyncio
    async def test_caller_supplied_client_is_never_closed(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        await spec.build("warden/test", client=client, backend=FakeBackend())

        assert client.closed is False

    @pytest.mark.asyncio
    async def test_backend_held_client_is_reused_without_opening_another(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        fake_docker = MagicMock()

        with patch.dict(sys.modules, {"docker": fake_docker}):
            await spec.build("warden/test", client=None, backend=DockerBackend(client=client))

        fake_docker.from_env.assert_not_called()
        assert len(client.images.build_calls) == 1
        assert client.closed is False

    @pytest.mark.asyncio
    async def test_build_client_is_forwarded_to_a_docker_backend(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        fake_docker = MagicMock()

        with patch.dict(sys.modules, {"docker": fake_docker}):
            await spec.build("warden/test", client=client, backend=DockerBackend())

        fake_docker.from_env.assert_not_called()
        assert len(client.images.build_calls) == 1
        assert client.closed is False

    @pytest.mark.asyncio
    async def test_conflicting_clients_raise_before_building(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=True)
        build_client = FakeDockerClient()
        backend_client = FakeDockerClient()

        with pytest.raises(ValueError, match="Conflicting Docker clients"):
            await spec.build(
                "warden/test",
                client=build_client,
                backend=DockerBackend(client=backend_client),
            )

        assert build_client.images.registry_calls == []
        assert backend_client.images.registry_calls == []
        assert build_client.images.build_calls == []
        assert backend_client.images.build_calls == []
        assert build_client.closed is False
        assert backend_client.closed is False


class TestBuildPreflights:
    @pytest.mark.asyncio
    async def test_missing_mke2fs_fails_before_staging(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)

        with (
            patch(
                "containerspec.targets.check_mke2fs",
                side_effect=MissingToolError("mke2fs not found"),
            ),
            patch.object(ImageSpec, "_prepare_build_context", autospec=True) as mock_stage,
            pytest.raises(MissingToolError, match="mke2fs not found"),
        ):
            await spec.build(target, client=None, backend=FakeBackend())

        mock_stage.assert_not_called()

    @pytest.mark.asyncio
    async def test_cache_hit_skips_the_mke2fs_preflight(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        rootfs_path = tmp_path / "rootfs.ext4"
        rootfs_path.write_bytes(EXT4_IMAGE_BYTES)
        hash_16 = spec.content_hash(client=None)[:16]
        write_artifact_sidecar(
            tmp_path / "rootfs.ext4.containerspec.json",
            artifact_path=rootfs_path,
            hash_16=hash_16,
            spec_json=spec._canonical_json(client=None),
            target_params={"size_mb": 64, "converter": "mke2fs"},
        )
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64)

        with (
            patch("containerspec.targets._fcntl", None),
            patch(
                "containerspec.targets.check_mke2fs",
                side_effect=MissingToolError("mke2fs not found"),
            ),
        ):
            result = await spec.build(target, client=None, backend=FakeBackend())

        assert isinstance(result, FirecrackerRootfs)
        assert result.hash == hash_16

    @pytest.mark.asyncio
    async def test_missing_buildah_fails_before_staging(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = OciTarget(path=str(tmp_path / "image.tar"))

        with (
            patch("containerspec.rootfs.shutil.which", return_value=None),
            patch.object(ImageSpec, "_prepare_build_context", autospec=True) as mock_stage,
            pytest.raises(MissingToolError, match="buildah not found"),
        ):
            await spec.build(target, client=None, backend=BuildahBackend())

        mock_stage.assert_not_called()
        assert not (tmp_path / "image.tar").exists()

    @pytest.mark.asyncio
    async def test_cache_hit_skips_the_buildah_preflight(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        artifact_path = tmp_path / "image.tar"
        artifact_path.write_bytes(OCI_ARCHIVE_BYTES)
        hash_16 = spec.content_hash(client=None)[:16]
        write_artifact_sidecar(
            tmp_path / "image.tar.containerspec.json",
            artifact_path=artifact_path,
            hash_16=hash_16,
            spec_json=spec._canonical_json(client=None),
        )

        with patch("containerspec.rootfs.shutil.which", return_value=None):
            result = await spec.build(
                OciTarget(path=str(artifact_path)), client=None, backend=BuildahBackend()
            )

        assert isinstance(result, OciArtifact)
        assert result.hash == hash_16


class TestTagValidation:
    def test_tag_rejects_a_repository_name_with_a_tag_suffix(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        with pytest.raises(ValueError, match="Invalid tag name"):
            spec.tag("warden/test:latest")

    def test_tag_rejects_an_uppercase_path_component(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        with pytest.raises(ValueError, match="Invalid tag name"):
            spec.tag("warden/Test")

    def test_tag_accepts_a_valid_repository_name(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        tag = spec.tag("localhost:5000/team/app")

        assert tag.startswith("localhost:5000/team/app:sha-")


class TestBuildStartLog:
    @pytest.mark.asyncio
    async def test_names_a_non_buildkit_backend(self, caplog: pytest.LogCaptureFixture) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build("warden/test", client=client, backend=DockerBackend(client=client))

        (record,) = log_records(caplog, "containerspec.build.start")
        assert getattr(record, "backend", None) == "DockerBackend"
        assert getattr(record, "buildkit", None) is False

    @pytest.mark.asyncio
    async def test_names_a_buildkit_backend(self, caplog: pytest.LogCaptureFixture) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "asyncio.create_subprocess_exec",
                return_value=make_proc(returncode=0),
            ),
        ):
            await spec.build("warden/test", client=client, backend=BuildKitBackend())

        (record,) = log_records(caplog, "containerspec.build.start")
        assert getattr(record, "backend", None) == "BuildKitBackend"
        assert getattr(record, "buildkit", None) is True

    @pytest.mark.asyncio
    async def test_records_a_requested_platform(self, caplog: pytest.LogCaptureFixture) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(),
                platform="linux/arm64",
            )

        (record,) = log_records(caplog, "containerspec.build.start")
        assert getattr(record, "platform", None) == "linux/arm64"

    @pytest.mark.asyncio
    async def test_omits_platform_when_not_requested(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())

        (record,) = log_records(caplog, "containerspec.build.start")
        assert "platform" not in vars(record)
        assert "target_stage" not in vars(record)


class TestBuildMetadataEnrichment:
    @pytest.mark.asyncio
    async def test_reused_user_metadata_and_home(self) -> None:
        direct = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", on_conflict="reuse"
        )
        direct_custom_home = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", home="/var/lib/app", on_conflict="reuse"
        )
        direct_no_home = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=False, on_conflict="reuse"
        )
        deferred = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False
        )
        deferred_activated = deferred.env({"HOME": "/var/lib/app"}).switch_user("1000:1000")
        client = FakeDockerClient()

        for spec, expected_uid, expected_hf_home in (
            (direct, 1000, "/home/app/.cache/huggingface"),
            (direct_custom_home, 1000, "/var/lib/app/.cache/huggingface"),
            (direct_no_home, 1000, None),
            (deferred, 0, "/root/.cache/huggingface"),
            (deferred.switch_user("1000:1000"), 1000, None),
            (deferred_activated, 1000, "/var/lib/app/.cache/huggingface"),
        ):
            result = await spec.build("warden/test", client=client, backend=FakeBackend())

            assert isinstance(result, BuiltImage)
            assert result.uid == expected_uid
            assert result.hf_home == expected_hf_home

    @pytest.mark.asyncio
    async def test_named_user_switch_keeps_numeric_built_metadata(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .user(uid=1000, gid=1001, name="app", switch="name")
            .chown("/data")
        )

        result = await spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())

        assert isinstance(result, BuiltImage)
        assert result.uid == 1000
        assert result.hf_home == "/home/app/.cache/huggingface"

    @pytest.mark.parametrize("cache_hit", [True, False], ids=["cache-hit", "fresh-build"])
    @pytest.mark.asyncio
    async def test_local_daemon_digest_survives_enrichment(self, cache_hit: bool) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        if cache_hit:
            client = docker_cache_hit_client(spec, image_id="sha256:local-image-id")
            backend = FakeBackend()
        else:
            client = FakeDockerClient()

            async def record_digest(**kwargs: object) -> None:
                client.images.local_images[str(kwargs["tag"])] = "sha256:local-image-id"

            backend = FakeBackend(on_export=record_digest)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.digest == "sha256:local-image-id"
        if cache_hit:
            assert client.images.get_calls == [tag]
            assert backend.calls == []
        else:
            assert len(backend.calls) == 1

    @pytest.mark.asyncio
    async def test_default_hf_home_and_uid_on_cache_hit_and_miss(self) -> None:
        for spec in (
            ImageSpec.from_registry("python:3.12", pin_digest=False),
            ImageSpec.from_registry("python:3.12", pin_digest=False).env({"PATH": "/usr/bin"}),
        ):
            hit_client = docker_cache_hit_client(spec, image_id="sha256:hit")
            hit = await spec.build("warden/test", client=hit_client, backend=FakeBackend())
            assert isinstance(hit, BuiltImage)
            assert hit.hf_home == "/root/.cache/huggingface"
            assert hit.uid == 0

            miss_client = FakeDockerClient()
            miss = await spec.build("warden/test", client=miss_client, backend=FakeBackend())
            assert isinstance(miss, BuiltImage)
            assert miss.hf_home == "/root/.cache/huggingface"
            assert miss.uid == 0

    @pytest.mark.asyncio
    async def test_custom_last_wins_hf_home_and_user_or_switch_user_on_hit_and_miss(self) -> None:
        spec_user = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"HF_HOME": "/first/hf"})
            .env({"HF_HOME": "/custom/hf"})
            .user(uid=1000, gid=1000, name="app")
        )
        spec_switch = spec_user.switch_user("2000:2000")
        spec_multi_user = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .user(uid=2000, gid=2000, name="svc")
        )
        spec_expanded_hf_home = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"HF_HOME": "/first/hf"})
            .env({"HF_HOME": "$HOME/custom/hf"}, expand=True)
            .user(uid=1000, gid=1000, name="app")
        )

        for spec, expected_uid, expected_hf_home in (
            (spec_user, 1000, "/custom/hf"),
            (spec_switch, 2000, "/custom/hf"),
            (spec_multi_user, 2000, "/home/svc/.cache/huggingface"),
            (spec_expanded_hf_home, 1000, None),
        ):
            hit_client = docker_cache_hit_client(spec, image_id="sha256:hit")
            hit = await spec.build("warden/test", client=hit_client, backend=FakeBackend())
            assert isinstance(hit, BuiltImage)
            assert hit.hf_home == expected_hf_home
            assert hit.uid == expected_uid

            miss_client = FakeDockerClient()
            miss = await spec.build("warden/test", client=miss_client, backend=FakeBackend())
            assert isinstance(miss, BuiltImage)
            assert miss.hf_home == expected_hf_home
            assert miss.uid == expected_uid

    @pytest.mark.asyncio
    async def test_unknown_named_switch_user_sets_uid_and_hf_home_none(self) -> None:
        spec_nobody = ImageSpec.from_registry("python:3.12", pin_digest=False).switch_user("nobody")
        client = FakeDockerClient()
        result = await spec_nobody.build("warden/test", client=client, backend=FakeBackend())
        assert isinstance(result, BuiltImage)
        assert result.uid is None
        assert result.hf_home is None

        spec_user = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        result_user = await spec_user.build("warden/test", client=client, backend=FakeBackend())
        assert isinstance(result_user, BuiltImage)
        assert result_user.uid == 1000
        assert result_user.hf_home == "/home/app/.cache/huggingface"

    @pytest.mark.asyncio
    async def test_custom_home_and_create_home_false_drive_hf_home(self) -> None:
        custom_home = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", home="/var/lib/app"
        )
        no_home = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=False
        )
        no_home_explicit = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent"
        )
        no_home_provisioned = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
        )
        no_home_env_override = (
            no_home_explicit.env({"HOME": "/var/lib/app"})
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
        )
        no_home_env_without_switch = no_home_explicit.env({"HOME": "/srv/app"})
        no_home_with_env = no_home.env({"HF_HOME": "/data/hf"})
        root_env_home = ImageSpec.from_registry("python:3.12", pin_digest=False).env(
            {"HOME": "/srv/app"}
        )
        client = FakeDockerClient()

        for spec, expected_hf_home, expected_uid in (
            (custom_home, "/var/lib/app/.cache/huggingface", 1000),
            (no_home, None, 1000),
            (no_home_explicit, None, 1000),
            (no_home.switch_user("app"), None, 1000),
            (no_home.switch_user("1000"), None, 1000),
            (no_home_provisioned, "/var/lib/app/.cache/huggingface", 1000),
            (no_home_env_override, "/var/lib/app/.cache/huggingface", 1000),
            (no_home_env_without_switch, None, 1000),
            (no_home_with_env, "/data/hf", 1000),
            (root_env_home, "/srv/app/.cache/huggingface", 0),
        ):
            result = await spec.build("warden/test", client=client, backend=FakeBackend())

            assert isinstance(result, BuiltImage)
            assert result.hf_home == expected_hf_home
            assert result.uid == expected_uid

        mismatched = no_home_explicit.switch_user("app", home="/var/lib/app")
        with pytest.raises(ValueError, match="/etc/passwd home '/nonexistent'"):
            await mismatched.build("warden/test", client=client, backend=FakeBackend())

    @pytest.mark.asyncio
    async def test_deferred_user_stays_root_until_switch_user(self) -> None:
        deferred = ImageSpec.from_registry("python:3.12", pin_digest=False).user(
            uid=1000, gid=1000, name="app", switch=False
        )
        activated = deferred.switch_user("app")
        inherited = ImageSpec.from_stage(deferred.with_stage("builder"))
        client = FakeDockerClient()

        for spec, expected_uid, expected_hf_home in (
            (deferred, 0, "/root/.cache/huggingface"),
            (activated, 1000, "/home/app/.cache/huggingface"),
            (inherited, 0, "/root/.cache/huggingface"),
            (inherited.switch_user("app"), 1000, "/home/app/.cache/huggingface"),
        ):
            result = await spec.build("warden/test", client=client, backend=FakeBackend())

            assert isinstance(result, BuiltImage)
            assert result.uid == expected_uid
            assert result.hf_home == expected_hf_home


class TestBuildErrorHandling:
    @pytest.mark.asyncio
    async def test_wraps_backend_build_error_and_saves_failed_dockerfile(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")
        client = FakeDockerClient()
        cause = BuildError(
            "buildx failed",
            cmd=["docker", "buildx", "build"],
            stderr="bad layer",
            returncode=1,
        )
        backend = FakeBackend(error=cause)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            pytest.raises(BuildError, match="Failed Dockerfile saved to ") as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        err = exc_info.value
        assert err.__cause__ is cause
        assert err.cmd == ["docker", "buildx", "build"]
        assert err.stderr == "bad layer"
        assert err.returncode == 1
        assert err.dockerfile_path is not None

        assert _is_file(err.dockerfile_path)
        saved_text = await asyncio.to_thread(Path(err.dockerfile_path).read_text)
        assert "FROM python:3.12" in saved_text
        assert "WORKDIR /app" in saved_text

        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "error", None) == "buildx failed"
        assert getattr(failed_log, "cmd", None) == ["docker", "buildx", "build"]
        assert getattr(failed_log, "rc", None) == 1
        assert getattr(failed_log, "stderr", None) == "bad layer"
        assert ": buildx failed. Failed Dockerfile saved to " in str(err)

    @pytest.mark.asyncio
    async def test_debug_dockerfile_write_failure_preserves_build_error_and_cause(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")
        client = FakeDockerClient()
        cause = BuildError("docker build failed", cmd=["docker", "build"], stderr="boom")
        backend = FakeBackend(error=cause)

        def _readonly_temp(*args: object, **kwargs: object) -> object:
            raise PermissionError("read-only filesystem")

        monkeypatch.setattr(tempfile, "NamedTemporaryFile", _readonly_temp)

        with pytest.raises(BuildError, match="Failed to save debug Dockerfile") as exc_info:
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value.__cause__ is cause
        assert exc_info.value.dockerfile_path is None
        assert "docker build failed" in str(exc_info.value)
        assert "read-only filesystem" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_partial_debug_dockerfile_write_is_cleaned_up(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        real_ntf = tempfile.NamedTemporaryFile
        created_paths: list[Path] = []

        def failing_ntf(*args: Any, **kwargs: Any) -> Any:
            handle = real_ntf(*args, **kwargs)
            created_paths.append(Path(handle.name))

            class _FailingWriter:
                name = handle.name

                def __enter__(self) -> _FailingWriter:
                    return self

                def __exit__(self, *exc: object) -> None:
                    handle.close()

                def write(self, data: str) -> int:
                    handle.write(data[:16])
                    handle.flush()
                    raise OSError(28, "No space left on device", handle.name)

            return _FailingWriter()

        monkeypatch.setattr(tempfile, "NamedTemporaryFile", failing_ntf)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")
        cause = BuildError("docker build failed")

        with pytest.raises(BuildError, match="Failed to save debug Dockerfile") as exc_info:
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(error=cause),
            )

        assert exc_info.value.__cause__ is cause
        assert exc_info.value.dockerfile_path is None
        assert len(created_paths) == 1
        assert not created_paths[0].exists()

    @pytest.mark.asyncio
    async def test_mke2fs_failure_surfaces_subprocess_diagnostics_on_outer_build_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), size_mb=64)
        backend = FakeBackend()

        proc_fail = make_proc(returncode=2, stderr=b"mke2fs: not enough space")

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.rootfs.check_mke2fs", autospec=True),
            patch(
                "asyncio.create_subprocess_exec",
                return_value=proc_fail,
            ),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, client=None, backend=backend)

        err = exc_info.value
        assert err.dockerfile_path is not None
        assert err.cmd is not None and err.cmd[0] == "mke2fs"
        assert err.returncode == 2
        assert err.stderr == "mke2fs: not enough space"
        assert "mke2fs failed with exit code 2" in str(err)
        assert isinstance(err.__cause__, BuildError)

        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "error", None) == "mke2fs failed with exit code 2"
        assert getattr(failed_log, "rc", None) == 2
        assert getattr(failed_log, "stderr", None) == "mke2fs: not enough space"

    @pytest.mark.asyncio
    async def test_oci2rootfs_failure_surfaces_subprocess_diagnostics_on_outer_build_error(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = FirecrackerRootfsTarget(
            path=str(tmp_path / "rootfs.ext4"), size_mb=64, converter="oci2rootfs"
        )
        backend = FakeBackend(on_export=write_oci_archive)

        proc_tar_ok = make_proc(returncode=0)
        proc_convert_fail = make_proc(returncode=3, stderr=b"oci2rootfs: corrupt layer")
        proc_rm_ok = make_proc(returncode=0)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch(
                "asyncio.create_subprocess_exec",
                side_effect=[proc_tar_ok, proc_convert_fail, proc_rm_ok],
            ),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, client=FakeDockerClient(), backend=backend)

        err = exc_info.value
        assert err.dockerfile_path is not None
        assert err.cmd is not None and err.cmd[:2] == ["docker", "run"]
        assert err.returncode == 3
        assert err.stderr == "oci2rootfs: corrupt layer"
        assert "oci2rootfs.convert failed with exit code 3" in str(err)
        assert isinstance(err.__cause__, BuildError)

        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "error", None) == "oci2rootfs.convert failed with exit code 3"
        assert getattr(failed_log, "rc", None) == 3
        assert getattr(failed_log, "stderr", None) == "oci2rootfs: corrupt layer"

    @pytest.mark.asyncio
    async def test_docker_backend_build_error_populates_stderr_without_duplicating_error_log(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from collections.abc import Iterator

        from docker.errors import BuildError as DockerBuildError

        def build_log() -> Iterator[Any]:
            yield {"stream": "Step 1/2 : FROM alpine:3.20\n"}
            yield {"stream": "Step 2/2 : RUN exit 42\n"}
            yield {
                "error": "returned a non-zero code: 42",
                "errorDetail": {"code": 42, "message": "returned a non-zero code: 42"},
            }

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("exit 42")
        client = FakeDockerClient(
            build_error=DockerBuildError("returned a non-zero code: 42", build_log())
        )
        backend = DockerBackend(client=client)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        err = exc_info.value
        assert err.cmd is None
        assert err.returncode == 42
        assert err.stderr == (
            "Step 1/2 : FROM alpine:3.20\nStep 2/2 : RUN exit 42\nreturned a non-zero code: 42"
        )
        assert "docker build failed: returned a non-zero code: 42" in str(err)

        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert (
            getattr(failed_log, "error", None)
            == "docker build failed: returned a non-zero code: 42"
        )
        assert "Step 1/2" not in str(getattr(failed_log, "error", ""))
        assert getattr(failed_log, "stderr", None) == err.stderr
        assert getattr(failed_log, "rc", None) == 42

    @pytest.mark.asyncio
    async def test_finalization_timeout_includes_reason_in_outer_build_error(
        self,
        tmp_path: Path,
        fake_clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec.targets import (
            ARTIFACT_FINALIZATION_TIMEOUT_SECONDS,
        )
        from containerspec.targets import (
            _publish_staged_artifact as real_publish,
        )

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        oci_path = tmp_path / "image.tar"
        target = OciTarget(path=str(oci_path))
        backend = FakeBackend(on_export=write_oci_archive)

        loop = asyncio.get_running_loop()
        publish_started = asyncio.Event()
        release_publish = threading.Event()
        publish_done = asyncio.Event()

        def slow_publish(*args: object, **kwargs: object) -> None:
            loop.call_soon_threadsafe(publish_started.set)
            assert release_publish.wait(timeout=5)
            try:
                real_publish(*args, **kwargs)  # type: ignore[arg-type]
            finally:
                loop.call_soon_threadsafe(publish_done.set)

        try:
            with (
                caplog.at_level(logging.ERROR, logger="containerspec"),
                patch(
                    "containerspec.targets._publish_staged_artifact",
                    autospec=True,
                    side_effect=slow_publish,
                ),
            ):
                task = asyncio.create_task(spec.build(target, client=None, backend=backend))
                await asyncio.wait_for(publish_started.wait(), timeout=5)
                fake_clock.advance(ARTIFACT_FINALIZATION_TIMEOUT_SECONDS)
                with pytest.raises(BuildError) as exc_info:
                    await asyncio.wait_for(task, timeout=5)

            err = exc_info.value
            assert isinstance(err.__cause__, TimeoutError)
            assert err.cmd is None
            assert err.stderr is None
            assert err.returncode is None
            assert "TimeoutError: Artifact finalization for" in str(err)

            (failed_log,) = log_records(caplog, "containerspec.build.failed")
            assert "TimeoutError: Artifact finalization for" in str(
                getattr(failed_log, "error", "")
            )
        finally:
            release_publish.set()
            if publish_started.is_set():
                await asyncio.wait_for(publish_done.wait(), timeout=5)

    @pytest.mark.asyncio
    async def test_generic_runtime_error_includes_reason_and_cause(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        cause = RuntimeError("unexpected transport failure")
        backend = FakeBackend(error=cause)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        err = exc_info.value
        assert err.__cause__ is cause
        assert err.cmd is None
        assert err.stderr is None
        assert err.returncode is None
        assert "RuntimeError: unexpected transport failure" in str(err)

        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "error", None) == "RuntimeError: unexpected transport failure"

    @pytest.mark.asyncio
    async def test_missing_tool_error_reraises_raw_without_temp_dockerfile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        isolated_tmp = tmp_path / "tmp"
        isolated_tmp.mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(isolated_tmp))

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        err = MissingToolError("mke2fs not installed")
        backend = FakeBackend(error=err)

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(MissingToolError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value is err
        assert list(isolated_tmp.glob("containerspec-failed-*.Dockerfile")) == []
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        assert getattr(failed_log, "error", None) == "MissingToolError: mke2fs not installed"
        assert getattr(failed_log, "dockerfile", None) is None
        assert not log_records(caplog, "containerspec.build.cancelled")

    @pytest.mark.asyncio
    async def test_cache_lookup_daemon_error_emits_build_failed_and_propagates_raw(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).env(
            {"API_TOKEN": "lookup-secret-9988"}
        )
        cause = APIError("daemon unavailable for lookup-secret-9988")
        client = FakeDockerClient(get_error=cause)
        backend = FakeBackend()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(APIError) as exc_info,
        ):
            await spec.build("warden/test", client=client, backend=backend)

        assert exc_info.value is cause
        assert backend.calls == []
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "hash", None) == spec.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        error_msg = str(getattr(failed_log, "error", ""))
        assert "APIError:" in error_msg
        assert "lookup-secret-9988" not in error_msg
        assert "<redacted>" in error_msg
        assert not log_records(caplog, "containerspec.build.cancelled")

    @pytest.mark.asyncio
    async def test_staging_errors_emit_build_failed_and_propagate_raw(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('v1')\n")
        spec_changed = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        src.write_text("print('v2')\n")

        client = FakeDockerClient()
        backend = FakeBackend()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(ValueError, match="changed after spec construction"),
        ):
            await spec_changed.build("warden/test", client=client, backend=backend)

        assert backend.calls == []
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "hash", None) == spec_changed.content_hash(client=client)[:16]
        assert getattr(failed_log, "tag", None) == spec_changed.tag("warden/test", client=client)
        assert getattr(failed_log, "target", None) == "DockerTarget"
        assert "ValueError:" in str(getattr(failed_log, "error", ""))
        assert not log_records(caplog, "containerspec.build.cancelled")

        caplog.clear()
        spec_missing = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tmp_path / "missing.tar"), "/app/missing.tar", content_hash="sha256:abc123"
        )
        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(FileNotFoundError, match="does not exist at build time"),
        ):
            await spec_missing.build("warden/test", client=client, backend=backend)

        (missing_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(missing_log, "hash", None) == spec_missing.content_hash(client=client)[:16]
        assert getattr(missing_log, "tag", None) == spec_missing.tag("warden/test", client=client)
        assert getattr(missing_log, "target", None) == "DockerTarget"
        assert "FileNotFoundError:" in str(getattr(missing_log, "error", ""))

    @pytest.mark.asyncio
    async def test_buildkit_logs_dockerfile_diagnostics_and_cleans_temp_file_on_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).workdir("/app")
        client = FakeDockerClient()
        proc_fail = make_proc(returncode=1, stderr=b"step failed")

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError),
        ):
            await spec.build("warden/test", client=client, backend=BuildKitBackend())

        (df_log,) = log_records(caplog, "containerspec.buildx.dockerfile")
        (df_fail_log,) = log_records(caplog, "containerspec.buildx.dockerfile_failed")
        temp_df_path = getattr(df_log, "dockerfile_path", None)
        assert isinstance(temp_df_path, str)
        assert getattr(df_fail_log, "dockerfile_path", None) == temp_df_path
        expected_bytes = len(spec.to_dockerfile().encode("utf-8"))
        assert getattr(df_log, "dockerfile_bytes", None) == expected_bytes
        assert getattr(df_fail_log, "dockerfile_bytes", None) == expected_bytes
        assert not _path_exists(temp_df_path)


class TestBuildDaemonlessPinDigestDefault:
    @pytest.mark.asyncio
    async def test_oci_target_with_default_pin_digest_true_and_no_client(
        self, tmp_path: Path
    ) -> None:
        oci_path = tmp_path / "image.tar"
        spec = ImageSpec.from_registry("python:3.12-slim")
        assert spec.pin_digest is True
        backend = FakeBackend(on_export=write_oci_archive)

        result = await spec.build(OciTarget(path=str(oci_path)), client=None, backend=backend)

        assert isinstance(result, OciArtifact)
        assert result.path == str(oci_path)
        assert oci_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert len(backend.calls) == 1

    @pytest.mark.asyncio
    async def test_rootfs_target_with_default_pin_digest_true_and_no_client(
        self, tmp_path: Path
    ) -> None:
        rootfs_path = tmp_path / "rootfs.ext4"
        spec = ImageSpec.from_registry("alpine:3.20")
        assert spec.pin_digest is True
        backend = FakeBackend()

        with (
            patch("containerspec.targets.check_mke2fs", autospec=True),
            patch("containerspec.targets.create_ext4", autospec=True, side_effect=write_ext4_image),
        ):
            result = await spec.build(
                FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64),
                client=None,
                backend=backend,
            )

        assert isinstance(result, FirecrackerRootfs)
        assert result.path == str(rootfs_path)
        assert rootfs_path.read_bytes() == EXT4_IMAGE_BYTES
        assert len(backend.calls) == 1

    @pytest.mark.asyncio
    async def test_build_pulls_when_the_bind_image_is_unpinned(self, tmp_path: Path) -> None:
        stage = ImageSpec.from_registry(
            f"base@{_sha256_digest('aa')}", pin_digest=False
        ).with_stage("base")
        spec = ImageSpec.from_stage(stage, pin_digest=True).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")]
        )
        backend = FakeBackend(on_export=write_oci_archive)

        await spec.build(OciTarget(path=str(tmp_path / "app.tar")), backend=backend)

        assert backend.calls[0]["pull"] is True


class TestBuildDockerBackendNonBuildKit:
    @pytest.mark.asyncio
    async def test_docker_backend_receives_non_buildkit_dockerfile(self) -> None:
        from containerspec.renderers import UV_VERSION

        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .add_python("3.12")
            .apt_install("git")
            .uv_pip_install("httpx")
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert len(client.images.build_calls) == 1
        df = client.images.build_calls[0]["fileobj"].read().decode()
        assert "# syntax=" not in df
        assert "--mount=type=cache" not in df
        assert "COPY --from=ghcr.io/astral-sh/uv:latest" not in df
        assert f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/" in df
        assert "sha256sum -c -" in df

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_explicit_uv_version_before_building(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04").add_python("3.12", uv_version="0.14.0")
        client = FakeDockerClient(registry_error=RuntimeError("registry unavailable"))
        backend = DockerBackend(client=client)

        with pytest.raises(ValueError, match="requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.registry_calls == []
        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_a_secret_mount_before_staging(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04").run_commands(
            "make", mounts=[SecretMount("build_token")]
        )
        client = FakeDockerClient(registry_error=RuntimeError("registry unavailable"))
        backend = DockerBackend(client=client)

        with pytest.raises(
            ValueError, match=r"SecretMount\('build_token'\).*to_dockerfile\(\).*--secret"
        ):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.registry_calls == []
        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_copy_chmod_before_staging(self) -> None:
        """A missing source proves the build was rejected before staging ran."""
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).copy(
            "/nonexistent/run.sh", "/usr/local/bin/run.sh", content_hash="sha256:abc", chmod="755"
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        with pytest.raises(ValueError, match="COPY chmod='0755' requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_a_bind_mount_before_staging(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).run_commands(
            "cat /app/uv.lock",
            mounts=[
                BindMount("/app/uv.lock", source="/nonexistent/uv.lock", content_hash="sha256:abc")
            ],
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        with pytest.raises(SpecValidationError, match=r"BindMount.*requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_docker_backend_degrades_a_cache_mount_by_omission(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).run_commands(
            "make", mounts=[CacheMount("/var/cache/app")]
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        df = client.images.build_calls[0]["fileobj"].read().decode()
        assert "RUN make" in df
        assert "--mount" not in df

    @pytest.mark.asyncio
    async def test_docker_backend_rejects_a_shebang_run_script_before_building(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).run_script(
            "#!/usr/bin/env python3\nprint('hi')\n"
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        with pytest.raises(ValueError, match="shebang requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend)

        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_docker_backend_renders_a_run_script_as_an_exec_form_script(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).run_script(
            "echo one\necho two\n", mounts=[CacheMount("/var/cache/app")]
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        df = client.images.build_calls[0]["fileobj"].read().decode()
        assert 'RUN ["/bin/sh", "-c", "echo one\\necho two\\n"]' in df
        assert "--mount" not in df

    @pytest.mark.asyncio
    async def test_docker_backend_produces_distinct_tag_from_buildkit_backend(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).add_python("3.12")

        bk_client = FakeDockerClient()
        bk_backend = FakeBackend(supports_buildkit=True)
        bk_result = await spec.build("warden/test", client=bk_client, backend=bk_backend)

        docker_client = FakeDockerClient()
        docker_backend = DockerBackend(client=docker_client)
        docker_result = await spec.build(
            "warden/test", client=docker_client, backend=docker_backend
        )

        assert isinstance(bk_result, BuiltImage)
        assert isinstance(docker_result, BuiltImage)
        assert bk_result.tag != docker_result.tag
        assert bk_result.tag == spec.tag("warden/test", client=None, buildkit=True)
        assert docker_result.tag == spec.tag("warden/test", client=None, buildkit=False)

    @pytest.mark.asyncio
    async def test_docker_backend_copy_bearing_build_succeeds_and_cleans_up_staged_context(
        self, tmp_path: Path
    ) -> None:
        """Primary leased docker-py success path stages sources, builds, returns BuiltImage, and cleans up."""
        src = tmp_path / "app.py"
        src.write_text("print('leased-ok')\n")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        expected_tag = spec.tag("warden/test", client=None, buildkit=False)

        seen_kwargs: dict[str, object] = {}
        staged_bytes: list[str] = []

        def fake_build(**kwargs: object) -> tuple[FakeDockerImage, list[object]]:
            seen_kwargs.update(kwargs)
            ctx_path = Path(str(kwargs["path"]))
            df_text = (ctx_path / "Dockerfile").read_text()
            assert "COPY ctx_" in df_text
            staged_files = list(ctx_path.glob("ctx_*/app.py"))
            assert len(staged_files) == 1
            staged_bytes.append(staged_files[0].read_text())
            client.images.local_images[str(kwargs["tag"])] = "sha256:leased-image-id"
            return FakeDockerImage(id="sha256:leased-image-id"), []

        client = FakeDockerClient(on_build=fake_build)
        backend = DockerBackend(client=client)

        result = await spec.build("warden/test", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        assert result.digest == "sha256:leased-image-id"
        assert seen_kwargs["dockerfile"] == "Dockerfile"
        staged_dir = Path(str(seen_kwargs["path"]))
        assert staged_dir != Path(".")
        assert staged_bytes == ["print('leased-ok')\n"]
        assert not _path_exists(staged_dir)


class TestBuildMultiStageDigestPinning:
    @pytest.mark.asyncio
    async def test_custom_uv_pin_reaches_build_dockerfile_and_cache_metadata(self) -> None:
        uv_digest = "sha256:" + "22" * 32
        spec = ImageSpec.from_registry(
            "python:3.12-slim@sha256:" + "0" * 64, pin_digest=True
        ).add_python("3.12", uv_version="0.14.0")
        client = FakeDockerClient(registry_digests={"ghcr.io/astral-sh/uv:0.14.0": uv_digest})
        backend = FakeBackend(supports_buildkit=True)

        result = await spec.build("warden/app", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert client.images.registry_calls == ["ghcr.io/astral-sh/uv:0.14.0"]
        kwargs = backend.calls[0]
        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/"
            in kwargs["dockerfile"]
        )
        assert kwargs["pull"] is False
        canonical = json.loads(kwargs["labels"]["containerspec.image_spec"])
        add_python = next(layer for layer in canonical["layers"] if layer["type"] == "add_python")
        assert add_python["uv_digest"] == uv_digest

    @pytest.mark.asyncio
    async def test_resolves_unique_registry_digests_once_and_pins_stages_and_final(self) -> None:
        py_base = _sha256_digest("11")
        node_base = _sha256_digest("22")
        client = FakeDockerClient(
            registry_digests={
                "python:3.12-slim": py_base,
                "node:22-slim": node_base,
            }
        )

        fe_stage = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("frontend")
        py_stage = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).with_stage("wheels")
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .copy_from_stage(fe_stage, "/dist", "/srv/static")
            .copy_from_stage(py_stage, "/wheels", "/wheels")
        )
        backend = FakeBackend()

        await runtime.build("warden/app", client=client, backend=backend)

        assert sorted(client.images.registry_calls) == ["node:22-slim", "python:3.12-slim"]
        assert len(client.images.registry_calls) == 2

        df = backend.calls[0]["dockerfile"]
        assert f"FROM node:22-slim@{node_base} AS frontend\n" in df
        assert f"FROM python:3.12-slim@{py_base} AS wheels\n" in df
        assert f"FROM python:3.12-slim@{py_base}\n" in df

    @pytest.mark.asyncio
    async def test_copy_from_image_pins_digest_in_build_dockerfile(self) -> None:
        py_base = _sha256_digest("11")
        assets_digest = _sha256_digest("33")
        client = FakeDockerClient(
            registry_digests={
                "python:3.12-slim": py_base,
                "ghcr.io/acme/assets:latest": assets_digest,
            }
        )

        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/assets:latest", "/assets", "/srv/assets"
        )
        backend = FakeBackend()

        await spec.build("warden/app", client=client, backend=backend)

        df = backend.calls[0]["dockerfile"]
        assert f"FROM python:3.12-slim@{py_base}\n" in df
        assert f"COPY --from=ghcr.io/acme/assets:latest@{assets_digest} /assets /srv/assets" in df

    @pytest.mark.asyncio
    async def test_staged_build_pins_resolved_digests_and_matches_precomputed_tag(
        self, tmp_path: Path
    ) -> None:
        app_file = tmp_path / "app.py"
        app_file.write_text("print('hello')\n")

        py_base = _sha256_digest("11")
        assets_digest = _sha256_digest("33")
        digests = {
            "python:3.12-slim": py_base,
            "ghcr.io/acme/assets:latest": assets_digest,
        }
        client = FakeDockerClient(registry_digests=digests)
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .copy_from_image("ghcr.io/acme/assets:latest", "/assets", "/srv/assets")
            .copy(str(app_file), "/app/app.py")
        )
        resolved = await spec.resolve_digests(client=client)
        expected_tag = spec.tag("warden/app", resolved_digests=resolved)

        backend = FakeBackend(supports_buildkit=True)
        result = await spec.build("warden/app", client=client, backend=backend)

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        df = backend.calls[0]["dockerfile"]
        assert f"FROM python:3.12-slim@{py_base}\n" in df
        assert f"COPY --from=ghcr.io/acme/assets:latest@{assets_digest} /assets /srv/assets" in df
        assert "COPY ctx_" in df
        assert " /app/app.py" in df


class TestCustomCacheTargetDispatch:
    @pytest.mark.asyncio
    async def test_atomic_cache_target_uses_lookup_cache_on_hit_and_miss(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _AtomicCustomTarget:
            name = "custom-atomic"
            needs_client = False

            def __init__(self, cached_result: tuple[str, str] | None) -> None:
                self._cached = cached_result
                self.lookup_calls: list[str] = []
                self.export_calls: list[str] = []

            def lookup_cache(self, *, hash: str, client: object | None) -> tuple[str, str] | None:
                self.lookup_calls.append(hash)
                return self._cached

            def exists(self, *, hash: str, client: object | None) -> bool:
                raise AssertionError("exists() must not be called for AtomicCacheTarget")

            def result_from_cache(self, *, hash: str, client: object | None) -> tuple[str, str]:
                raise AssertionError("result_from_cache() must not be called for AtomicCacheTarget")

            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
                build_args: Mapping[str, str] | None = None,
                platform: str | None = None,
                target_stage: str | None = None,
                no_cache: bool = False,
                no_cache_filter: Sequence[str] = (),
            ) -> tuple[str, str]:
                self.export_calls.append(tag)
                return ("exported", tag)

        hit_target = _AtomicCustomTarget(cached_result=("cached", "ok"))
        assert isinstance(hit_target, AtomicCacheTarget)
        hit_result = await spec.build(hit_target, client=None, backend=FakeBackend())
        assert hit_result == ("cached", "ok")
        assert len(hit_target.lookup_calls) == 1
        assert hit_target.export_calls == []

        miss_target = _AtomicCustomTarget(cached_result=None)
        miss_result = await spec.build(miss_target, client=None, backend=FakeBackend())
        assert isinstance(miss_result, tuple)
        assert miss_result[0] == "exported"
        assert len(miss_target.lookup_calls) == 1
        assert len(miss_target.export_calls) == 1

    @pytest.mark.asyncio
    async def test_legacy_build_target_uses_exists_and_result_from_cache(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _LegacyCustomTarget:
            name = "custom-legacy"
            needs_client = False

            def __init__(self, *, present: bool) -> None:
                self._present = present
                self.exists_calls: list[str] = []
                self.cache_calls: list[str] = []
                self.export_calls: list[str] = []

            def exists(self, *, hash: str, client: object | None) -> bool:
                self.exists_calls.append(hash)
                return self._present

            def result_from_cache(self, *, hash: str, client: object | None) -> tuple[str, str]:
                self.cache_calls.append(hash)
                return ("legacy-cached", hash)

            # Deliberately keep the original signature: default builds must not
            # pass any later invocation option to an existing custom target.
            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
            ) -> tuple[str, str]:
                self.export_calls.append(tag)
                return ("legacy-exported", tag)

        hit_target = _LegacyCustomTarget(present=True)
        assert isinstance(hit_target, BuildTarget)
        assert not isinstance(hit_target, AtomicCacheTarget)
        # Runtime compatibility is intentional even though the widened Protocol
        # no longer admits this legacy signature statically.
        hit_result = await spec.build(
            cast(BuildTarget, hit_target), client=None, backend=FakeBackend()
        )
        assert isinstance(hit_result, tuple)
        assert hit_result[0] == "legacy-cached"
        assert len(hit_target.exists_calls) == 1
        assert len(hit_target.cache_calls) == 1
        assert hit_target.export_calls == []

        miss_target = _LegacyCustomTarget(present=False)
        miss_result = await spec.build(
            cast(BuildTarget, miss_target), client=None, backend=FakeBackend()
        )
        assert isinstance(miss_result, tuple)
        assert miss_result[0] == "legacy-exported"
        assert len(miss_target.exists_calls) == 1
        assert miss_target.cache_calls == []
        assert len(miss_target.export_calls) == 1

    @pytest.mark.asyncio
    async def test_atomic_custom_target_built_in_result_is_marked_cached_on_hit(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _AtomicBuiltInResultTarget:
            name = "custom-atomic"
            needs_client = False

            def __init__(self, cached_result: BuiltImage | None) -> None:
                self._cached = cached_result
                self.exported: list[str] = []

            def lookup_cache(self, *, hash: str, client: object | None) -> BuiltImage | None:
                return self._cached

            def exists(self, *, hash: str, client: object | None) -> bool:
                raise AssertionError("exists() must not be called for AtomicCacheTarget")

            def result_from_cache(self, *, hash: str, client: object | None) -> BuiltImage:
                raise AssertionError("result_from_cache() must not be called for AtomicCacheTarget")

            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
                build_args: Mapping[str, str] | None = None,
                platform: str | None = None,
                target_stage: str | None = None,
                no_cache: bool = False,
                no_cache_filter: Sequence[str] = (),
            ) -> BuiltImage:
                self.exported.append(tag)
                return BuiltImage(tag=tag)

        hit_target = _AtomicBuiltInResultTarget(
            BuiltImage(tag="custom:sha-cached", digest="sha256:local-image-id")
        )
        hit_result = await spec.build(hit_target, client=None, backend=FakeBackend())
        assert isinstance(hit_result, BuiltImage)
        assert hit_result.tag == "custom:sha-cached"
        assert hit_result.digest == "sha256:local-image-id"
        assert hit_result.cached is True
        assert hit_target.exported == []

        miss_target = _AtomicBuiltInResultTarget(None)
        miss_result = await spec.build(miss_target, client=None, backend=FakeBackend())
        assert isinstance(miss_result, BuiltImage)
        assert miss_result.cached is False
        assert len(miss_target.exported) == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "cached_result",
        [
            pytest.param(OciArtifact(path="/tmp/custom.tar", hash="abc"), id="oci"),
            pytest.param(
                FirecrackerRootfs(path="/tmp/custom.ext4", hash="abc", size_mb=64),
                id="rootfs",
            ),
        ],
    )
    async def test_legacy_custom_target_built_in_result_is_marked_cached_on_hit(
        self, cached_result: OciArtifact | FirecrackerRootfs
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        class _LegacyBuiltInResultTarget:
            name = "custom-legacy"
            needs_client = False

            def exists(self, *, hash: str, client: object | None) -> bool:
                return True

            def result_from_cache(self, *, hash: str, client: object | None) -> object:
                return cached_result

            async def export(
                self,
                *,
                dockerfile: str,
                tag: str,
                canonical_json: str,
                client: object | None,
                backend: object,
                pull: bool,
                context_path: str = ".",
                build_args: Mapping[str, str] | None = None,
                platform: str | None = None,
                target_stage: str | None = None,
                no_cache: bool = False,
                no_cache_filter: Sequence[str] = (),
            ) -> object:
                raise AssertionError("export() must not be called on a cache hit")

        result = await spec.build(_LegacyBuiltInResultTarget(), client=None, backend=FakeBackend())

        assert type(result) is type(cached_result)
        assert result == replace(cached_result, cached=True)


class TestBuildSecretMountRejection:
    """``build()`` fails closed on ``SecretMount`` before client, backend, registry, or staging work."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("required", [False, True], ids=["optional-secret", "required-secret"])
    async def test_rejects_secret_mount_across_backends_and_default_detection_before_io(
        self, tmp_path: Path, required: bool
    ) -> None:
        spec = (
            ImageSpec.from_registry("ubuntu:24.04")
            .copy("/nonexistent/app.py", "/app/app.py", content_hash="sha256:abc")
            .run_commands("make", mounts=[SecretMount("build_token", required=required)])
        )
        client = FakeDockerClient(registry_error=RuntimeError("registry unavailable"))
        oci_target = OciTarget(path=str(tmp_path / "out.tar"))

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("auto_detect_backend must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
        ):
            cases: list[tuple[str | BuildTarget, Any, Any]] = [
                ("warden/test", client, BuildKitBackend()),
                (oci_target, None, BuildahBackend()),
                ("warden/test", client, DockerBackend(client=client)),
                ("warden/test", None, None),
            ]
            for target, case_client, case_backend in cases:
                with pytest.raises(ValueError) as exc_info:
                    await spec.build(target, client=case_client, backend=case_backend)
                msg = str(exc_info.value)
                assert "build_token" in msg
                assert "to_dockerfile()" in msg
                assert "--secret" in msg

        assert client.images.registry_calls == []
        assert client.images.get_calls == []
        assert client.images.build_calls == []

    @pytest.mark.asyncio
    async def test_rejects_secret_mount_in_transitive_stages_before_io(self) -> None:
        builder = (
            ImageSpec.from_registry("node:22")
            .run_commands("make", mounts=[SecretMount("stage_token", required=True)])
            .with_stage("builder")
        )
        via_copy = ImageSpec.from_registry("nginx:alpine").copy_from_stage(
            builder, "/app/dist", "/srv/www"
        )
        via_from = ImageSpec.from_stage(builder).workdir("/app")

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("auto_detect_backend must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
        ):
            for spec in (via_copy, via_from):
                with pytest.raises(ValueError) as exc_info:
                    await spec.build("warden/app", client=None, backend=None)
                msg = str(exc_info.value)
                assert "stage_token" in msg
                assert "to_dockerfile()" in msg
                assert "--secret" in msg

    @pytest.mark.asyncio
    async def test_rejects_run_script_secret_mount_before_io(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04").run_script(
            "make\n", mounts=[SecretMount("script_token", required=True)]
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("auto_detect_backend must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(ValueError, match="script_token"),
        ):
            await spec.build("warden/app", client=None, backend=None)

    @pytest.mark.asyncio
    async def test_rejects_run_script_secret_mount_in_transitive_stages_before_io(self) -> None:
        builder = (
            ImageSpec.from_registry("node:22")
            .run_script("npm run build\n", mounts=[SecretMount("stage_token")])
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("nginx:alpine").copy_from_stage(
            builder, "/app/dist", "/srv/www"
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("auto_detect_backend must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(ValueError, match="stage_token"),
        ):
            await runtime.build("warden/app", client=None, backend=None)

    @pytest.mark.asyncio
    async def test_uv_sync_secret_mount_is_rejected_before_any_io_or_staging(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy("/nonexistent/app.py", "/app/app.py", content_hash="sha256:abc")
            .uv_sync(mounts=[SecretMount("build_token", required=True)])
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(ValueError, match=r"SecretMount\('build_token'\).*--secret"),
        ):
            await spec.build("warden/app", client=None, backend=BuildahBackend())

    @pytest.mark.asyncio
    async def test_pnpm_install_lockfile_secret_mount_is_rejected_before_any_io_or_staging(
        self,
    ) -> None:
        spec = (
            ImageSpec.from_registry("node:22-slim", pin_digest=False)
            .copy("/nonexistent/package.json", "/app/package.json", content_hash="sha256:abc")
            .pnpm_install_lockfile(mounts=[SecretMount("npm_token", required=True)])
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("open_docker_client must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(ValueError, match=r"SecretMount\('npm_token'\).*--secret"),
        ):
            await spec.build("warden/app", client=None, backend=BuildahBackend())

    @pytest.mark.asyncio
    async def test_run_script_secret_mount_stays_renderable_and_hashable(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).run_script(
            "make\n", mounts=[SecretMount("build_token", required=True)]
        )

        dockerfile = spec.to_dockerfile()
        assert "--mount=type=secret,id=build_token,required=true <<'EOF'" in dockerfile
        assert len(spec.content_hash(client=None)) == 64

        with pytest.raises(
            ValueError, match=r"run_script\(mounts=\[SecretMount.*requires BuildKit"
        ):
            spec.to_dockerfile(buildkit=False)

    @pytest.mark.asyncio
    async def test_rendering_hashing_and_digest_resolution_stay_available_for_secret_mounts(
        self,
    ) -> None:
        digest = _sha256_digest("ab")
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=True).run_commands(
            "make", mounts=[SecretMount("build_token", required=True)]
        )
        client = FakeDockerClient(registry_digests={"ubuntu:24.04": digest})

        resolved = await spec.resolve_digests(client=client)
        assert resolved == {"ubuntu:24.04": digest}

        dockerfile = spec.to_dockerfile(resolved_digests=resolved)
        assert f"FROM ubuntu:24.04@{digest}" in dockerfile
        assert "--mount=type=secret,id=build_token,required=true" in dockerfile
        assert len(spec.content_hash(resolved_digests=resolved)) == 64
        assert spec.tag("warden/app", resolved_digests=resolved).startswith("warden/app:sha-")

        with pytest.raises(ValueError, match=r"SecretMount.*requires BuildKit.*--secret"):
            spec.to_dockerfile(buildkit=False)
        with pytest.raises(ValueError, match=r"SecretMount.*requires BuildKit.*--secret"):
            spec.content_hash(client=None, buildkit=False)
        with pytest.raises(ValueError, match=r"SecretMount.*requires BuildKit.*--secret"):
            spec.tag("warden/app", client=None, buildkit=False)
        with pytest.raises(ValueError, match=r"SecretMount.*requires BuildKit.*--secret"):
            await spec.resolve_digests(client=client, buildkit=False)
