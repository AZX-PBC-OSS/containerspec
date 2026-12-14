"""Build invocation identity, stage targeting, cache-control, and pull-policy contract tests."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import logging
import tempfile
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest

from containerspec import (
    SPEC_LABEL,
    BindMount,
    BuildahBackend,
    BuildError,
    BuildKitBackend,
    BuildTarget,
    BuiltImage,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfsTarget,
    ImageSpec,
    OciArtifact,
    OciTarget,
    PushedImage,
    RegistryTarget,
    SecretMount,
    SpecValidationError,
)
from containerspec.targets import _PushedImageMetadata
from tests.conftest import (
    OCI_ARCHIVE_BYTES,
    FakeBackend,
    FakeDockerClient,
    _sha256_digest,
    docker_cache_hit_client,
    log_records,
    make_proc,
    record_local_image,
    write_artifact_sidecar,
    write_oci_archive,
)


def _multi_stage_spec() -> ImageSpec:
    """A spec whose ``builder`` stage differs from the final runtime stage."""
    builder = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        .user(uid=1000, gid=1000, name="app")
        .with_stage("builder")
    )
    return ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
        builder, "/app", "/app"
    )


def _copy_parents_spec() -> ImageSpec:
    """A spec whose only copy layer preserves its relative parent directories."""
    return ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
        "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
    )


def _copy_parents_stage_spec() -> ImageSpec:
    """A spec whose parent-preserving copy lives in a transitive stage."""
    assets = (
        ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        .copy("packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True)
        .with_stage("assets")
    )
    return ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
        assets, "/app", "/app"
    )


def _spec_with_unreachable_local_sources(tmp_path: Path) -> ImageSpec:
    """A ``builder`` stage plus a runtime stage whose local sources are absent from disk."""
    builder = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        .workdir("/build")
        .with_stage("builder")
    )
    return (
        ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        .copy_from_stage(builder, "/out", "/out")
        .copy(str(tmp_path / "missing-artifact.txt"), "/app/", content_hash=_sha256_digest("ab"))
        .run_commands(
            "make install",
            mounts=[
                BindMount(
                    "/mnt/deps",
                    source=str(tmp_path / "missing-deps"),
                    content_hash=_sha256_digest("cd"),
                )
            ],
        )
    )


def _spec_with_unreachable_copy_parents() -> ImageSpec:
    """A ``builder`` stage plus a runtime stage whose parent-preserving copy is downstream."""
    builder = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        .workdir("/build")
        .with_stage("builder")
    )
    return (
        ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        .copy_from_stage(builder, "/out", "/out")
        .copy("packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True)
    )


def _buildah_recording(observed: list[tuple[tuple[str, ...], str | None]]) -> Any:
    """A subprocess double that records each argv, its staged Dockerfile, and writes the archive.

    Buildah receives the Dockerfile as its own ``-f`` file rather than from the
    context, so the recorded text is what the backend actually builds.
    """

    def run(*cmd: str, **_kwargs: Any) -> Any:
        dockerfile = (
            Path(cmd[cmd.index("-f") + 1]).read_text(encoding="utf-8") if "bud" in cmd else None
        )
        if "push" in cmd:
            destination = next(arg for arg in cmd if arg.startswith("oci-archive:"))
            Path(destination.removeprefix("oci-archive:")).write_bytes(b"oci-tar")
        observed.append((cmd, dockerfile))
        return make_proc()

    return run


_PUSH_DIGEST = _sha256_digest("cd")
_PUSHED_IMAGE_INDEX = "application/vnd.oci.image.index.v1+json"
_PUSHED_DOCKER_V2 = "application/vnd.docker.distribution.manifest.v2+json"
_PUSHED_METADATA = _PushedImageMetadata(digest=_PUSH_DIGEST)


async def _write_registry_metadata(**call: Any) -> None:
    """Write the Buildx metadata record a successful registry push leaves behind."""
    await asyncio.to_thread(
        Path(call["metadata_file"]).write_text,
        json.dumps({"containerimage.digest": _PUSH_DIGEST}),
        encoding="utf-8",
    )


def _registry_metadata_with_media_type(media_type: str) -> Any:
    """Return a metadata writer reporting ``media_type`` for the pushed manifest."""

    async def write(**call: Any) -> None:
        await asyncio.to_thread(
            Path(call["metadata_file"]).write_text,
            json.dumps(
                {
                    "containerimage.digest": _PUSH_DIGEST,
                    "containerimage.descriptor": {"mediaType": media_type},
                }
            ),
            encoding="utf-8",
        )

    return write


class TestBuildInvocationIdentity:
    @pytest.mark.asyncio
    async def test_external_caches_do_not_change_the_image_tag(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        client = FakeDockerClient()

        with patch(
            "containerspec.backends.asyncio.create_subprocess_exec",
            side_effect=lambda *_args, **_kwargs: make_proc(),
        ) as execute:
            plain = await spec.build("warden/test", client=client, backend=BuildKitBackend())
            with_caches = await spec.build(
                "warden/test",
                client=client,
                backend=BuildKitBackend(
                    cache_from=("type=local,src=/tmp/cache",),
                    cache_to=("type=local,dest=/tmp/cache",),
                ),
            )

        assert with_caches.tag == plain.tag
        assert execute.await_count == 2

    @pytest.mark.asyncio
    async def test_runtime_labels_only_change_reuses_the_cached_image(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        client = FakeDockerClient()

        async def record_image(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:built-image")

        backend = FakeBackend(on_export=record_image)
        first = await spec.build(
            DockerTarget("warden/test", labels={"com.example.ci": "123"}),
            client=client,
            backend=backend,
        )
        second = await spec.build(
            DockerTarget("warden/test", labels={"com.example.ci": "456"}),
            client=client,
            backend=backend,
        )

        assert second.tag == first.tag
        assert first.cached is False
        assert second.cached is True
        assert len(backend.calls) == 1

    @pytest.mark.asyncio
    async def test_build_args_platform_and_spec_label_share_one_invocation_identity(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        client = FakeDockerClient()
        backend = FakeBackend()
        invocation = {"build_args": {"GREETING": "hello"}, "platform": "linux/amd64"}
        expected_tag = spec.tag("warden/test", client=client, **invocation)

        result = await spec.build("warden/test", client=client, backend=backend, **invocation)

        call = backend.calls[0]
        assert result.tag == expected_tag
        assert call["build_args"] == {"GREETING": "hello"}
        assert call["platform"] == "linux/amd64"
        spec_label = json.loads(call["labels"][SPEC_LABEL])
        assert spec_label["build_args"] == {
            "GREETING": f"sha256:{hashlib.sha256(b'hello').hexdigest()}"
        }
        assert spec_label["platform"] == "linux/amd64"
        # Raw values never reach the persisted canonical label.
        assert "hello" not in call["labels"][SPEC_LABEL]

    @pytest.mark.asyncio
    async def test_build_args_are_fingerprinted_in_artifact_sidecars(self, tmp_path: Path) -> None:
        secret = "sidecar-build-secret"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        oci_path = tmp_path / "app.tar"
        backend = FakeBackend(on_export=write_oci_archive)

        artifact = await spec.build(
            OciTarget(path=str(oci_path)),
            backend=backend,
            build_args={"BUILD_TOKEN": secret},
        )

        sidecar_text = await asyncio.to_thread(Path(f"{oci_path}.containerspec.json").read_text)
        sidecar = json.loads(sidecar_text)
        assert sidecar["spec"]["build_args"] == {
            "BUILD_TOKEN": f"sha256:{hashlib.sha256(secret.encode()).hexdigest()}"
        }
        assert secret not in sidecar_text
        assert artifact.hash == spec.content_hash(build_args={"BUILD_TOKEN": secret})[:16]

    @pytest.mark.asyncio
    async def test_default_build_omits_absent_invocation_options(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        backend = FakeBackend()

        await spec.build("warden/test", client=FakeDockerClient(), backend=backend)

        call = backend.calls[0]
        for key in ("build_args", "platform", "target_stage", "no_cache", "no_cache_filter"):
            assert key not in call

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("syntax", "expected_header"),
        [
            pytest.param(
                "docker/dockerfile:1.10", "# syntax=docker/dockerfile:1.10\n", id="custom"
            ),
            pytest.param(None, None, id="omitted"),
        ],
    )
    async def test_syntax_stages_the_dockerfile_the_tag_was_computed_for(
        self, syntax: str | None, expected_header: str | None
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")
        client = FakeDockerClient()
        backend = FakeBackend()
        expected_tag = spec.tag("warden/test", client=client, syntax=syntax)

        result = await spec.build("warden/test", client=client, backend=backend, syntax=syntax)

        dockerfile = backend.calls[0]["dockerfile"]
        if expected_header is None:
            assert "# syntax=" not in dockerfile
        else:
            assert dockerfile.startswith(expected_header)
        assert result.tag == expected_tag
        assert result.tag != spec.tag("warden/test", client=client)

    @pytest.mark.asyncio
    async def test_resolved_digests_alongside_client_pin_rendering_without_registry_lookup(
        self,
    ) -> None:
        digest = _sha256_digest("11")
        resolved = {"python:3.12-slim": digest}
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client = FakeDockerClient(registry_error=AssertionError("get_registry_data must not run"))
        backend = FakeBackend()
        expected_tag = spec.tag("warden/test", resolved_digests=resolved)

        result = await spec.build(
            "warden/test", client=client, backend=backend, resolved_digests=resolved
        )

        assert result.tag == expected_tag
        assert client.images.registry_calls == []
        assert f"FROM python:3.12-slim@{digest}\n" in backend.calls[0]["dockerfile"]

    @pytest.mark.asyncio
    async def test_resolved_digests_and_client_work_together_with_docker_backend(self) -> None:
        digest = _sha256_digest("22")
        resolved = {"python:3.12-slim": digest}
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client = FakeDockerClient(registry_error=AssertionError("get_registry_data must not run"))
        backend = DockerBackend(client=client)
        expected_tag = spec.tag("warden/test", resolved_digests=resolved, buildkit=False)

        result = await spec.build(
            "warden/test", client=client, backend=backend, resolved_digests=resolved
        )

        assert result.tag == expected_tag
        assert client.images.registry_calls == []
        (build_call,) = client.images.build_calls
        assert f"FROM python:3.12-slim@{digest}\n".encode() in build_call["fileobj"].getvalue()

    @pytest.mark.asyncio
    async def test_incomplete_resolved_digests_fail_after_the_backend_is_known(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        detected = FakeBackend()

        with (
            patch("containerspec._build.auto_detect_backend", return_value=detected) as detect,
            pytest.raises(ValueError, match="missing digest"),
        ):
            await spec.build("warden/test", client=FakeDockerClient(), resolved_digests={})

        assert detect.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("kwargs", "error"),
        [
            pytest.param({"build_args": ["A=1"]}, TypeError, id="build-args-shape"),
            pytest.param(
                {"build_args": {"TOKEN": "line\nbreak"}}, ValueError, id="build-arg-value"
            ),
            pytest.param({"platform": "linux"}, ValueError, id="platform"),
            pytest.param({"syntax": "bad\nsyntax"}, ValueError, id="syntax"),
            pytest.param({"pull": "yes"}, ValueError, id="pull"),
            pytest.param({"target_stage": "missing"}, ValueError, id="unknown-stage"),
            pytest.param({"no_cache": "yes"}, ValueError, id="no-cache-not-bool"),
            pytest.param({"no_cache_filter": "builder"}, TypeError, id="filter-bare-str"),
            pytest.param(
                {"no_cache": True, "no_cache_filter": ("builder",)},
                ValueError,
                id="whole-build-with-filter",
            ),
            pytest.param(
                {"resolved_digests": {"python:3.12-slim": "not-a-digest"}},
                ValueError,
                id="resolved-digest",
            ),
            pytest.param(
                {"resolved_digests": ["python:3.12-slim"]}, ValueError, id="resolved-shape"
            ),
        ],
    )
    async def test_invalid_invocation_options_fail_before_daemon_or_backend_work(
        self, kwargs: dict[str, Any], error: type[Exception]
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)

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
            pytest.raises(error),
        ):
            await spec.build("warden/test", client=None, backend=None, **kwargs)


class TestBuildPullPolicy:
    @pytest.mark.asyncio
    async def test_pinned_stage_parent_does_not_force_a_pull(self) -> None:
        client = FakeDockerClient(registry_digests={"python:3.12": _sha256_digest("ab")})
        stage = ImageSpec.from_registry("python:3.12", pin_digest=True).with_stage("base")
        spec = ImageSpec.from_stage(stage).workdir("/app")
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        assert backend.calls[0]["pull"] is False

    @pytest.mark.asyncio
    async def test_pinned_final_stage_with_an_unpinned_builder_pulls(self) -> None:
        client = FakeDockerClient(registry_digests={"nginx:alpine": _sha256_digest("cd")})
        builder = ImageSpec.from_registry("python:3.12", pin_digest=False).with_stage("builder")
        spec = ImageSpec.from_registry("nginx:alpine", pin_digest=True).copy_from_stage(
            builder, "/out", "/out"
        )
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        assert backend.calls[0]["pull"] is True

    @pytest.mark.asyncio
    async def test_daemonless_target_with_floating_tag_and_default_pin_digest_pulls(
        self, tmp_path: Path
    ) -> None:
        """Daemonless builds cannot resolve digests, so a floating tag still requires pull=True."""
        spec = ImageSpec.from_registry("python:3.12")
        target = OciTarget(path=str(tmp_path / "app.oci.tar"))
        backend = FakeBackend(on_export=write_oci_archive)

        await spec.build(target, backend=backend)

        assert backend.calls[0]["pull"] is True

    @pytest.mark.asyncio
    async def test_pinned_parent_with_unpinned_stage_child_does_not_pull(self) -> None:
        """A stage-derived child with pin_digest=False and no external refs has nothing to pull."""
        client = FakeDockerClient(registry_digests={"python:3.12": _sha256_digest("ab")})
        parent = ImageSpec.from_registry("python:3.12", pin_digest=True).with_stage("base")
        spec = ImageSpec.from_stage(parent, pin_digest=False).workdir("/app")
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        assert backend.calls[0]["pull"] is False

    @pytest.mark.asyncio
    async def test_daemonless_target_with_a_digest_pinned_base_does_not_pull(
        self, tmp_path: Path
    ) -> None:
        """An already digest-pinned base renders nothing left to refresh."""
        spec = ImageSpec.from_registry(f"python:3.12@{_sha256_digest('ef')}")
        target = OciTarget(path=str(tmp_path / "app.oci.tar"))
        backend = FakeBackend(on_export=write_oci_archive)

        await spec.build(target, backend=backend)

        assert backend.calls[0]["pull"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("uv_digest", "expected_pull"),
        [
            pytest.param(None, True, id="tag-only"),
            pytest.param(_sha256_digest("ab"), False, id="explicit-digest"),
        ],
    )
    async def test_daemonless_custom_uv_pull_policy_follows_rendered_reference(
        self, tmp_path: Path, uv_digest: str | None, expected_pull: bool
    ) -> None:
        """A custom uv image pulls iff its emitted reference lacks a digest."""
        spec = ImageSpec.from_registry(f"python:3.12@{_sha256_digest('ef')}").add_python(
            "3.12", uv_version="0.14.0", uv_digest=uv_digest
        )
        target = OciTarget(path=str(tmp_path / "app.oci.tar"))
        backend = FakeBackend(on_export=write_oci_archive)

        await spec.build(target, backend=backend)

        call = backend.calls[0]
        assert call["pull"] is expected_pull
        uv_ref = "ghcr.io/astral-sh/uv:0.14.0"
        if uv_digest is not None:
            uv_ref = f"{uv_ref}@{uv_digest}"
        assert f"COPY --from={uv_ref} /uv /uvx /bin/" in call["dockerfile"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("image", "expected_pull"),
        [
            pytest.param("ghcr.io/example/tool:1.2", True, id="tag-only"),
            pytest.param(
                f"ghcr.io/example/tool:1.2@{_sha256_digest('cd')}", False, id="explicit-digest"
            ),
        ],
    )
    async def test_stage_child_pull_policy_follows_external_layer_reference(
        self, image: str, expected_pull: bool
    ) -> None:
        """An external layer reference pulls iff its emitted reference lacks a digest."""
        client = FakeDockerClient(registry_digests={"python:3.12": _sha256_digest("ab")})
        parent = ImageSpec.from_registry("python:3.12", pin_digest=True).with_stage("base")
        spec = ImageSpec.from_stage(parent, pin_digest=False).copy_from_image(
            image, "/tool", "/usr/local/bin/tool"
        )
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        call = backend.calls[0]
        assert call["pull"] is expected_pull
        assert f"COPY --from={image} /tool /usr/local/bin/tool" in call["dockerfile"]

    @pytest.mark.asyncio
    async def test_shared_base_tag_only_in_one_stage_still_pulls(self) -> None:
        """A base pinned for the builder renders tag-only for the unpinned final stage."""
        client = FakeDockerClient(registry_digests={"python:3.12": _sha256_digest("ab")})
        builder = ImageSpec.from_registry("python:3.12", pin_digest=True).with_stage("builder")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy_from_stage(
            builder, "/out", "/out"
        )
        backend = FakeBackend()

        await spec.build("warden/test", client=client, backend=backend)

        assert backend.calls[0]["pull"] is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "pull", "expected"),
        [
            pytest.param("nginx:alpine", False, False, id="forced-off"),
            pytest.param(f"nginx:alpine@{_sha256_digest('ab')}", True, True, id="forced-on"),
        ],
    )
    async def test_pull_overrides_the_default_policy_without_changing_the_tag(
        self, base: str, pull: bool, expected: bool
    ) -> None:
        spec = ImageSpec.from_registry(base, pin_digest=False)
        client = FakeDockerClient()
        backend = FakeBackend()
        expected_tag = spec.tag("warden/test", client=client)

        result = await spec.build("warden/test", client=client, backend=backend, pull=pull)

        assert backend.calls[0]["pull"] is expected
        assert result.tag == expected_tag


class TestTargetStageBuild:
    @pytest.mark.asyncio
    async def test_targeted_build_shares_the_targeted_stage_tag(self) -> None:
        spec = _multi_stage_spec()
        client = FakeDockerClient()
        backend = FakeBackend()
        expected_tag = spec.tag("warden/test", client=client, target_stage="builder")

        result = await spec.build(
            "warden/test", client=client, backend=backend, target_stage="BUILDER"
        )

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        assert result.tag != spec.tag("warden/test", client=client)
        # The backend receives the declared spelling, not the caller's casing, and
        # only the reachable subgraph renders: the runtime stage is never emitted.
        assert backend.calls[0]["target_stage"] == "builder"
        from_lines = [
            line for line in backend.calls[0]["dockerfile"].splitlines() if line.startswith("FROM ")
        ]
        assert from_lines == ["FROM python:3.12-slim AS builder"]

    @pytest.mark.asyncio
    async def test_targeted_build_accepts_pins_scoped_to_reachable_refs(self) -> None:
        builder = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).with_stage("builder")
        worker = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("worker")
        spec = (
            ImageSpec.from_registry("golang:1.23", pin_digest=True, stage_name="runtime")
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )
        pins = {"python:3.12-slim": _sha256_digest("11")}

        result = await spec.build(
            "warden/test",
            client=FakeDockerClient(),
            backend=FakeBackend(),
            target_stage="builder",
            resolved_digests=pins,
        )

        assert isinstance(result, BuiltImage)
        assert result.tag == spec.tag(
            "warden/test", client=None, target_stage="builder", resolved_digests=pins
        )
        # The same mapping is incomplete for the untargeted full graph.
        with pytest.raises(SpecValidationError, match="missing digest"):
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(),
                resolved_digests=pins,
            )

    @pytest.mark.asyncio
    async def test_targeted_build_resolves_reachable_ancestor_refs_only(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=True).with_stage("base")
        builder = ImageSpec.from_stage(base).with_stage("builder")
        worker = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("worker")
        spec = (
            ImageSpec.from_registry("golang:1.23", pin_digest=True)
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )
        pins = {"alpine:3.20": _sha256_digest("11")}
        client = FakeDockerClient(registry_digests=pins)
        backend = FakeBackend()

        result = await spec.build(
            "warden/test", client=client, backend=backend, target_stage="builder"
        )

        assert isinstance(result, BuiltImage)
        assert client.images.registry_calls == ["alpine:3.20"]
        assert result.tag == spec.tag(
            "warden/test", client=None, target_stage="builder", resolved_digests=pins
        )
        from_lines = [
            line for line in backend.calls[0]["dockerfile"].splitlines() if line.startswith("FROM ")
        ]
        assert from_lines == [
            f"FROM alpine:3.20@{pins['alpine:3.20']} AS base",
            "FROM base AS builder",
        ]

    @pytest.mark.asyncio
    async def test_targeted_build_scopes_pull_to_reachable_external_refs(self) -> None:
        builder = ImageSpec.from_registry(
            f"python:3.12-slim@{_sha256_digest('ab')}", pin_digest=False
        ).with_stage("builder")
        worker = ImageSpec.from_registry("node:22-slim", pin_digest=False).with_stage("worker")
        spec = (
            ImageSpec.from_registry(
                f"alpine:3.20@{_sha256_digest('cd')}", pin_digest=False, stage_name="runtime"
            )
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )

        targeted = FakeBackend()
        await spec.build(
            "warden/test", client=FakeDockerClient(), backend=targeted, target_stage="builder"
        )
        untargeted = FakeBackend()
        await spec.build("warden/test", client=FakeDockerClient(), backend=untargeted)

        assert targeted.calls[0]["pull"] is False
        assert untargeted.calls[0]["pull"] is True

    @pytest.mark.asyncio
    async def test_targeted_filtered_build_reaches_the_buildx_argv(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("Base")
        builder = ImageSpec.from_stage(base).with_stage("Builder")
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/out", "/out"
        )

        with patch(
            "containerspec.backends.asyncio.create_subprocess_exec",
            side_effect=lambda *_args, **_kwargs: make_proc(),
        ) as execute:
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                target_stage="builder",
                no_cache_filter=("BASE", "builder"),
            )

        (call,) = execute.call_args_list
        cmd = list(call.args)
        assert cmd[:3] == ["docker", "buildx", "build"]
        assert cmd[cmd.index("--target") + 1] == "Builder"
        filter_indices = [index for index, arg in enumerate(cmd) if arg == "--no-cache-filter"]
        assert [cmd[index + 1] for index in filter_indices] == ["Base", "Builder"]
        assert "--no-cache" not in cmd

    @pytest.mark.asyncio
    async def test_cache_controls_do_not_change_the_tag(self) -> None:
        spec = _multi_stage_spec()
        client = FakeDockerClient()
        expected_tag = spec.tag("warden/test", client=client, target_stage="builder")

        async def build_with(**controls: Any) -> BuiltImage:
            result = await spec.build(
                "warden/test",
                client=client,
                backend=FakeBackend(),
                target_stage="builder",
                **controls,
            )
            assert isinstance(result, BuiltImage)
            return result

        rebuilt = await build_with(no_cache=True)
        filtered = await build_with(no_cache_filter=("builder",))

        assert rebuilt.tag == expected_tag
        assert filtered.tag == expected_tag

    @pytest.mark.asyncio
    async def test_docker_backend_targeting_and_cache_bypass_use_portable_identity(self) -> None:
        spec = _multi_stage_spec()
        client = FakeDockerClient()
        backend = DockerBackend(client=client)
        expected_tag = spec.tag(
            "warden/test", client=client, buildkit=False, target_stage="builder"
        )

        result = await spec.build(
            "warden/test",
            client=client,
            backend=backend,
            target_stage="BUILDER",
            no_cache=True,
        )

        assert isinstance(result, BuiltImage)
        assert result.tag == expected_tag
        assert result.cached is False
        assert (result.uid, result.hf_home) == (1000, "/home/app/.cache/huggingface")
        (build_call,) = client.images.build_calls
        assert build_call["target"] == "builder"
        assert build_call["nocache"] is True
        assert b"# syntax=" not in build_call["fileobj"].getvalue()

    @pytest.mark.asyncio
    async def test_targeted_build_enriches_from_the_selected_stage(self) -> None:
        spec = _multi_stage_spec()

        targeted = await spec.build(
            "warden/test", client=FakeDockerClient(), backend=FakeBackend(), target_stage="builder"
        )
        untargeted = await spec.build(
            "warden/test", client=FakeDockerClient(), backend=FakeBackend()
        )

        assert isinstance(targeted, BuiltImage)
        assert isinstance(untargeted, BuiltImage)
        assert (targeted.uid, targeted.hf_home) == (1000, "/home/app/.cache/huggingface")
        assert (untargeted.uid, untargeted.hf_home) == (0, "/root/.cache/huggingface")

    @pytest.mark.asyncio
    async def test_targeted_cache_hit_enriches_from_the_selected_stage(self) -> None:
        spec = _multi_stage_spec()
        client = docker_cache_hit_client(
            spec,
            image_id="sha256:targeted-image",
            target_stage="builder",
        )
        backend = FakeBackend()

        result = await spec.build(
            "warden/test", client=client, backend=backend, target_stage="BUILDER"
        )

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        assert result.digest == "sha256:targeted-image"
        assert (result.uid, result.hf_home) == (1000, "/home/app/.cache/huggingface")
        assert backend.calls == []

    @pytest.mark.asyncio
    async def test_selected_stage_enrichment_follows_its_from_stage_parent(self) -> None:
        base = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=2000, gid=2000, name="svc")
            .with_stage("base")
        )
        builder = ImageSpec.from_stage(base).with_stage("builder")
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        result = await spec.build(
            "warden/test", client=FakeDockerClient(), backend=FakeBackend(), target_stage="builder"
        )

        assert isinstance(result, BuiltImage)
        assert result.uid == 2000
        assert result.hf_home == "/home/svc/.cache/huggingface"

    @pytest.mark.asyncio
    async def test_targeting_the_root_stage_alias_enriches_from_the_root_spec(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False, stage_name="runtime").user(
            uid=1000, gid=1000, name="app"
        )
        client = FakeDockerClient()

        result = await spec.build(
            "warden/test", client=client, backend=FakeBackend(), target_stage="Runtime"
        )

        assert isinstance(result, BuiltImage)
        assert result.uid == 1000
        assert result.hf_home == "/home/app/.cache/huggingface"
        assert result.tag == spec.tag("warden/test", client=client, target_stage="runtime")

    @pytest.mark.asyncio
    async def test_target_stage_is_reported_on_build_start(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _multi_stage_spec()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(),
                target_stage="builder",
            )

        (start,) = log_records(caplog, "containerspec.build.start")
        assert getattr(start, "target_stage", None) == "builder"
        # The reported base is the built stage's, not the runtime stage's.
        assert getattr(start, "base", None) == "python:3.12-slim"

    @pytest.mark.asyncio
    async def test_target_stage_is_reported_on_build_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _multi_stage_spec()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="builder export failed"),
        ):
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(error=RuntimeError("builder export failed")),
                target_stage="builder",
            )

        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed, "target_stage", None) == "builder"

    @pytest.mark.asyncio
    async def test_target_stage_is_forwarded_to_staging_only_when_selected(
        self, tmp_path: Path
    ) -> None:
        spec = _multi_stage_spec()
        staging_calls: list[dict[str, Any]] = []

        def stage(*_args: Any, **kwargs: Any) -> tuple[str, str]:
            staging_calls.append(kwargs)
            context_dir = tempfile.mkdtemp(prefix="containerspec-context-", dir=tmp_path)
            return context_dir, "FROM alpine:3.20\n"

        with patch.object(ImageSpec, "_prepare_build_context", autospec=True, side_effect=stage):
            await spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())
            await spec.build(
                "warden/test",
                client=FakeDockerClient(),
                backend=FakeBackend(),
                target_stage="BUILDER",
            )

        untargeted_call, targeted_call = staging_calls
        # The option is omitted at its default, so a staging hook written before
        # stage targeting keeps its signature on untargeted builds.
        assert "target_stage" not in untargeted_call
        assert targeted_call["target_stage"] == "builder"

    @pytest.mark.asyncio
    async def test_targeted_build_skips_unreachable_local_sources(self, tmp_path: Path) -> None:
        spec = _spec_with_unreachable_local_sources(tmp_path)

        result = await spec.build(
            "warden/test",
            client=FakeDockerClient(),
            backend=FakeBackend(),
            target_stage="builder",
        )

        assert isinstance(result, BuiltImage)
        # The same sources are read, and fail, when the runtime stage is reachable.
        with pytest.raises(FileNotFoundError, match=r"missing-artifact\.txt"):
            await spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())

    @pytest.mark.asyncio
    async def test_unreachable_secret_mount_does_not_fail_a_targeted_build(self) -> None:
        builder = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).with_stage(
            "builder"
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder, "/out", "/out")
            .run_commands("cat /run/secrets/token", mounts=[SecretMount("token")])
        )

        result = await spec.build(
            "warden/test",
            client=FakeDockerClient(),
            backend=FakeBackend(),
            target_stage="builder",
        )

        assert isinstance(result, BuiltImage)
        with pytest.raises(SpecValidationError, match="SecretMount"):
            await spec.build("warden/test", client=FakeDockerClient(), backend=FakeBackend())

    @pytest.mark.asyncio
    async def test_unreachable_copy_parents_does_not_promote_the_targeted_syntax(self) -> None:
        spec = _spec_with_unreachable_copy_parents()
        backend = FakeBackend()

        await spec.build(
            "warden/test", client=FakeDockerClient(), backend=backend, target_stage="builder"
        )

        # Promotion follows the emitted stages, and the parents copy renders none of them.
        assert "# syntax=docker/dockerfile:1.7" in backend.calls[0]["dockerfile"]
        assert "docker/dockerfile:1.20" not in backend.calls[0]["dockerfile"]

    @pytest.mark.asyncio
    async def test_unreachable_copy_parents_does_not_fail_a_targeted_docker_build(self) -> None:
        spec = _spec_with_unreachable_copy_parents()
        client = FakeDockerClient()

        # A portable backend would reject the runtime stage's ``COPY --parents`` if
        # the unreachable stage were still part of the build.
        result = await spec.build(
            "warden/test",
            client=client,
            backend=DockerBackend(client=client),
            target_stage="builder",
        )

        assert isinstance(result, BuiltImage)
        assert client.images.build_calls[0]["target"] == "builder"

    @pytest.mark.asyncio
    async def test_portable_targeting_ignores_only_unreachable_buildkit_mounts(self) -> None:
        builder = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).with_stage(
            "builder"
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, stage_name="runtime")
            .copy_from_stage(builder, "/out", "/out")
            .run_commands(
                "cat /assets",
                mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")],
            )
        )
        client = FakeDockerClient()
        backend = DockerBackend(client=client)

        result = await spec.build(
            "warden/test", client=client, backend=backend, target_stage="builder"
        )

        assert isinstance(result, BuiltImage)
        assert client.images.build_calls[0]["target"] == "builder"
        with pytest.raises(SpecValidationError, match=r"BindMount.*requires BuildKit"):
            await spec.build("warden/test", client=client, backend=backend, target_stage="runtime")
        assert len(client.images.build_calls) == 1

    @pytest.mark.asyncio
    async def test_unreachable_copy_parents_does_not_fail_a_targeted_buildah_build(
        self, tmp_path: Path
    ) -> None:
        spec = _spec_with_unreachable_copy_parents()
        observed: list[tuple[tuple[str, ...], str | None]] = []

        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=_buildah_recording(observed),
            ),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
        ):
            await spec.build(
                OciTarget(path=str(tmp_path / "builder.oci.tar")),
                backend=BuildahBackend(),
                target_stage="builder",
            )

        (bud_cmd, dockerfile) = observed[0]
        assert bud_cmd[bud_cmd.index("--target") + 1] == "builder"
        assert dockerfile is not None
        from_lines = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
        assert from_lines == ["FROM python:3.12-slim AS builder"]

        # The same spec fails closed on Buildah once the parent-preserving copy is reachable.
        with pytest.raises(SpecValidationError, match=r"Copy\(parents=True\)"):
            await spec.build(
                OciTarget(path=str(tmp_path / "runtime.oci.tar")), backend=BuildahBackend()
            )

    @pytest.mark.asyncio
    async def test_unreachable_no_cache_filter_stage_fails_before_any_io(self) -> None:
        spec = _multi_stage_spec()
        client = FakeDockerClient(
            registry_error=AssertionError("digest resolution must not run"),
        )

        with (
            patch("containerspec._build.open_docker_client", return_value=client) as open_client,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(
                SpecValidationError,
                match=("Unknown no_cache_filter stage 'runtime'; available stages: builder"),
            ),
        ):
            await spec.build(
                "warden/test",
                client=None,
                backend=BuildKitBackend(),
                target_stage="builder",
                no_cache_filter=("runtime",),
            )

        open_client.assert_not_called()
        assert client.images.registry_calls == []
        assert client.images.get_calls == []

    @pytest.mark.asyncio
    async def test_unreachable_no_cache_filter_stage_fails_before_backend_detection(self) -> None:
        spec = _multi_stage_spec()

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("backend detection must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="Unknown no_cache_filter stage 'runtime'"),
        ):
            await spec.build(
                "warden/test",
                target_stage="builder",
                no_cache_filter=("runtime",),
            )

    @pytest.mark.asyncio
    async def test_cache_filter_validation_precedes_reachable_secret_rejection(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .run_commands("cat /run/secrets/token", mounts=[SecretMount("token")])
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/out", "/out"
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="Unknown no_cache_filter stage 'runtime'"),
        ):
            await spec.build(
                "warden/test",
                backend=BuildKitBackend(),
                target_stage="builder",
                no_cache_filter=("runtime",),
            )

    @pytest.mark.asyncio
    async def test_targeted_build_suppresses_the_selected_specs_inner_stage_alias(self) -> None:
        ancestor = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("internal")
        inner = ImageSpec(
            base="python:3.12-slim",
            pin_digest=False,
            stages=(ancestor,),
            stage_name="internal",
        )
        builder = inner.with_stage("builder")
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/build", "/build"
        )

        backend = FakeBackend()
        result = await spec.build(
            "warden/test", client=FakeDockerClient(), backend=backend, target_stage="builder"
        )

        assert isinstance(result, BuiltImage)
        assert result.tag == spec.tag("warden/test", client=None, target_stage="builder")
        from_lines = [
            line for line in backend.calls[0]["dockerfile"].splitlines() if line.startswith("FROM ")
        ]
        assert from_lines == [
            "FROM alpine:3.20 AS internal",
            "FROM python:3.12-slim AS builder",
        ]

    @pytest.mark.asyncio
    async def test_targeted_build_rejects_a_conflicting_full_graph_before_io(self) -> None:
        shared_a = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("curl")
            .with_stage("shared")
        )
        shared_b = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "shared"
        )
        target = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("target")
        spec = replace(
            ImageSpec.from_registry("alpine:3.20", pin_digest=False),
            stages=(shared_a, shared_b, target),
        )
        client = FakeDockerClient(
            registry_error=AssertionError("digest resolution must not run"),
        )

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name"):
            await spec.build(
                "warden/test", client=client, backend=FakeBackend(), target_stage="target"
            )

        assert client.images.registry_calls == []


class TestBuildCacheBypass:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("controls", "reason"),
        [
            pytest.param({"no_cache": True}, "no_cache", id="whole-build"),
            pytest.param({"no_cache_filter": ("builder",)}, "no_cache_filter", id="stage-filter"),
        ],
    )
    async def test_cache_controls_bypass_the_local_target_cache(
        self,
        caplog: pytest.LogCaptureFixture,
        controls: dict[str, Any],
        reason: str,
    ) -> None:
        spec = _multi_stage_spec()
        tag = spec.tag("warden/test")
        client = FakeDockerClient(local_images={tag: "sha256:warm-image"})

        async def export_fresh(**call: Any) -> None:
            client.images.local_images[str(call["tag"])] = "sha256:fresh-image"

        backend = FakeBackend(on_export=export_fresh)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build("warden/test", client=client, backend=backend, **controls)

        assert isinstance(result, BuiltImage)
        assert result.cached is False
        assert result.digest == "sha256:fresh-image"
        assert len(backend.calls) == 1
        # The sole image read is the post-export digest lookup, not a cache probe.
        assert client.images.get_calls == [tag]
        if reason == "no_cache":
            assert backend.calls[0]["no_cache"] is True
        else:
            assert backend.calls[0]["no_cache_filter"] == ("builder",)
        (bypassed,) = log_records(caplog, "containerspec.build.cache_bypassed")
        assert getattr(bypassed, "hash", None) == tag.split("sha-")[-1]
        assert getattr(bypassed, "reason", None) == reason
        assert log_records(caplog, "containerspec.build.cache_hit") == []
        assert log_records(caplog, "containerspec.build.cache_miss") == []

    @pytest.mark.parametrize("attach_spec_label", [True, False])
    @pytest.mark.asyncio
    async def test_explicit_docker_tag_bypasses_the_local_target_cache(
        self, caplog: pytest.LogCaptureFixture, attach_spec_label: bool
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient(
            local_images={"warden/test:dev": "sha256:stale-image"},
            local_image_labels={"warden/test:dev": {SPEC_LABEL: spec._canonical_json(client=None)}},
        )
        backend = FakeBackend()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                DockerTarget("warden/test", tag="dev", attach_spec_label=attach_spec_label),
                client=client,
                backend=backend,
            )

        assert isinstance(result, BuiltImage)
        assert result.tag == "warden/test:dev"
        assert result.tag != spec.tag("warden/test", client=client)
        assert result.cached is False
        assert backend.calls[0]["tag"] == "warden/test:dev"
        (bypassed,) = log_records(caplog, "containerspec.build.cache_bypassed")
        assert getattr(bypassed, "reason", None) == "explicit_tag"
        assert log_records(caplog, "containerspec.build.cache_hit") == []
        # The only daemon read is the advisory post-export digest lookup.
        assert client.images.get_calls == ["warden/test:dev"]

    @pytest.mark.asyncio
    async def test_no_cache_with_an_explicit_tag_reports_both_bypass_reasons(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()
        backend = FakeBackend()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(
                DockerTarget("warden/test", tag="dev"),
                client=client,
                backend=backend,
                no_cache=True,
            )

        (bypassed,) = log_records(caplog, "containerspec.build.cache_bypassed")
        assert getattr(bypassed, "reason", None) == "no_cache+explicit_tag"
        assert backend.calls[0]["no_cache"] is True

    @pytest.mark.asyncio
    async def test_explicit_tag_exports_fresh_on_every_build(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        client = FakeDockerClient()

        async def record_export(**call: object) -> None:
            record_local_image(client, call, image_id="sha256:fresh-image")

        backend = FakeBackend(on_export=record_export)
        target = DockerTarget("warden/test", tag="dev")

        first = await spec.build(target, client=client, backend=backend)
        second = await spec.build(target, client=client, backend=backend)

        assert isinstance(first, BuiltImage)
        assert isinstance(second, BuiltImage)
        assert first.cached is False
        assert second.cached is False
        assert [call["tag"] for call in backend.calls] == ["warden/test:dev", "warden/test:dev"]

    @pytest.mark.asyncio
    async def test_no_cache_replaces_a_warm_file_artifact_without_reading_its_cache(
        self, tmp_path: Path
    ) -> None:
        spec = _multi_stage_spec()
        artifact_path = tmp_path / "app.oci.tar"
        artifact_path.write_bytes(b"stale-artifact")
        hash_16 = spec.content_hash()[:16]
        write_artifact_sidecar(
            Path(f"{artifact_path}.containerspec.json"),
            artifact_path=artifact_path,
            hash_16=hash_16,
        )
        target = OciTarget(path=str(artifact_path))
        backend = FakeBackend(on_export=write_oci_archive)

        with patch.object(
            OciTarget,
            "lookup_cache",
            autospec=True,
            side_effect=AssertionError("cache lookup must not run"),
        ) as lookup:
            result = await spec.build(target, backend=backend, no_cache=True)

        assert result.cached is False
        assert result.hash == hash_16
        assert artifact_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert backend.calls[0]["no_cache"] is True
        lookup.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "controls",
        [
            pytest.param({"no_cache": True}, id="whole-build"),
            pytest.param({"no_cache_filter": ("builder",)}, id="stage-filter"),
        ],
    )
    async def test_cache_controls_skip_a_legacy_target_cache(
        self, controls: dict[str, Any]
    ) -> None:
        class LegacyCacheTarget:
            name = "custom-legacy"
            needs_client = False

            def __init__(self) -> None:
                self.exports: list[dict[str, Any]] = []

            def exists(self, *, hash: str, client: object | None) -> bool:
                raise AssertionError("exists() must not run on a cache-bypassed build")

            def result_from_cache(self, *, hash: str, client: object | None) -> object:
                raise AssertionError("result_from_cache() must not run on a bypassed build")

            async def export(self, **kwargs: Any) -> BuiltImage:
                self.exports.append(kwargs)
                return BuiltImage(tag=kwargs["tag"])

        spec = _multi_stage_spec()
        target = LegacyCacheTarget()

        result = await spec.build(cast(BuildTarget, target), backend=FakeBackend(), **controls)

        assert isinstance(result, BuiltImage)
        assert result.cached is False
        assert len(target.exports) == 1
        if "no_cache" in controls:
            assert target.exports[0]["no_cache"] is True
        else:
            assert target.exports[0]["no_cache_filter"] == ("builder",)


def _exec_writing_oci_archive(*args: Any, **_kwargs: Any) -> Any:
    """Subprocess double that writes a valid OCI archive to Buildx's ``--output`` dest."""
    cmd = [str(arg) for arg in args]
    output_record = cmd[cmd.index("--output") + 1]
    dest = next(
        field.removeprefix("dest=")
        for field in next(csv.reader([output_record]))
        if field.startswith("dest=")
    )
    Path(dest).write_bytes(OCI_ARCHIVE_BYTES)
    return make_proc()


def _warm_oci_target(spec: ImageSpec, tmp_path: Path) -> tuple[OciTarget, Path, str]:
    """Create a warm, integrity-valid OCI artifact and sidecar for ``spec``."""
    artifact_path = tmp_path / "app.oci.tar"
    artifact_path.write_bytes(b"stale-artifact")
    hash_16 = spec.content_hash()[:16]
    write_artifact_sidecar(
        Path(f"{artifact_path}.containerspec.json"),
        artifact_path=artifact_path,
        hash_16=hash_16,
    )
    return OciTarget(path=str(artifact_path)), artifact_path, hash_16


class TestAttestationCacheBypass:
    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(BuildKitBackend(provenance=True), id="provenance"),
            pytest.param(BuildKitBackend(sbom=True), id="sbom"),
            pytest.param(BuildKitBackend(sbom="mode=max"), id="sbom-attributes"),
        ],
    )
    @pytest.mark.asyncio
    async def test_enabled_attestations_bypass_a_warm_oci_target_cache(
        self, caplog: pytest.LogCaptureFixture, tmp_path: Path, backend: BuildKitBackend
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        content_hash = spec.content_hash()
        tag = spec.tag("warden/test")
        target, artifact_path, hash_16 = _warm_oci_target(spec, tmp_path)

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=_exec_writing_oci_archive,
            ) as execute,
        ):
            result = await spec.build(target, backend=backend)

        assert isinstance(result, OciArtifact)
        assert result.cached is False
        assert result.hash == hash_16
        assert artifact_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert execute.await_count == 1
        cmd = list(execute.call_args.args)
        assert "--no-cache" not in cmd
        assert "--no-cache-filter" not in cmd
        # Backend attestation policy never enters the content identity.
        assert spec.content_hash() == content_hash
        assert spec.tag("warden/test") == tag
        (bypassed,) = log_records(caplog, "containerspec.build.cache_bypassed")
        assert getattr(bypassed, "reason", None) == "attestations"
        assert log_records(caplog, "containerspec.build.cache_hit") == []

    @pytest.mark.parametrize(
        ("controls", "reason"),
        [
            pytest.param({"no_cache": True}, "no_cache+attestations", id="whole-build"),
            pytest.param(
                {"no_cache_filter": ("builder",)},
                "no_cache_filter+attestations",
                id="stage-filter",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_attestation_bypass_combines_with_cache_controls(
        self,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
        controls: dict[str, Any],
        reason: str,
    ) -> None:
        spec = _multi_stage_spec()
        target, artifact_path, _hash_16 = _warm_oci_target(spec, tmp_path)

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=_exec_writing_oci_archive,
            ) as execute,
        ):
            result = await spec.build(
                target,
                backend=BuildKitBackend(provenance=True),
                **controls,
            )

        assert isinstance(result, OciArtifact)
        assert result.cached is False
        assert artifact_path.read_bytes() == OCI_ARCHIVE_BYTES
        assert execute.await_count == 1
        (bypassed,) = log_records(caplog, "containerspec.build.cache_bypassed")
        assert getattr(bypassed, "reason", None) == reason

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(BuildKitBackend(provenance=False), id="provenance-disabled"),
            pytest.param(BuildKitBackend(sbom=False), id="sbom-disabled"),
            pytest.param(BuildKitBackend(provenance=False, sbom=False), id="both-disabled"),
        ],
    )
    @pytest.mark.parametrize("target_kind", ["docker", "oci"])
    @pytest.mark.asyncio
    async def test_disabled_attestations_preserve_local_target_cache_hits(
        self,
        caplog: pytest.LogCaptureFixture,
        tmp_path: Path,
        backend: BuildKitBackend,
        target_kind: str,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=AssertionError("a cached build must not invoke buildx"),
            ) as execute,
        ):
            if target_kind == "docker":
                tag = spec.tag("warden/test")
                client = docker_cache_hit_client(spec, image_id="sha256:warm-image")
                result: object = await spec.build("warden/test", client=client, backend=backend)
                assert isinstance(result, BuiltImage)
                assert result.cached is True
                assert result.tag == tag
            else:
                target, _artifact_path, hash_16 = _warm_oci_target(spec, tmp_path)
                result = await spec.build(target, backend=backend)
                assert isinstance(result, OciArtifact)
                assert result.cached is True
                assert result.hash == hash_16

        execute.assert_not_called()
        assert log_records(caplog, "containerspec.build.cache_bypassed") == []
        assert len(log_records(caplog, "containerspec.build.cache_hit")) == 1

    @pytest.mark.asyncio
    async def test_unset_attestations_keep_the_local_target_cache(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        client = docker_cache_hit_client(spec, image_id="sha256:warm-image")

        with patch(
            "containerspec.backends.asyncio.create_subprocess_exec",
            side_effect=AssertionError("a cached build must not invoke buildx"),
        ) as execute:
            result = await spec.build("warden/test", client=client, backend=BuildKitBackend())

        assert isinstance(result, BuiltImage)
        assert result.cached is True
        execute.assert_not_called()

    @pytest.mark.parametrize(
        "target_kind",
        ["docker", "firecracker-mke2fs", "firecracker-oci2rootfs"],
    )
    @pytest.mark.parametrize(
        ("backend", "option_name"),
        [
            pytest.param(BuildKitBackend(provenance=True), "provenance", id="provenance"),
            pytest.param(BuildKitBackend(sbom="mode=max"), "sbom", id="sbom"),
        ],
    )
    @pytest.mark.asyncio
    async def test_enabled_attestations_fail_closed_before_client_staging_or_exec(
        self,
        tmp_path: Path,
        target_kind: str,
        backend: BuildKitBackend,
        option_name: str,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        if target_kind == "docker":
            target: BuildTarget = DockerTarget("warden/test")
        elif target_kind == "firecracker-mke2fs":
            target = FirecrackerRootfsTarget(path=str(tmp_path / "rootfs.ext4"), converter="mke2fs")
        else:
            target = FirecrackerRootfsTarget(
                path=str(tmp_path / "rootfs.ext4"), converter="oci2rootfs"
            )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ) as open_client,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ) as stage,
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=AssertionError("buildx must not run"),
            ) as execute,
            pytest.raises(SpecValidationError, match=option_name),
        ):
            await spec.build(target, backend=backend)

        open_client.assert_not_called()
        stage.assert_not_called()
        execute.assert_not_called()


class TestRegistryPushBuild:
    @pytest.mark.asyncio
    async def test_push_forwards_every_invocation_option_and_verifies_the_digest(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _multi_stage_spec()
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1.2.3")
        backend = FakeBackend(on_export=_write_registry_metadata)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                target,
                backend=backend,
                build_args={"APP_VERSION": "1.2.3"},
                platform="linux/arm64",
                pull=True,
                target_stage="builder",
                no_cache_filter=("builder",),
            )

        assert isinstance(result, PushedImage)
        assert result.tag == "registry.example.com/team/app:v1.2.3"
        assert result.digest == _PUSH_DIGEST
        assert result.digest_ref == f"registry.example.com/team/app@{_PUSH_DIGEST}"
        assert (
            result.spec_hash
            == spec.content_hash(
                client=None,
                target_stage="builder",
                build_args={"APP_VERSION": "1.2.3"},
                platform="linux/arm64",
            )[:16]
        )
        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "hash", None) == result.spec_hash
        assert getattr(pushed, "tag", None) == result.tag
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "hash", None) == result.spec_hash
        assert getattr(complete, "tag", None) == result.tag
        assert getattr(complete, "digest_ref", None) == result.digest_ref
        call = backend.calls[0]
        assert call["output_type"] == "image"
        assert call["output_path"] is None
        assert call["push"] is True
        assert call["pull"] is True
        assert call["build_args"] == {"APP_VERSION": "1.2.3"}
        assert call["platform"] == "linux/arm64"
        assert call["target_stage"] == "builder"
        assert call["no_cache_filter"] == ("builder",)
        assert SPEC_LABEL in call["labels"]

    @pytest.mark.asyncio
    async def test_multi_tag_push_publishes_the_effective_tags_and_reports_them(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", extra_tags=("latest", "v1")
        )
        backend = FakeBackend(on_export=_write_registry_metadata)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(target, backend=backend)

        assert isinstance(result, PushedImage)
        assert result.tag == "registry.example.com/team/app:v1"
        # The tag that spells the primary reference never reaches the builder.
        assert backend.calls[0]["extra_tags"] == ("registry.example.com/team/app:latest",)
        expected = ["registry.example.com/team/app:latest"]
        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "extra_tags", None) == expected
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "extra_tags", None) == expected
        assert getattr(complete, "digest_ref", None) == result.digest_ref

    @pytest.mark.asyncio
    async def test_extra_tags_leave_the_content_hash_and_primary_tag_unchanged(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        backend = FakeBackend(on_export=_write_registry_metadata)

        plain = await spec.build(RegistryTarget("registry.example.com/team/app"), backend=backend)
        multi = await spec.build(
            RegistryTarget("registry.example.com/team/app", extra_tags=("latest",)),
            backend=backend,
        )

        assert isinstance(plain, PushedImage)
        assert isinstance(multi, PushedImage)
        expected_tag = f"registry.example.com/team/app:sha-{spec.content_hash()[:16]}"
        assert plain.tag == multi.tag == spec.tag("registry.example.com/team/app") == expected_tag
        assert multi.spec_hash == plain.spec_hash == spec.content_hash()[:16]
        assert backend.calls[0]["labels"][SPEC_LABEL] == backend.calls[1]["labels"][SPEC_LABEL]

    @pytest.mark.asyncio
    async def test_content_hashed_primary_tag_is_not_forwarded_as_an_extra(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        name = "registry.example.com/team/app"
        primary_tag = spec.tag(name)
        primary_suffix = primary_tag.rsplit(":", 1)[1]
        backend = FakeBackend(on_export=_write_registry_metadata)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                RegistryTarget(name, extra_tags=(primary_suffix,)), backend=backend
            )

        assert result.tag == primary_tag
        assert "extra_tags" not in backend.calls[0]
        for event_name in ("containerspec.build.pushed", "containerspec.build.complete"):
            (event,) = log_records(caplog, event_name)
            assert not hasattr(event, "extra_tags")

    @pytest.mark.asyncio
    async def test_push_without_effective_extra_tags_omits_the_option_and_the_log_field(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1", extra_tags=("v1",))
        backend = FakeBackend(on_export=_write_registry_metadata)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(target, backend=backend)

        assert "extra_tags" not in backend.calls[0]
        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert not hasattr(pushed, "extra_tags")
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert not hasattr(complete, "extra_tags")

    @pytest.mark.asyncio
    async def test_multi_tag_push_never_opens_a_docker_client(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", extra_tags=("latest",)
        )

        with patch(
            "containerspec._build.open_docker_client",
            side_effect=AssertionError("a Docker client must not be opened"),
        ) as open_client:
            result = await spec.build(
                target, backend=FakeBackend(on_export=_write_registry_metadata)
            )

        open_client.assert_not_called()
        assert isinstance(result, PushedImage)

    @pytest.mark.asyncio
    async def test_default_tag_uses_the_content_hash_prefix(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app")

        result: PushedImage = await spec.build(
            target, backend=FakeBackend(on_export=_write_registry_metadata)
        )

        assert isinstance(result, PushedImage)
        assert result.tag == f"registry.example.com/team/app:sha-{spec.content_hash()[:16]}"
        assert result.spec_hash == spec.content_hash()[:16]

    @pytest.mark.asyncio
    async def test_push_applies_syntax_resolved_digests_and_whole_build_cache_bypass(
        self,
    ) -> None:
        base_digest = _sha256_digest("12")
        resolved = {"python:3.12-slim": base_digest}
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        target = RegistryTarget(name="registry.example.com/team/app")
        backend = FakeBackend(on_export=_write_registry_metadata)

        result = await spec.build(
            target,
            backend=backend,
            syntax="docker/dockerfile:1.10",
            resolved_digests=resolved,
            no_cache=True,
        )

        expected_hash = spec.content_hash(
            resolved_digests=resolved, syntax="docker/dockerfile:1.10"
        )[:16]
        assert isinstance(result, PushedImage)
        assert result.spec_hash == expected_hash
        assert result.tag == f"registry.example.com/team/app:sha-{expected_hash}"
        call = backend.calls[0]
        assert call["no_cache"] is True
        assert call["dockerfile"].startswith("# syntax=docker/dockerfile:1.10\n")
        assert f"FROM python:3.12-slim@{base_digest}\n" in call["dockerfile"]

    @pytest.mark.asyncio
    async def test_targeted_build_enriches_from_the_selected_stage(self) -> None:
        spec = _multi_stage_spec()

        targeted = await spec.build(
            RegistryTarget(name="registry.example.com/team/app"),
            backend=FakeBackend(on_export=_write_registry_metadata),
            target_stage="BUILDER",
        )

        assert isinstance(targeted, PushedImage)
        assert (targeted.uid, targeted.hf_home) == (1000, "/home/app/.cache/huggingface")

    @pytest.mark.asyncio
    async def test_custom_backend_keeps_single_manifest_compatibility(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)
        backend = FakeBackend(on_export=_write_registry_metadata)

        result = await spec.build(target, backend=backend)

        assert isinstance(result, PushedImage)
        assert backend.calls[0]["oci_mediatypes"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "backend", [BuildahBackend(), DockerBackend()], ids=["buildah", "docker"]
    )
    async def test_explicit_non_buildkit_backend_is_rejected_before_staging(
        self, backend: BuildahBackend | DockerBackend
    ) -> None:
        spec = _multi_stage_spec()
        target = RegistryTarget(name="registry.example.com/team/app")

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("a backend must not be detected"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="cannot push a RegistryTarget"),
        ):
            await spec.build(target, backend=backend)

    @pytest.mark.asyncio
    async def test_auto_detected_non_buildkit_backend_is_rejected_before_staging(self) -> None:
        spec = _multi_stage_spec()
        target = RegistryTarget(name="registry.example.com/team/app")

        with (
            patch(
                "containerspec._build.auto_detect_backend", return_value=DockerBackend()
            ) as detect,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="cannot push a RegistryTarget"),
        ):
            await spec.build(target)

        assert detect.call_count == 1

    @pytest.mark.asyncio
    async def test_single_manifest_without_disabled_attestations_fails_before_staging(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=AssertionError("the builder must not run"),
            ) as execute,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="oci_mediatypes=False"),
        ):
            await spec.build(target, backend=BuildKitBackend())

        execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_auto_detected_buildkit_enforces_single_manifest_before_staging(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", oci_mediatypes=False)

        with (
            patch(
                "containerspec._build.auto_detect_backend", return_value=BuildKitBackend()
            ) as detect,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="oci_mediatypes=False"),
        ):
            await spec.build(target)

        assert detect.call_count == 1

    @pytest.mark.asyncio
    async def test_single_manifest_push_reaches_buildx_with_disabled_attestations(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", oci_mediatypes=False
        )

        with (
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=lambda *_args, **_kwargs: make_proc(),
            ) as execute,
            patch(
                "containerspec.targets._read_pushed_image_metadata", return_value=_PUSHED_METADATA
            ),
        ):
            result = await spec.build(target, backend=BuildKitBackend(provenance=False, sbom=False))

        assert isinstance(result, PushedImage)
        cmd = list(execute.call_args.args)
        output = cmd[cmd.index("--output") + 1]
        assert (
            output
            == "type=image,name=registry.example.com/team/app:v1,push=true,oci-mediatypes=false"
        )
        assert "--tag" not in cmd
        assert "--provenance=false" in cmd
        assert "--metadata-file" in cmd

    @pytest.mark.asyncio
    async def test_failed_push_reports_the_explicit_registry_tag(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1")

        with pytest.raises(
            BuildError, match=r"Build failed for registry\.example\.com/team/app:v1"
        ):
            await spec.build(
                target, backend=FakeBackend(error=RuntimeError("registry rejected the push"))
            )

    @pytest.mark.asyncio
    async def test_custom_target_cache_hit_marks_a_pushed_image_cached(self) -> None:
        class CachedPushTarget:
            name = "registry.example.com/team/app"
            needs_client = False

            def exists(self, *, hash: str, client: object | None) -> bool:
                return True

            def result_from_cache(self, *, hash: str, client: object | None) -> PushedImage:
                return PushedImage(
                    tag="registry.example.com/team/app:v1",
                    digest=_PUSH_DIGEST,
                    digest_ref=f"registry.example.com/team/app@{_PUSH_DIGEST}",
                    spec_hash=hash,
                    media_type=_PUSHED_IMAGE_INDEX,
                )

            async def export(self, **kwargs: Any) -> PushedImage:
                raise AssertionError("a cache hit must not export")

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        result = await spec.build(cast(BuildTarget, CachedPushTarget()), backend=FakeBackend())

        assert isinstance(result, PushedImage)
        assert result.cached is True
        assert result.digest == _PUSH_DIGEST
        assert result.media_type == _PUSHED_IMAGE_INDEX

    @pytest.mark.asyncio
    async def test_push_logs_pushed_and_complete_events_with_redaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "topsecretrepo1234"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        target = RegistryTarget(name=f"registry.example.com/{secret}/app", tag="v1")

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                target, backend=FakeBackend(on_export=_write_registry_metadata)
            )

        assert isinstance(result, PushedImage)
        expected_tag = "registry.example.com/<redacted>/app:v1"
        expected_digest_ref = f"registry.example.com/<redacted>/app@{_PUSH_DIGEST}"

        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "hash", None) == result.spec_hash
        assert getattr(pushed, "tag", None) == expected_tag

        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "hash", None) == result.spec_hash
        assert getattr(complete, "tag", None) == expected_tag
        assert getattr(complete, "digest_ref", None) == expected_digest_ref
        assert not hasattr(complete, "media_type")

    @pytest.mark.asyncio
    async def test_complete_log_reports_the_media_type_the_push_published(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1")

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                target,
                backend=FakeBackend(
                    on_export=_registry_metadata_with_media_type(_PUSHED_IMAGE_INDEX)
                ),
            )

        assert isinstance(result, PushedImage)
        assert result.media_type == _PUSHED_IMAGE_INDEX
        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert not hasattr(pushed, "media_type")
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "media_type", None) == _PUSHED_IMAGE_INDEX

    @pytest.mark.asyncio
    async def test_complete_log_redacts_a_sensitive_media_type(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "topsecretmedia1234"
        media_type = f"application/{secret}"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        target = RegistryTarget(name="registry.example.com/team/app", tag="v1")

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                target,
                backend=FakeBackend(on_export=_registry_metadata_with_media_type(media_type)),
            )

        assert isinstance(result, PushedImage)
        assert result.media_type == media_type
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "media_type", None) == "application/<redacted>"
        assert secret not in str(complete.__dict__)

    @pytest.mark.asyncio
    async def test_index_rejection_logs_pushed_and_failed_without_complete(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", oci_mediatypes=False
        )

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="oci_mediatypes=False requires a single manifest"),
        ):
            await spec.build(
                target,
                backend=FakeBackend(
                    on_export=_registry_metadata_with_media_type(_PUSHED_IMAGE_INDEX)
                ),
            )

        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "tag", None) == "registry.example.com/team/app:v1"
        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert "single manifest" in getattr(failed, "error", "")
        assert log_records(caplog, "containerspec.build.complete") == []

    @pytest.mark.asyncio
    async def test_index_rejection_keeps_the_pushed_extra_tags_audit_trail(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app",
            tag="v1",
            oci_mediatypes=False,
            extra_tags=("latest",),
        )

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="oci_mediatypes=False requires a single manifest"),
        ):
            await spec.build(
                target,
                backend=FakeBackend(
                    on_export=_registry_metadata_with_media_type(_PUSHED_IMAGE_INDEX)
                ),
            )

        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "extra_tags", None) == ["registry.example.com/team/app:latest"]
        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed, "extra_tags", None) == ["registry.example.com/team/app:latest"]
        assert log_records(caplog, "containerspec.build.complete") == []

    @pytest.mark.asyncio
    async def test_forced_single_manifest_logs_the_reported_v2_media_type(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            name="registry.example.com/team/app", tag="v1", oci_mediatypes=False
        )

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                target,
                backend=FakeBackend(
                    on_export=_registry_metadata_with_media_type(_PUSHED_DOCKER_V2)
                ),
            )

        assert isinstance(result, PushedImage)
        assert result.media_type == _PUSHED_DOCKER_V2
        (complete,) = log_records(caplog, "containerspec.build.complete")
        assert getattr(complete, "media_type", None) == _PUSHED_DOCKER_V2

    @pytest.mark.asyncio
    async def test_post_push_cancellation_logs_pushed_and_cancelled_without_complete(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "topsecretrepo1234"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        target = RegistryTarget(
            name=f"registry.example.com/{secret}/app", tag="v1", extra_tags=("latest",)
        )
        expected_hash = spec.content_hash()[:16]

        entered = threading.Event()
        release = threading.Event()
        finished = threading.Event()

        def blocking_read(_meta_path: Path) -> _PushedImageMetadata:
            entered.set()
            try:
                release.wait(timeout=5.0)
                return _PUSHED_METADATA
            finally:
                finished.set()

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch("containerspec.targets._read_pushed_image_metadata", side_effect=blocking_read),
        ):
            task = asyncio.create_task(
                spec.build(target, backend=FakeBackend(on_export=_write_registry_metadata))
            )
            try:
                assert await asyncio.to_thread(entered.wait, 5.0)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()
                await asyncio.to_thread(finished.wait, 5.0)

        (pushed,) = log_records(caplog, "containerspec.build.pushed")
        assert getattr(pushed, "hash", None) == expected_hash
        assert getattr(pushed, "tag", None) == "registry.example.com/<redacted>/app:v1"
        assert getattr(pushed, "extra_tags", None) == ["registry.example.com/<redacted>/app:latest"]

        (cancelled,) = log_records(caplog, "containerspec.build.cancelled")
        assert getattr(cancelled, "hash", None) == expected_hash
        assert getattr(cancelled, "extra_tags", None) == [
            "registry.example.com/<redacted>/app:latest"
        ]
        assert log_records(caplog, "containerspec.build.complete") == []

    @pytest.mark.asyncio
    async def test_mid_export_cancellation_logs_cancelled_with_redacted_extra_tags(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "topsecretrepo1234"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        target = RegistryTarget(
            name=f"registry.example.com/{secret}/app", tag="v1", extra_tags=("latest", "v1")
        )
        expected_hash = spec.content_hash()[:16]
        entered = asyncio.Event()

        async def cancel_mid_export(**_call: object) -> None:
            entered.set()
            await asyncio.Event().wait()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            task = asyncio.create_task(
                spec.build(target, backend=FakeBackend(on_export=cancel_mid_export))
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        assert log_records(caplog, "containerspec.build.pushed") == []
        assert log_records(caplog, "containerspec.build.failed") == []
        assert log_records(caplog, "containerspec.build.complete") == []
        (cancelled,) = log_records(caplog, "containerspec.build.cancelled")
        assert getattr(cancelled, "hash", None) == expected_hash
        assert getattr(cancelled, "tag", None) == "registry.example.com/<redacted>/app:v1"
        assert getattr(cancelled, "extra_tags", None) == [
            "registry.example.com/<redacted>/app:latest"
        ]
        assert secret not in str(cancelled.__dict__)

    @pytest.mark.asyncio
    async def test_non_build_error_export_failure_logs_failed_with_redacted_extra_tags(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "topsecretrepo1234"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        target = RegistryTarget(
            name=f"registry.example.com/{secret}/app", tag="v1", extra_tags=("latest", "v1")
        )
        expected_hash = spec.content_hash()[:16]

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="registry connection reset"),
        ):
            await spec.build(
                target,
                backend=FakeBackend(error=RuntimeError("registry connection reset")),
            )

        assert log_records(caplog, "containerspec.build.pushed") == []
        assert log_records(caplog, "containerspec.build.complete") == []
        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed, "hash", None) == expected_hash
        assert getattr(failed, "tag", None) == "registry.example.com/<redacted>/app:v1"
        assert getattr(failed, "extra_tags", None) == ["registry.example.com/<redacted>/app:latest"]
        assert not hasattr(failed, "cmd")
        assert secret not in str(failed.__dict__)


class TestCacheFilterBackendSupport:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "backend_type", [BuildahBackend, DockerBackend], ids=["buildah", "docker"]
    )
    async def test_explicit_backend_is_rejected_before_daemon_or_staging_work(
        self, backend_type: type[BuildahBackend | DockerBackend]
    ) -> None:
        spec = _multi_stage_spec()

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("a backend must not be detected"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="no_cache_filter"),
        ):
            await spec.build("warden/test", backend=backend_type(), no_cache_filter=("builder",))

    @pytest.mark.asyncio
    async def test_auto_detected_docker_backend_rejects_the_filter_before_opening_a_client(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True, stage_name="runtime")

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec._build.auto_detect_backend", return_value=DockerBackend()
            ) as detect,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="no_cache_filter"),
        ):
            await spec.build("warden/test", no_cache_filter=("runtime",))

        assert detect.call_count == 1

    @pytest.mark.asyncio
    async def test_auto_detected_buildah_backend_rejects_the_filter_before_staging(
        self, tmp_path: Path
    ) -> None:
        spec = _multi_stage_spec()

        with (
            patch(
                "containerspec._build.auto_detect_backend", return_value=BuildahBackend()
            ) as detect,
            patch.object(
                BuildahBackend,
                "preflight",
                side_effect=AssertionError("backend preflight must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="no_cache_filter"),
        ):
            await spec.build(
                OciTarget(path=str(tmp_path / "app.oci.tar")), no_cache_filter=("builder",)
            )

        assert detect.call_count == 1


class TestCopyParentsBackendSupport:
    @pytest.mark.asyncio
    async def test_explicit_buildah_backend_is_rejected_before_preflight_or_staging(
        self,
    ) -> None:
        spec = _copy_parents_spec()

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec._build.auto_detect_backend",
                side_effect=AssertionError("a backend must not be detected"),
            ),
            patch.object(
                BuildahBackend,
                "preflight",
                side_effect=AssertionError("backend preflight must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match=r"Copy\(parents=True\)"),
        ):
            await spec.build("warden/test", backend=BuildahBackend())

    @pytest.mark.asyncio
    async def test_auto_detected_buildah_backend_is_rejected_before_staging(
        self, tmp_path: Path
    ) -> None:
        spec = _copy_parents_spec()

        with (
            patch(
                "containerspec._build.auto_detect_backend", return_value=BuildahBackend()
            ) as detect,
            patch.object(
                BuildahBackend,
                "preflight",
                side_effect=AssertionError("backend preflight must not run"),
            ),
            patch.object(
                OciTarget,
                "lookup_cache",
                side_effect=AssertionError("cache lookup must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match=r"Copy\(parents=True\)"),
        ):
            await spec.build(OciTarget(path=str(tmp_path / "app.oci.tar")))

        assert detect.call_count == 1

    @pytest.mark.asyncio
    async def test_a_transitive_stage_copy_parents_is_rejected_on_buildah_before_staging(
        self, tmp_path: Path
    ) -> None:
        spec = _copy_parents_stage_spec()

        with (
            patch(
                "containerspec._build.auto_detect_backend", return_value=BuildahBackend()
            ) as detect,
            patch.object(
                BuildahBackend,
                "preflight",
                side_effect=AssertionError("backend preflight must not run"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match=r"Copy\(parents=True\)"),
        ):
            await spec.build(OciTarget(path=str(tmp_path / "app.oci.tar")))

        assert detect.call_count == 1

    @pytest.mark.asyncio
    async def test_auto_detected_docker_backend_rejects_copy_parents_and_closes_its_client(
        self,
    ) -> None:
        spec = _copy_parents_spec()
        client = FakeDockerClient(
            registry_error=AssertionError("digest resolution must not run"),
        )

        with (
            patch("containerspec._build.open_docker_client", return_value=client),
            patch(
                "containerspec._build.auto_detect_backend", return_value=DockerBackend()
            ) as detect,
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="COPY --parents"),
        ):
            await spec.build("warden/test")

        assert detect.call_count == 1
        assert client.images.registry_calls == []
        assert client.images.get_calls == []
        assert client.closed is True

    @pytest.mark.asyncio
    async def test_explicit_docker_backend_rejects_copy_parents_before_staging(self) -> None:
        spec = _copy_parents_spec()
        client = FakeDockerClient(
            registry_error=AssertionError("digest resolution must not run"),
        )

        with (
            patch(
                "containerspec._build.open_docker_client",
                side_effect=AssertionError("the caller's client must be reused"),
            ),
            patch.object(
                ImageSpec,
                "_prepare_build_context",
                side_effect=AssertionError("staging must not run"),
            ),
            pytest.raises(SpecValidationError, match="COPY --parents"),
        ):
            await spec.build("warden/test", backend=DockerBackend(client=client))

        assert client.images.registry_calls == []
        assert client.images.get_calls == []
        assert client.closed is False
