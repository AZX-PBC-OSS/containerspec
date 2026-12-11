"""Build invocation identity and pull-policy contract tests."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from containerspec import (
    SPEC_LABEL,
    BuildKitBackend,
    DockerBackend,
    DockerTarget,
    ImageSpec,
    OciTarget,
)
from tests.conftest import (
    FakeBackend,
    FakeDockerClient,
    _sha256_digest,
    make_proc,
    write_oci_archive,
)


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

        async def record_image(**kwargs: object) -> None:
            client.images.local_images[str(kwargs["tag"])] = "sha256:built-image"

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
        assert "build_args" not in call
        assert "platform" not in call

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
