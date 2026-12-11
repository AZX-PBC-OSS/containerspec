from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import stat
import sys
import tempfile
import threading
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest
from docker.errors import APIError

from containerspec import (
    SPEC_LABEL,
    AtomicCacheTarget,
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
    SecretMount,
)
from tests.conftest import (
    EXT4_IMAGE_BYTES,
    OCI_ARCHIVE_BYTES,
    FakeBackend,
    FakeClock,
    FakeDockerClient,
    FakeDockerImage,
    _sha256_digest,
    assert_no_secret_in_logs,
    cleanup_build_context,
    log_records,
    make_proc,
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
        client = FakeDockerClient(local_images={f"warden/test:sha-{hash_16}": "sha256:cached"})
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

        async def record_built_image(**kwargs: object) -> None:
            client.images.local_images[str(kwargs["tag"])] = "sha256:built-image"

        backend = FakeBackend(on_export=record_built_image)

        first = await specs[0].build("warden/test", client=client, backend=backend)
        second = await specs[1].build("warden/test", client=client, backend=backend)

        assert second.tag == first.tag
        assert len(client.images.get_calls) == 3
        assert len(backend.calls) == 1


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

        def gated_prepare(
            self: ImageSpec,
            *,
            buildkit: bool = True,
            syntax: str | None = "docker/dockerfile:1.7",
            resolved_digests: Any = None,
        ) -> tuple[str, str]:
            context_dir, rewritten = real_prepare(
                self, buildkit=buildkit, syntax=syntax, resolved_digests=resolved_digests
            )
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
            patch.object(ImageSpec, "_prepare_build_context", gated_prepare),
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

        def failing_prepare(
            self: ImageSpec,
            *,
            buildkit: bool = True,
            syntax: str | None = "docker/dockerfile:1.7",
            resolved_digests: Any = None,
        ) -> tuple[str, str]:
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
                patch.object(ImageSpec, "_prepare_build_context", failing_prepare),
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
    async def test_created_client_is_handed_to_backend_detection(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        fake_client = FakeDockerClient()
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = fake_client
        backend = FakeBackend()
        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            patch(
                "containerspec._build.auto_detect_backend",
                autospec=True,
                return_value=backend,
            ) as detect,
        ):
            result = await spec.build("warden/test", client=None, backend=None)

        fake_docker.from_env.assert_called_once()
        assert isinstance(result, BuiltImage)
        assert len(backend.calls) == 1
        # Detection must reuse the client build() just created instead of
        # negotiating a second daemon connection.
        assert detect.call_args.kwargs["client"] is fake_client
        assert isinstance(detect.call_args.kwargs["target"], DockerTarget)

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
                    "docker buildx version probe timed out after 5s; "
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


class TestBuildClientLifetime:
    """``build()`` owns every Docker client it creates and never one it was given."""

    @pytest.mark.asyncio
    async def test_self_created_client_closes_after_a_cache_hit(self) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        client = FakeDockerClient(local_images={tag: "sha256:cached"})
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


class TestBuildMetadataEnrichment:
    @pytest.mark.parametrize("cache_hit", [True, False], ids=["cache-hit", "fresh-build"])
    @pytest.mark.asyncio
    async def test_local_daemon_digest_survives_enrichment(self, cache_hit: bool) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        tag = spec.tag("warden/test", client=None)
        if cache_hit:
            client = FakeDockerClient(local_images={tag: "sha256:local-image-id"})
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
            tag = spec.tag("warden/test", client=None)
            hit_client = FakeDockerClient(local_images={tag: "sha256:hit"})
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
            tag = spec.tag("warden/test", client=None)
            hit_client = FakeDockerClient(local_images={tag: "sha256:hit"})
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


class TestBuildSecretRedaction:
    @pytest.mark.asyncio
    async def test_build_error_redaction_is_single_pass_from_capture_to_outer_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"PASSWORD": "redacted"}
        )
        client = FakeDockerClient()
        proc_fail = make_proc(returncode=1, stderr=b"step failed with ENV PASSWORD=redacted")

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == "step failed with ENV PASSWORD=<redacted>"
        assert "<<redacted>>" not in str(err)
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "stderr", None) == err.stderr

    @pytest.mark.parametrize("save_succeeds", [True, False], ids=["saved", "write-failed"])
    @pytest.mark.asyncio
    async def test_failed_dockerfile_details_redact_secret_path_segments(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        save_succeeds: bool,
    ) -> None:
        secret = "temporary-path-secret-7788"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        client = FakeDockerClient()
        backend = FakeBackend(error=BuildError("buildx failed"))
        debug_tmp = tmp_path / secret / "present"
        debug_tmp.mkdir(parents=True)
        monkeypatch.setattr(tempfile, "tempdir", str(debug_tmp))
        if not save_succeeds:

            def _deny_temp_file(*args: object, **kwargs: object) -> object:
                raise OSError(28, "No space left on device", str(debug_tmp / "Dockerfile"))

            monkeypatch.setattr(tempfile, "NamedTemporaryFile", _deny_temp_file)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=backend)

        err = exc_info.value
        assert secret not in err.reason
        assert secret not in str(err)
        assert_no_secret_in_logs(caplog, (secret,))
        if save_succeeds:
            assert err.dockerfile_path is not None
            assert _is_file(err.dockerfile_path)
            assert "Failed Dockerfile saved to" in err.reason
        else:
            assert err.dockerfile_path is None
            assert "Failed to save debug Dockerfile" in err.reason

    @pytest.mark.asyncio
    async def test_buildkit_redacts_env_arg_escaped_short_and_stage_secrets_from_logs_and_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        env_secret = "super-secret-env-token-998877"
        dollar_secret = "tok$1234"
        arg_secret = "super-secret-arg-default-665544"
        stage_secret = "stage-only-secret-443322"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_TOKEN": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": env_secret, "DOLLAR_SECRET": dollar_secret, "SHORT": "ab"})
            .arg("BUILD_TOKEN", arg_secret)
        )
        client = FakeDockerClient()

        echoed_stderr = (
            f"ENV SHORT=ab\n"
            f"echoed {env_secret} and {dollar_secret} and tok\\$1234\n"
            f"arg={arg_secret} stage={stage_secret}\n"
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail) as mock_exec,
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        outer = exc_info.value
        # Subprocess still receives the real canonical JSON label.
        raw_argv = list(mock_exec.call_args.args)
        assert any(env_secret in tok and arg_secret in tok for tok in raw_argv)

        cause = outer.__cause__
        assert isinstance(cause, BuildError)
        assert cause.cmd is not None
        assert outer.cmd is not None
        assert outer.cmd == cause.cmd
        assert outer.returncode == cause.returncode == 1
        assert outer.stderr == cause.stderr
        assert outer.stderr is not None
        assert "ENV SHORT=<redacted>" in outer.stderr
        assert "exit code 1 on linux/amd64" in outer.stderr

        forbidden = (
            env_secret,
            dollar_secret,
            "tok\\$1234",
            arg_secret,
            stage_secret,
            "ENV SHORT=ab",
        )
        for text in (str(outer), str(cause), outer.stderr, " ".join(outer.cmd)):
            for secret in forbidden:
                assert secret not in text

        error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
        assert len(error_records) == 1
        assert error_records[0].message == "containerspec.build.failed"
        assert getattr(error_records[0], "cmd", None) == cause.cmd
        assert getattr(error_records[0], "rc", None) == 1
        assert getattr(error_records[0], "stderr", None) == outer.stderr
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_buildkit_redacts_sensitive_expanded_label_values(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "super-secret-label-token-112233"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).label(
            {"org.opencontainers.image.token": label_secret}, expand=True
        )
        echoed_stderr = (
            f'LABEL org.opencontainers.image.token="{label_secret}"\n'
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=FakeDockerClient(), backend=BuildKitBackend())

        outer = exc_info.value
        assert outer.stderr is not None
        assert "LABEL org.opencontainers.image.token=<redacted>" in outer.stderr
        for text in (outer.stderr, str(outer)):
            assert label_secret not in text
            assert 'LABEL org.opencontainers.image.token="' not in text

    @pytest.mark.asyncio
    async def test_docker_backend_redacts_echoed_secrets_across_worker_thread(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from collections.abc import Iterator

        from docker.errors import BuildError as DockerBuildError

        env_secret = "docker-env-secret-112233"
        arg_secret = "docker-arg-secret-445566"
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"API_KEY": env_secret, "PASSWORD": "redacted"})
            .arg("ARG_KEY", arg_secret)
            .run_commands("exit 9")
        )

        def build_log() -> Iterator[Any]:
            yield {"stream": f"Step 2/4 : ENV API_KEY={env_secret}\n"}
            yield {"stream": "Step 3/4 : ENV PASSWORD=redacted\n"}
            yield {"stream": f"Step 4/4 : ARG ARG_KEY={arg_secret}\n"}
            yield {
                "error": f"command failed with {env_secret}",
                "errorDetail": {"code": 9, "message": f"detail {arg_secret}"},
            }

        client = FakeDockerClient(
            build_error=DockerBuildError(f"build failed leaking {env_secret}", build_log())
        )
        backend = DockerBackend(client=client)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=backend)

        err = exc_info.value
        assert err.returncode == 9
        assert err.stderr is not None
        assert "<redacted>" in err.stderr
        assert "Step 3/4 : ENV PASSWORD=<redacted>" in err.stderr
        assert "<<redacted>>" not in err.stderr
        for secret in (env_secret, arg_secret):
            assert secret not in err.reason
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, (env_secret, arg_secret))

    @pytest.mark.asyncio
    async def test_non_sensitive_short_env_values_preserve_diagnostics_while_redacting_directives(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"TERM": "linux", "PORT": "8000", "APP_ENV": "production"})
            .arg("PYTHON_VERSION", "3.12")
        )
        client = FakeDockerClient()
        stderr_payload = (
            b"ENV TERM=linux\n"
            b"ARG PYTHON_VERSION=3.12\n"
            b"Failed installing util-linux on port 8000 in production for Python 3.12\n"
        )
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert "ENV TERM=<redacted>" in err.stderr
        assert "ENV TERM=linux" not in err.stderr
        assert "ARG PYTHON_VERSION=<redacted>" in err.stderr
        assert "ARG PYTHON_VERSION=3.12" not in err.stderr
        assert "Failed installing util-linux on port 8000 in production for Python 3.12" in (
            err.stderr
        )

    @pytest.mark.asyncio
    async def test_sensitive_keys_and_long_non_sensitive_values_are_redacted_when_echoed_bare(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        api_token = "tok123"
        db_pass = "p@ss"
        long_opaque = "opaque-value-16x"
        stage_long = "stage-opaque-value-99"
        stage_pass = "s3cr"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_CFG": stage_long, "STAGE_PASS": stage_pass})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": api_token, "DB_PASS": db_pass, "CUSTOM_BLOB": long_opaque})
        )
        client = FakeDockerClient()
        stderr_payload = (
            f"run echoed {api_token} {db_pass} {long_opaque} {stage_long} {stage_pass}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert err.stderr.strip() == (
            "run echoed <redacted> <redacted> <redacted> <redacted> <redacted>"
        )
        secrets = (api_token, db_pass, long_opaque, stage_long, stage_pass)
        for secret in secrets:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, secrets)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("directive", ["ENV", "ARG"], ids=["env", "arg"])
    async def test_surrogateescaped_directive_values_are_redacted_in_build_errors(
        self, directive: str
    ) -> None:
        """POSIX surrogateescape values remain buildable and redact across rendered lines and JSON."""
        from containerspec.validation import neutralize_lone_surrogates

        secret = "päss\udcff-token"
        neutralized = neutralize_lone_surrogates(secret)
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        spec = (
            base.env({"PASSWORD": secret}) if directive == "ENV" else base.arg("PASSWORD", secret)
        )
        dockerfile_lines = spec.to_dockerfile().splitlines()
        comment_prefix = "# env(" if directive == "ENV" else "# arg("
        rendered_comment = next(
            line for line in dockerfile_lines if line.startswith(comment_prefix)
        )
        rendered_directive = next(
            line for line in dockerfile_lines if line.startswith(f"{directive} PASSWORD=")
        )
        canonical = spec._canonical_json(client=None)

        client = FakeDockerClient()
        raw_stderr = (
            f"{directive} PASSWORD={secret}\n".encode("utf-8", errors="surrogateescape")
            + f"{rendered_directive}\n{rendered_comment}\n{canonical}\n".encode()
        )
        proc_fail = make_proc(returncode=1, stderr=raw_stderr)

        with (
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        lines = err.stderr.splitlines()
        assert lines[0] == f"{directive} PASSWORD=<redacted>"
        assert lines[1] == f"{directive} PASSWORD=<redacted>"
        if directive == "ARG":
            assert lines[2] == '# arg("PASSWORD", "<redacted>")'
            assert '"default": "<redacted>"' in lines[3]
        else:
            assert '"PASSWORD": "<redacted>"' in lines[2]
            assert '"PASSWORD": "<redacted>"' in lines[3]

        for forbidden in (
            secret,
            neutralized,
            json.dumps(secret)[1:-1],
            json.dumps(neutralized)[1:-1],
        ):
            assert forbidden not in err.stderr
            assert forbidden not in str(err)

    @pytest.mark.asyncio
    async def test_short_bare_values_are_redacted_for_compound_credential_keys(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A credential marker anywhere in the key scrubs its short bare value too."""
        short_secrets = {
            "PGPASSWORD": "pgp1",
            "PGPASSFILE": "pgp2",
            "SSL_CERTIFICATE": "crt1",
            "CREDS": "crd1",
            "PASSWORDS": "pwd1",
            "KEYSTORE": "str1",
            "SECRETS": "sec1",
            "HF_TOKEN": "tok1",
            "API_KEY": "apk1",
            "HTTP_AUTHORIZATION": "ath1",
            "DATABASE_DSN": "dsn1",
            "SESSION_COOKIE": "cok1",
            "PRIVATE_PEM": "pem1",
            "MYCREDENTIALS": "crd2",
            "TOKENIZER_PARALLELISM": "para42",
        }
        # No marker here, and every value is under the length always-redacted floor.
        benign = {"APP_ENV": "prod", "WORKERS": "wrk4", "LOG_LEVEL": "dbug"}
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {**short_secrets, **benign}
        )
        client = FakeDockerClient()
        echoed = " ".join([*short_secrets.values(), *benign.values()])
        proc_fail = make_proc(
            returncode=1,
            stderr=(f"ENV HF_TOKEN={short_secrets['HF_TOKEN']}\nenv echoed {echoed}\n").encode(),
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        expected_echo = " ".join(["<redacted>"] * len(short_secrets) + list(benign.values()))
        assert err.stderr == f"ENV HF_TOKEN=<redacted>\nenv echoed {expected_echo}\n"
        for secret in short_secrets.values():
            assert secret not in err.stderr
            assert secret not in err.reason
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, short_secrets.values())

    @pytest.mark.asyncio
    async def test_non_sensitive_long_oci_labels_and_authors_are_not_redacted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Standard OCI labels (long SHAs, URLs, authors) must survive build failure logs."""
        version_val = "sha-0123456789abcdef"
        revision_val = "0123456789abcdef0123456789abcdef01234567"
        source_url = "https://github.com/example/containerspec"
        authors_val = "Ada Lovelace <ada@example.com>"
        upper_authors_val = "Grace Hopper <grace@example.com>"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).label(
            {
                "org.opencontainers.image.version": version_val,
                "org.opencontainers.image.revision": revision_val,
                "org.opencontainers.image.source": source_url,
                "org.opencontainers.image.authors": authors_val,
                "ORG.OPENCONTAINERS.IMAGE.AUTHORS": upper_authors_val,
            }
        )
        client = FakeDockerClient()
        stderr_payload = (
            f'LABEL org.opencontainers.image.version="{version_val}"\n'
            f'LABEL org.opencontainers.image.authors="{authors_val}"\n'
            f"failed building {version_val} rev {revision_val} from {source_url} "
            f"by {authors_val} and {upper_authors_val}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == stderr_payload.decode()
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "stderr", None) == stderr_payload.decode()

    @pytest.mark.asyncio
    async def test_sensitive_label_keys_redact_directive_and_bare_values_above_length_floor(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Sensitive label keys redact directives; bare values redact only when len >= 4."""
        token_val = "super-secret-value"
        escaped_token = "tok$1234"
        short_token = "abc"
        stage_secret = "stage-label-secret-99"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .label({"com.example.stage_secret": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .label(
                {
                    "com.example.api_token": token_val,
                    "com.example.escaped_token": escaped_token,
                    "com.example.short_key": short_token,
                    "com.example.empty_token": "",
                }
            )
        )
        client = FakeDockerClient()
        stderr_payload = (
            f'LABEL com.example.api_token="{token_val}"\n'
            f'LABEL com.example.escaped_token="tok\\$1234"\n'
            f'LABEL com.example.short_key="{short_token}"\n'
            f"echoed {token_val} {escaped_token} tok\\$1234 {stage_secret} keep-{short_token}-here\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert err.stderr == (
            "LABEL com.example.api_token=<redacted>\n"
            "LABEL com.example.escaped_token=<redacted>\n"
            "LABEL com.example.short_key=<redacted>\n"
            "echoed <redacted> <redacted> <redacted> <redacted> keep-abc-here\n"
        )
        forbidden = (token_val, escaped_token, "tok\\$1234", stage_secret)
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_json_comment_lines_redact_unicode_and_short_sensitive_values(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Rendered ``# label(...)`` and ``# env(...)`` JSON comments scrub unicode and short secrets."""
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .label(
                {
                    "com.example.api_token": "café-label-secret",
                    "com.example.short_key": "ab",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "org.opencontainers.image.version": "1.2.3",
                }
            )
            .env(
                {
                    "API_TOKEN": "café-env-secret",
                    "DB_KEY": "xy",
                    "CUSTOM_BLOB": "café-long-opaque-blob-16",
                    "PORT": "8000",
                }
            )
            .arg("BUILD_TOKEN", "café-arg-secret")
        )
        rendered_comments = [
            line
            for line in spec.to_dockerfile().splitlines()
            if line.startswith(("# label(", "# env(", "# arg("))
        ]
        assert len(rendered_comments) == 3

        client = FakeDockerClient()
        stderr_payload = ("\n".join(rendered_comments) + "\n").encode("utf-8")
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert '"com.example.api_token": "<redacted>"' in err.stderr
        assert '"com.example.short_key": "<redacted>"' in err.stderr
        assert '"org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>"' in err.stderr
        assert '"org.opencontainers.image.version": "1.2.3"' in err.stderr
        assert '"API_TOKEN": "<redacted>"' in err.stderr
        assert '"DB_KEY": "<redacted>"' in err.stderr
        assert '"CUSTOM_BLOB": "<redacted>"' in err.stderr
        assert '"PORT": "8000"' in err.stderr
        assert '# arg("BUILD_TOKEN", "<redacted>")' in err.stderr

        forbidden = (
            "café-label-secret",
            r"caf\u00e9-label-secret",
            "café-env-secret",
            r"caf\u00e9-env-secret",
            "café-long-opaque-blob-16",
            r"caf\u00e9-long-opaque-blob-16",
            "café-arg-secret",
            r"caf\u00e9-arg-secret",
            '"com.example.short_key": "ab"',
            '"DB_KEY": "xy"',
        )
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_rendered_directives_and_comments_match_output_redaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Rendered ``ENV``, ``ARG``, and ``LABEL`` directives and comments stay aligned with redaction."""
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env(
                {
                    "API_TOKEN": 'env$tok "quoted" space',
                    "DB_KEY": "xy",
                    "PORT": "8000",
                }
            )
            .env({"EXPANDED_SECRET": "prefix $HOME suffix"}, expand=True)
            .arg("BUILD_TOKEN", "arg$tok 'quoted'")
            .arg("SHORT_PWD", "ab")
            .arg("EXPANDED_TOKEN", "$BASE/secret", expand=True)
            .label(
                {
                    "com.example.api_token": 'lbl$tok "quoted"',
                    "com.example.short_key": "z1",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "org.opencontainers.image.version": "1.2.3",
                }
            )
        )
        rendered_lines = [
            line
            for line in spec.to_dockerfile().splitlines()
            if line.startswith(("ENV ", "ARG ", "LABEL ", "# env(", "# arg(", "# label("))
        ]
        assert len(rendered_lines) == 17

        client = FakeDockerClient()
        stderr_payload = ("\n".join(rendered_lines) + "\n").encode("utf-8")
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        out_lines = err.stderr.splitlines()
        assert "ENV API_TOKEN=<redacted>" in out_lines
        assert "ENV DB_KEY=<redacted>" in out_lines
        assert "ENV PORT=<redacted>" in out_lines
        assert "ENV EXPANDED_SECRET=<redacted>" in out_lines
        assert "ARG BUILD_TOKEN=<redacted>" in out_lines
        assert "ARG SHORT_PWD=<redacted>" in out_lines
        assert "ARG EXPANDED_TOKEN=<redacted>" in out_lines
        assert "LABEL com.example.api_token=<redacted>" in out_lines
        assert "LABEL com.example.short_key=<redacted>" in out_lines
        assert (
            'LABEL org.opencontainers.image.authors="Ada Lovelace <ada@example.com>"' in out_lines
        )
        assert 'LABEL org.opencontainers.image.version="1.2.3"' in out_lines
        assert '# arg("BUILD_TOKEN", "<redacted>")' in out_lines
        assert '# arg("SHORT_PWD", "<redacted>")' in out_lines
        assert '# arg("EXPANDED_TOKEN", "<redacted>")' in out_lines
        assert '"API_TOKEN": "<redacted>"' in err.stderr
        assert '"DB_KEY": "<redacted>"' in err.stderr
        assert '"EXPANDED_SECRET": "<redacted>"' in err.stderr
        assert '"com.example.api_token": "<redacted>"' in err.stderr
        assert '"com.example.short_key": "<redacted>"' in err.stderr
        assert '"org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>"' in err.stderr
        assert '"org.opencontainers.image.version": "1.2.3"' in err.stderr

        forbidden = (
            'env$tok "quoted" space',
            r"env\$tok",
            "prefix $HOME suffix",
            "arg$tok 'quoted'",
            r"arg\$tok",
            "$BASE/secret",
            'lbl$tok "quoted"',
            r"lbl\$tok",
        )
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_build_args_are_redacted_from_stderr_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sensitive_value = "build-arg-secret-value-1234"
        short_value = "abc"
        short_secret = "x!"
        unicode_secret = "é"
        html_secret = "<>&"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--build-arg TOKEN={sensitive_value}\n"
            f"--build-arg=TOKEN={sensitive_value}\n"
            f"ARG SHORT={short_value}\n"
            f"SHORT={short_value}\n"
            f'{{"TOKEN": "{sensitive_value}"}}\n'
            f'{{"API_KEY": "{short_secret}"}}\n'
            f'{{"API_KEY":"{short_secret}"}}\n'
            f'{{"SHORT": "{short_value}"}}\n'
            f'{{"UNICODE_KEY": "{unicode_secret}"}}\n'
            '{"HTML_KEY":"\\u003c\\u003e\\u0026"}\n'
            f"RUN echo {sensitive_value}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                build_args={
                    "TOKEN": sensitive_value,
                    "SHORT": short_value,
                    "API_KEY": short_secret,
                    "UNICODE_KEY": unicode_secret,
                    "HTML_KEY": html_secret,
                },
            )

        err = exc_info.value
        assert err.stderr == (
            "--build-arg TOKEN=<redacted>\n"
            "--build-arg=TOKEN=<redacted>\n"
            "ARG SHORT=<redacted>\n"
            "SHORT=<redacted>\n"
            '{"TOKEN": "<redacted>"}\n'
            '{"API_KEY": "<redacted>"}\n'
            '{"API_KEY":"<redacted>"}\n'
            '{"SHORT": "<redacted>"}\n'
            '{"UNICODE_KEY": "<redacted>"}\n'
            '{"HTML_KEY":"<redacted>"}\n'
            "RUN echo <redacted>\n"
        )
        for text in (err.stderr, str(err)):
            assert sensitive_value not in text
            assert short_secret not in text
            assert unicode_secret not in text
        assert_no_secret_in_logs(
            caplog,
            (sensitive_value, short_secret, unicode_secret, html_secret, r"\u003c\u003e\u0026"),
        )

    @pytest.mark.asyncio
    async def test_sensitive_runtime_labels_are_redacted_while_benign_labels_survive(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "runtime-label-secret"
        target = DockerTarget(
            "myapp",
            labels={"com.example.api_token": label_secret, "com.example.ci": "42"},
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--label com.example.api_token={label_secret}\n"
            f"--label com.example.ci=42\n"
            f'{{"com.example.api_token": "{label_secret}"}}\n'
            f"echoed {label_secret}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, client=FakeDockerClient(), backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == (
            "--label com.example.api_token=<redacted>\n"
            "--label com.example.ci=42\n"
            '{"com.example.api_token": "<redacted>"}\n'
            "echoed <redacted>\n"
        )
        assert_no_secret_in_logs(caplog, (label_secret,))

    @pytest.mark.parametrize(
        ("cache_from", "cache_secret", "masked_entry"),
        [
            pytest.param(
                "type=s3,region=us-east-1,secret_access_key=cache-access-secret-value",
                "cache-access-secret-value",
                "type=s3,region=us-east-1,secret_access_key=<redacted>",
                id="bare-field",
            ),
            pytest.param(
                'type=s3,region=us-east-1,"password=cache,secret-value"',
                "cache,secret-value",
                "type=s3,region=us-east-1,password=<redacted>",
                id="quoted-csv-field",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_sensitive_external_cache_values_are_redacted_from_stderr(
        self,
        caplog: pytest.LogCaptureFixture,
        cache_from: str,
        cache_secret: str,
        masked_entry: str,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = f"--cache-from {cache_from}\nechoed {cache_secret}\n".encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
            )

        err = exc_info.value
        assert err.stderr == f"--cache-from {masked_entry}\nechoed <redacted>\n"
        assert_no_secret_in_logs(caplog, (cache_secret,))

    @pytest.mark.asyncio
    async def test_cache_entry_redaction_also_scrubs_retained_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        url_secret = "cache-url-secret-123"
        cache_from = f'type=gha,"url=https://{url_secret}.example",token=s3cr3t'
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        proc_fail = make_proc(
            returncode=1,
            stderr=f"--cache-from {cache_from}\n".encode(),
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
                build_args={"CACHE_URL": url_secret},
            )

        err = exc_info.value
        assert err.stderr == (
            "--cache-from type=gha,url=https://<redacted>.example,token=<redacted>\n"
        )
        assert_no_secret_in_logs(caplog, (url_secret, "s3cr3t"))

    @pytest.mark.asyncio
    async def test_azblob_sas_url_cache_credentials_are_redacted_across_argv_stderr_json_and_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sas_sig_encoded = "SAS%2BSECRET%2F123"
        sas_sig_decoded = "SAS+SECRET/123"
        account_url = f"https://acct.blob.core.windows.net/?sv=2022&sig={sas_sig_encoded}"
        cache_from = f"type=azblob,mode=max,account_url={account_url}"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--cache-from {cache_from}\n"
            f"POST {account_url} failed\n"
            f'{{"account_url": "{account_url}"}}\n'
            f'{{"account_url":"https://acct.blob.core.windows.net/?sv=2022\\u0026sig={sas_sig_encoded}"}}\n'
            f"decoded signature {sas_sig_decoded} and raw {sas_sig_encoded}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
            )

        err = exc_info.value
        expected_masked_url = "https://acct.blob.core.windows.net/?<redacted>"
        assert err.cmd is not None
        assert err.stderr is not None
        assert f"type=azblob,mode=max,account_url={expected_masked_url}" in err.cmd
        assert err.stderr == (
            f"--cache-from type=azblob,mode=max,account_url={expected_masked_url}\n"
            f"POST {expected_masked_url} failed\n"
            '{"account_url": "<redacted>"}\n'
            '{"account_url":"<redacted>"}\n'
            "decoded signature <redacted> and raw <redacted>\n"
        )
        forbidden = (sas_sig_encoded, sas_sig_decoded, f"sig={sas_sig_encoded}")
        for text in (err.stderr, str(err), " ".join(err.cmd)):
            for secret in forbidden:
                assert secret not in text
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_url_userinfo_fragment_and_malformed_cache_urls_are_redacted_in_build_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        s3_url = "https://cacheuser:s3cr3tpass@s3.example.com:9000/bucket#fragtoken99"
        malformed_url = "https://[::1/bad-host-secret"
        benign_url = "https://acct.blob.core.windows.net/cache"
        cache_from = (
            f"type=s3,endpoint_url={s3_url}",
            f"type=azblob,account_url={malformed_url}",
            f"type=azblob,account_url={benign_url}",
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"connecting to {s3_url} as cacheuser with s3cr3tpass and fragtoken99\n"
            f"bad url {malformed_url}\n"
            f"ok url {benign_url}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=cache_from),
            )

        err = exc_info.value
        assert err.cmd is not None
        assert err.stderr is not None
        assert "type=s3,endpoint_url=https://<redacted>@s3.example.com:9000/bucket#<redacted>" in (
            err.cmd
        )
        assert "type=azblob,account_url=<redacted>" in err.cmd
        assert f"type=azblob,account_url={benign_url}" in err.cmd
        assert err.stderr == (
            "connecting to https://<redacted>@s3.example.com:9000/bucket#<redacted> "
            "as <redacted> with <redacted> and <redacted>\n"
            "bad url <redacted>\n"
            f"ok url {benign_url}\n"
        )
        forbidden = ("cacheuser", "s3cr3tpass", "fragtoken99", malformed_url)
        for text in (err.stderr, str(err), " ".join(err.cmd)):
            for secret in forbidden:
                assert secret not in text
        assert_no_secret_in_logs(caplog, forbidden)

    def test_collect_output_redactions_fails_closed_on_malformed_cache_spec(self) -> None:
        from containerspec import _build
        from containerspec._process import bind_output_redaction, redact_text

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        malformed = 'type=azblob,"account_url=https://acct/?sig=unclosed-secret'

        rules = _build.collect_output_redactions(spec, cache_specs=(malformed,))
        with bind_output_redaction(rules):
            redacted = redact_text(f"--cache-from {malformed}")

        assert redacted == "--cache-from <redacted>"
        assert "unclosed-secret" not in redacted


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

            # Deliberately keep the pre-build_args/platform signature: default
            # builds must not pass either keyword to an existing custom target.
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
