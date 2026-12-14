"""Real Docker builds for cache behaviour and invocation options."""

from __future__ import annotations

import contextlib
import os
import re
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.integration.helpers import (
    _CACHE_MARKER_COMMAND,
    _buildx_build_rendered_dockerfile,
    _default_buildkit_backend,
    _docker_inspect,
    _docker_run,
    _docker_run_with_entrypoint,
    _FailOnRebuildBackend,
    _native_docker_platform,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _temporary_buildx_container_builder,
)

if TYPE_CHECKING:
    from containerspec import ImageSpec

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


class TestCacheConsistency:
    @pytest.mark.asyncio
    async def test_same_spec_different_instance_same_tag(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Two independently constructed specs with same layers produce same tag and hit cache."""
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        syntax = _pin_e2e_syntax()
        assert spec_a.tag("test", client=None, syntax=syntax) == spec_b.tag(
            "test", client=None, syntax=syntax
        )

        name = docker_tag_factory("containerspec-test-cache")
        built_a = await spec_a.build(name, syntax=syntax)
        built_b = await spec_b.build(
            name,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert built_a.tag == built_b.tag

    @pytest.mark.asyncio
    async def test_relocated_identical_directory_builds_end_to_end(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Relocated directories share tags and hit BuildKit's COPY layer cache on a tag miss."""
        from containerspec import ImageSpec

        run_nonce = uuid.uuid4().hex
        worker_1 = tmp_path / "run-1" / "worker-r1"
        worker_2 = tmp_path / "run-2" / "worker-r2"
        fixed_ts = (1_700_000_000, 1_700_000_000)
        for tree in (worker_1, worker_2):
            (tree / "sub").mkdir(parents=True)
            (tree / "main.py").write_text(f"print('relocated-ok-{run_nonce}')\n")
            (tree / "sub" / "mod.py").write_text("VALUE = 7\n")
            # Normalize mtimes bottom-up so both scratch directories have identical
            # file metadata across builder versions.
            for entry in (tree / "main.py", tree / "sub" / "mod.py", tree / "sub", tree):
                os.utime(entry, fixed_ts)

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        base_1 = (
            ImageSpec.from_registry(pinned_alpine)
            .copy(str(worker_1), "/app")
            .run_commands("od -An -tx1 -N16 /dev/urandom > /etc/layer-id")
        )
        base_2 = (
            ImageSpec.from_registry(pinned_alpine)
            .copy(str(worker_2), "/app")
            .run_commands("od -An -tx1 -N16 /dev/urandom > /etc/layer-id")
        )

        name_1 = docker_tag_factory("containerspec-test-reloc-a")
        name_2 = docker_tag_factory("containerspec-test-reloc-b")
        syntax = _pin_e2e_syntax()
        assert base_1.tag(name_1, client=None, syntax=syntax) == base_2.tag(
            name_1, client=None, syntax=syntax
        )

        spec_1 = base_1.env({"BUILD_VARIANT": "1"}).entrypoint([])
        spec_2 = base_2.env({"BUILD_VARIANT": "2"}).entrypoint([])
        assert spec_1.tag(name_1, client=None, syntax=syntax) != spec_2.tag(
            name_1, client=None, syntax=syntax
        )

        built_1 = await spec_1.build(name_1, backend=_default_buildkit_backend(), syntax=syntax)
        cached_1 = await (
            base_2.env({"BUILD_VARIANT": "1"})
            .entrypoint([])
            .build(
                name_1,
                backend=_FailOnRebuildBackend(supports_buildkit=True),
                syntax=syntax,
            )
        )
        assert cached_1.tag == built_1.tag

        # Trailing ENV forces a tag miss so BuildKit must execute from worker_2.
        # Because staged COPY paths are host-path-independent, BuildKit hits cache
        # on COPY + RUN and preserves the exact random /etc/layer-id from built_1.
        built_2 = await spec_2.build(name_2, backend=_default_buildkit_backend(), syntax=syntax)
        check_1 = _docker_run(built_1.tag, "cat", "/etc/layer-id", timeout=30)
        check_2 = _docker_run(
            built_2.tag,
            "sh",
            "-c",
            "cat /etc/layer-id && echo '---' && cat /app/main.py "
            "&& cat /app/sub/mod.py && test ! -e /app/worker-r2",
            timeout=30,
        )
        assert check_1.returncode == 0, check_1.stderr.decode()
        assert check_2.returncode == 0, check_2.stderr.decode()
        layer_id_1 = check_1.stdout.decode().strip()
        layer_id_2, rest = check_2.stdout.decode().split("---\n", 1)
        assert layer_id_1
        assert layer_id_2.strip() == layer_id_1
        assert f"relocated-ok-{run_nonce}" in rest
        assert "VALUE = 7" in rest


class TestBuildInvocationOptions:
    """Real-engine proof that invocation inputs reach the builder and its identity."""

    @pytest.mark.asyncio
    async def test_build_args_reach_the_build_and_change_the_tag(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("GREETING", "world")
            .run_commands('echo "hello $GREETING" > /etc/greeting')
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-build-args")
        syntax = _pin_e2e_syntax()
        default_built = await spec.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        with_args = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            build_args={"GREETING": "containerspec"},
            syntax=syntax,
        )

        assert with_args.tag != default_built.tag
        override = _docker_run(with_args.tag, "cat", "/etc/greeting")
        assert override.returncode == 0, override.stderr.decode()
        assert override.stdout.strip() == b"hello containerspec"
        fallback = _docker_run(default_built.tag, "cat", "/etc/greeting")
        assert fallback.returncode == 0, fallback.stderr.decode()
        assert fallback.stdout.strip() == b"hello world"

    @pytest.mark.asyncio
    async def test_runtime_labels_apply_on_export_and_stay_out_of_identity(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerTarget, ImageSpec

        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-runtime-labels")
        syntax = _pin_e2e_syntax()

        first = await spec.build(
            DockerTarget(name, labels={"com.example.ci": "123"}),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert first.cached is False
        assert first.tag == spec.tag(name, client=None, syntax=syntax)
        (config,) = _docker_inspect(first.tag)
        labels = config["Config"]["Labels"]  # type: ignore[index]
        assert labels["com.example.ci"] == "123"

        second = await spec.build(
            DockerTarget(name, labels={"com.example.ci": "456"}),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert second.cached is True
        assert second.tag == first.tag
        (unchanged,) = _docker_inspect(second.tag)
        assert unchanged["Config"]["Labels"]["com.example.ci"] == "123"  # type: ignore[index]

    @pytest.mark.asyncio
    async def test_external_local_cache_is_written_and_reused(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BuildKitBackend, ImageSpec

        cache_dir = tmp_path / "buildkit-cache"
        cache_dir.mkdir()
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(_CACHE_MARKER_COMMAND)
            .entrypoint([])
        )
        syntax = _pin_e2e_syntax()

        configured_builder = os.environ.get("BUILDX_BUILDER") or None
        with (
            contextlib.nullcontext(configured_builder)
            if configured_builder is not None
            else _temporary_buildx_container_builder()
        ) as export_builder:
            cold = await spec.build(
                docker_tag_factory("containerspec-test-local-cache-out"),
                backend=BuildKitBackend(
                    builder=export_builder,
                    cache_to=(f"type=local,dest={cache_dir},mode=max",),
                ),
                syntax=syntax,
            )
        assert any(cache_dir.iterdir()), "BuildKit wrote no external local cache entries"
        cold_result = _docker_run(cold.tag, "cat", "/etc/cache-marker")
        assert cold_result.returncode == 0, cold_result.stderr.decode()
        cold_marker = cold_result.stdout.strip()
        assert len(cold_marker) == 32

        # Build on a fresh builder with an empty internal cache so only the
        # exported local cache can reproduce the nondeterministic marker.
        with _temporary_buildx_container_builder() as import_builder:
            warm = await spec.build(
                docker_tag_factory("containerspec-test-local-cache-in"),
                backend=BuildKitBackend(
                    builder=import_builder,
                    cache_from=(f"type=local,src={cache_dir}",),
                ),
                syntax=syntax,
            )
        warm_result = _docker_run(warm.tag, "cat", "/etc/cache-marker")
        assert warm_result.returncode == 0, warm_result.stderr.decode()
        assert warm_result.stdout.strip() == cold_marker

    @pytest.mark.asyncio
    async def test_native_platform_changes_the_tag_and_builds(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        native_platform = _native_docker_platform()
        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-native-platform")
        syntax = _pin_e2e_syntax()

        built = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            platform=native_platform,
            syntax=syntax,
        )

        assert built.tag == spec.tag(name, client=None, platform=native_platform, syntax=syntax)
        assert built.tag != spec.tag(name, client=None, syntax=syntax)
        (config,) = _docker_inspect(built.tag)
        assert config["Architecture"] == native_platform.split("/")[1]

    @pytest.mark.asyncio
    async def test_target_stage_builds_the_named_stage_and_enriches_from_it(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        builder_stage = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands(
                "printf 'intermediate-stage\\n' > /etc/builder-marker",
                "mkdir -p /srv && printf 'intermediate-artifact\\n' > /srv/artifact",
            )
            .user(uid=1100, gid=1100, name="builder", alpine=True)
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(pinned_alpine)
            .copy_from_stage(builder_stage, "/srv/artifact", "/srv/artifact")
            .env({"HF_HOME": "/var/lib/runtime-hf"})
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
            .user(uid=1200, gid=1200, name="runtime", alpine=True)
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-target-stage")
        syntax = _pin_e2e_syntax()

        untargeted = await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        targeted = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            target_stage="BUILDER",
            syntax=syntax,
        )

        assert targeted.cached is False
        # Case-insensitive input is canonicalized to the declared spelling.
        assert targeted.tag == runtime.tag(name, client=None, target_stage="BUILDER", syntax=syntax)
        assert targeted.tag == runtime.tag(name, client=None, target_stage="builder", syntax=syntax)
        assert targeted.tag != untargeted.tag
        # Enrichment comes from the targeted stage, not the final runtime stage.
        assert (targeted.uid, targeted.hf_home) == (1100, "/home/builder/.cache/huggingface")
        assert (untargeted.uid, untargeted.hf_home) == (1200, "/var/lib/runtime-hf")

        intermediate_check = _docker_run_with_entrypoint(
            targeted.tag,
            "",
            "sh",
            "-c",
            "test ! -e /etc/runtime-marker && cat /etc/builder-marker && cat /srv/artifact",
        )
        assert intermediate_check.returncode == 0, intermediate_check.stderr.decode()
        assert intermediate_check.stdout == b"intermediate-stage\nintermediate-artifact\n"

        runtime_check = _docker_run(
            untargeted.tag,
            "sh",
            "-c",
            "test ! -e /etc/builder-marker && cat /etc/runtime-marker && cat /srv/artifact",
        )
        assert runtime_check.returncode == 0, runtime_check.stderr.decode()
        assert runtime_check.stdout == b"runtime-stage\nintermediate-artifact\n"

    @pytest.mark.asyncio
    async def test_target_stage_build_ignores_a_missing_downstream_copy_source(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        missing_source = tmp_path / "missing-artifact.txt"
        builder_stage = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands("printf 'builder-stage\\n' > /etc/builder-marker")
            .with_stage("builder")
        )
        # The copy source exists only as a content hash, so a full build fails at
        # staging while the targeted builder build never reads it.
        runtime = (
            ImageSpec.from_registry(pinned_alpine, stage_name="runtime")
            .copy_from_stage(builder_stage, "/etc/builder-marker", "/etc/builder-marker")
            .copy(
                str(missing_source),
                "/app/artifact.txt",
                content_hash="sha256:" + "ab" * 32,
            )
            .run_commands("printf 'runtime-stage\\n' > /etc/runtime-marker")
        )
        name = docker_tag_factory("containerspec-test-target-stage-missing-source")
        syntax = _pin_e2e_syntax()

        built = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            target_stage="builder",
            syntax=syntax,
        )

        assert built.cached is False
        # The targeted tag is exactly the tag a standalone build of the stage produces.
        assert built.tag == builder_stage.spec.tag(name, client=None, syntax=syntax)
        assert built.tag == runtime.tag(name, client=None, target_stage="builder", syntax=syntax)

        builder_check = _docker_run_with_entrypoint(
            built.tag, "", "sh", "-c", "cat /etc/builder-marker && test ! -e /etc/runtime-marker"
        )
        assert builder_check.returncode == 0, builder_check.stderr.decode(errors="replace")
        assert builder_check.stdout == b"builder-stage\n"

        # The same source fails the build once the runtime stage is reachable.
        with pytest.raises(FileNotFoundError, match=re.escape(missing_source.name)):
            await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)

    @pytest.mark.asyncio
    async def test_no_cache_bypasses_the_local_cache_and_regenerates_layers(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(_CACHE_MARKER_COMMAND)
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-no-cache")
        syntax = _pin_e2e_syntax()

        warm = await spec.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        assert warm.cached is False
        warm_check = _docker_run(warm.tag, "cat", "/etc/cache-marker")
        assert warm_check.returncode == 0, warm_check.stderr.decode()
        warm_marker = warm_check.stdout.strip()
        assert len(warm_marker) == 32

        forced = await spec.build(
            name,
            backend=_default_buildkit_backend(),
            no_cache=True,
            syntax=syntax,
        )
        assert forced.cached is False
        assert forced.tag == warm.tag
        forced_check = _docker_run(forced.tag, "cat", "/etc/cache-marker")
        assert forced_check.returncode == 0, forced_check.stderr.decode()
        assert forced_check.stdout.strip() != warm_marker

    @pytest.mark.asyncio
    async def test_no_cache_filter_regenerates_only_the_filtered_stage(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        pinned_alpine = _pin_e2e_image("alpine:3.20")
        upstream = (
            ImageSpec.from_registry(pinned_alpine)
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/upstream-marker"
            )
            .with_stage("upstream")
        )
        runtime = (
            ImageSpec.from_registry(pinned_alpine, stage_name="runtime")
            .copy_from_stage(upstream, "/etc/upstream-marker", "/etc/upstream-marker")
            .run_commands(
                "head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \\n' > /etc/runtime-marker"
            )
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-no-cache-filter")
        syntax = _pin_e2e_syntax()

        def _marker(tag: str, path: str) -> bytes:
            result = _docker_run(tag, "cat", path)
            assert result.returncode == 0, result.stderr.decode()
            return result.stdout.strip()

        warm = await runtime.build(name, backend=_default_buildkit_backend(), syntax=syntax)
        assert warm.cached is False
        warm_upstream = _marker(warm.tag, "/etc/upstream-marker")
        warm_runtime = _marker(warm.tag, "/etc/runtime-marker")
        assert len(warm_upstream) == 32
        assert len(warm_runtime) == 32

        forced = await runtime.build(
            name,
            backend=_default_buildkit_backend(),
            no_cache_filter=("RUNTIME",),
            syntax=syntax,
        )
        assert forced.cached is False
        assert forced.tag == warm.tag
        # The filtered stage rebuilds; the upstream stage keeps BuildKit's cache.
        assert _marker(forced.tag, "/etc/runtime-marker") != warm_runtime
        assert _marker(forced.tag, "/etc/upstream-marker") == warm_upstream


class TestBuildkitCacheSharing:
    """Two isolated builders share layers between ``build()`` and raw ``buildx``.

    The repository keeps a rendered Dockerfile whose base reference carries a
    digest pin. Reading the pin back with ``load_dockerfile_pins()`` feeds both
    ``build(resolved_digests=...)`` and ``to_dockerfile(resolved_digests=...)``,
    and the repository-relative staging that ``context_dir=`` enables lets the
    two builds emit matching ``COPY`` selectors. Each direction stamps a fresh
    random marker in a ``RUN`` layer after that copy, so an equal marker on the
    other builder can only come from the exported ``type=local,mode=max`` cache.
    """

    @staticmethod
    def _write_and_reload_pins(
        spec: ImageSpec,
        dockerfile_path: Path,
        *,
        pins: Mapping[str, str],
        syntax: str,
    ) -> dict[str, str]:
        from containerspec import load_dockerfile_pins

        dockerfile_path.write_text(
            spec.to_dockerfile(resolved_digests=pins, syntax=syntax), encoding="utf-8"
        )
        # Read pins back from the committed Dockerfile so both build() and raw
        # buildx consume the loaded mapping rather than an in-memory copy.
        loaded_pins = load_dockerfile_pins(dockerfile_path)
        assert loaded_pins == pins
        return loaded_pins

    @staticmethod
    async def _assert_bidirectional_buildkit_cache_sharing(
        *,
        tmp_path: Path,
        repo: Path,
        dockerfile_path: Path,
        build_spec: Callable[[], ImageSpec],
        invalidate_source: Callable[[], object],
        pins: Mapping[str, str],
        syntax: str,
        tag_prefix: str,
        docker_tag_factory: Callable[[str], str],
        verify_built_image: Callable[[str], None] | None = None,
    ) -> None:
        from containerspec import BuildKitBackend

        spec = build_spec()
        loaded_pins = TestBuildkitCacheSharing._write_and_reload_pins(
            spec, dockerfile_path, pins=pins, syntax=syntax
        )

        def read_marker(tag: str) -> bytes:
            result = _docker_run(tag, "cat", "/etc/cache-marker", timeout=30)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            marker = result.stdout.strip()
            assert len(marker) == 32, marker
            return marker

        export_cache = tmp_path / f"{tag_prefix}-from-build"
        export_cache.mkdir()
        import_cache = tmp_path / f"{tag_prefix}-from-raw"
        import_cache.mkdir()

        with (
            _temporary_buildx_container_builder() as spec_builder,
            _temporary_buildx_container_builder() as raw_builder,
        ):
            built = await spec.build(
                docker_tag_factory(f"containerspec-test-{tag_prefix}-build-export"),
                backend=BuildKitBackend(
                    builder=spec_builder,
                    cache_to=(f"type=local,dest={export_cache},mode=max",),
                ),
                resolved_digests=loaded_pins,
                syntax=syntax,
            )
            built_marker = read_marker(built.tag)
            assert any(export_cache.iterdir()), "build() exported no local cache entries"
            if verify_built_image is not None:
                verify_built_image(built.tag)

            raw_from_build_tag = (
                f"{docker_tag_factory(f'containerspec-test-{tag_prefix}-raw-hit')}:latest"
            )
            raw_import = _buildx_build_rendered_dockerfile(
                context=repo,
                dockerfile=dockerfile_path,
                tag=raw_from_build_tag,
                builder=raw_builder,
                cache_from=export_cache,
            )
            assert raw_import.returncode == 0, raw_import.stderr.decode(errors="replace")
            assert read_marker(raw_from_build_tag) == built_marker, (
                "raw docker buildx build did not reuse the cache exported by build()"
            )

            # Mutate a copied file so every layer below COPY is distinct and the
            # spec builder cannot satisfy the reverse direction from its own cache.
            invalidate_source()
            second_spec = build_spec()
            raw_exported_tag = (
                f"{docker_tag_factory(f'containerspec-test-{tag_prefix}-raw-export')}:latest"
            )
            raw_export = _buildx_build_rendered_dockerfile(
                context=repo,
                dockerfile=dockerfile_path,
                tag=raw_exported_tag,
                builder=raw_builder,
                cache_to=import_cache,
            )
            assert raw_export.returncode == 0, raw_export.stderr.decode(errors="replace")
            raw_marker = read_marker(raw_exported_tag)
            assert raw_marker != built_marker, "the second direction reused the first marker"
            assert any(import_cache.iterdir()), "raw docker buildx build exported no cache"

            imported = await second_spec.build(
                docker_tag_factory(f"containerspec-test-{tag_prefix}-build-hit"),
                backend=BuildKitBackend(
                    builder=spec_builder,
                    cache_from=(f"type=local,src={import_cache}",),
                ),
                resolved_digests=loaded_pins,
                syntax=syntax,
            )
            assert read_marker(imported.tag) == raw_marker, (
                "build() did not reuse the cache exported by raw docker buildx build"
            )

    @pytest.mark.asyncio
    async def test_buildkit_cache_sharing_between_build_and_raw_buildx(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        repo = tmp_path / "repo"
        (repo / "app" / "config").mkdir(parents=True)
        (repo / "app" / "settings.txt").write_text("first direction\n", encoding="utf-8")
        (repo / "app" / "config" / "values.txt").write_text("value\n", encoding="utf-8")
        (repo / "app" / "debug.log").write_text("excluded from the build\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("**/*.log\n", encoding="utf-8")
        syntax = _pin_e2e_syntax()
        pinned_base = _pin_e2e_image("alpine:3.20")
        base_ref, separator, base_digest = pinned_base.partition("@")
        assert separator == "@", pinned_base

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base_ref, context_dir=repo)
                .copy(
                    "app",
                    "/app",
                    ignore=load_dockerignore(repo / ".dockerignore", subdir="app"),
                )
                .run_commands(_CACHE_MARKER_COMMAND)
                .entrypoint([])
            )

        await self._assert_bidirectional_buildkit_cache_sharing(
            tmp_path=tmp_path,
            repo=repo,
            dockerfile_path=repo / "Dockerfile",
            build_spec=build_spec,
            invalidate_source=lambda: (repo / "app" / "settings.txt").write_text(
                "second direction\n", encoding="utf-8"
            ),
            pins={base_ref: base_digest},
            syntax=syntax,
            tag_prefix="cache",
            docker_tag_factory=docker_tag_factory,
        )

    @pytest.mark.asyncio
    async def test_staged_dockerignore_does_not_refilter_selected_context_sources(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        (repo / "scripts").mkdir(parents=True)
        (repo / "debug.log").write_text("included-debug-log\n", encoding="utf-8")
        (repo / "scripts" / "run.sh").write_text("#!/bin/sh\necho script-ok\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\nscripts\n", encoding="utf-8")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy(".", "/app", ignore=())
            .copy("scripts", "/scripts")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-ignorefile-neutralized"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        debug_log = _docker_run(built.tag, "cat", "/app/debug.log", timeout=30)
        assert debug_log.returncode == 0, debug_log.stderr.decode(errors="replace")
        assert debug_log.stdout.decode().strip() == "included-debug-log"

        script = _docker_run(built.tag, "cat", "/scripts/run.sh", timeout=30)
        assert script.returncode == 0, script.stderr.decode(errors="replace")
        assert "echo script-ok" in script.stdout.decode()

    @pytest.mark.asyncio
    async def test_direct_buildkit_backend_respects_context_dockerignore(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "keep.txt").write_text("kept-file\n", encoding="utf-8")
        (repo / "debug.log").write_text("ignored-debug-log\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("debug.log\n", encoding="utf-8")

        tag = f"{docker_tag_factory('containerspec-test-direct-dockerignore')}:latest"
        dockerfile = f"FROM {_pin_e2e_image('alpine:3.20')}\nCOPY . /app\n"
        await _default_buildkit_backend().solve_and_export(
            dockerfile=dockerfile,
            tag=tag,
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(repo),
        )

        check = _docker_run(
            tag,
            "sh",
            "-c",
            "test -f /app/keep.txt && test ! -e /app/debug.log && cat /app/keep.txt",
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode(errors="replace")
        assert check.stdout.decode().strip() == "kept-file"

    @pytest.mark.asyncio
    async def test_root_copy_buildkit_cache_sharing_with_staged_dockerignore(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        repo = tmp_path / "repo"
        (repo / "app").mkdir(parents=True)
        (repo / "app" / "settings.txt").write_text("root-first-direction\n", encoding="utf-8")
        (repo / "debug.log").write_text("excluded from the build\n", encoding="utf-8")
        # Deliberately omit .dockerignore itself so the staged context root carries it.
        (repo / ".dockerignore").write_text("**/*.log\n", encoding="utf-8")

        syntax = _pin_e2e_syntax()
        pinned_base = _pin_e2e_image("alpine:3.20")
        base_ref, separator, base_digest = pinned_base.partition("@")
        assert separator == "@", pinned_base

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base_ref, context_dir=repo)
                .copy(".", "/app", ignore=load_dockerignore(repo / ".dockerignore"))
                .run_commands(_CACHE_MARKER_COMMAND)
                .entrypoint([])
            )

        def verify_root_copy_image(tag: str) -> None:
            excluded_check = _docker_run(tag, "sh", "-c", "test ! -e /app/debug.log")
            assert excluded_check.returncode == 0, excluded_check.stderr.decode(errors="replace")
            ignore_present = _docker_run(tag, "test", "-f", "/app/.dockerignore", timeout=30)
            assert ignore_present.returncode == 0, ignore_present.stderr.decode(errors="replace")

        # Keep the rendered Dockerfile outside repo so COPY . sees identical inputs on both builders.
        await self._assert_bidirectional_buildkit_cache_sharing(
            tmp_path=tmp_path,
            repo=repo,
            dockerfile_path=tmp_path / "Dockerfile",
            build_spec=build_spec,
            invalidate_source=lambda: (repo / "app" / "settings.txt").write_text(
                "root-second-direction\n", encoding="utf-8"
            ),
            pins={base_ref: base_digest},
            syntax=syntax,
            tag_prefix="root-cache",
            docker_tag_factory=docker_tag_factory,
            verify_built_image=verify_root_copy_image,
        )


_PLAIN_PROGRESS_STEP_RE = re.compile(r"^#(?P<step>\d+) \[[^\]]*\] (?P<command>.*)$", re.MULTILINE)


class TestSystemUpdateCacheControls:
    """Real builds proving the update cache controls reach Docker.

    ``no_cache=True`` must leave the base image's own cache-cleanup hook in
    place while cleaning in the same layer, and its cache-bust value read must keep
    the update insulated from a custom ``SHELL``. A new cache-bust token must
    re-run the update and leave every layer rendered before the ``ARG``
    declaration cached, which is the placement the documentation recommends;
    BuildKit additionally rebuilds the later ``RUN`` steps, while a ``COPY``
    rendered after the declaration keeps its cache. Each case uses its own
    ephemeral builder so the package caches it writes neither depend on nor
    disturb the cache of the tests around it.
    """

    @classmethod
    def _assert_step_outcome(cls, log: str, command_needle: str, expected: str) -> None:
        """Assert that the plain-progress step naming ``command_needle`` was ``CACHED`` or ``RAN``."""
        commands = {
            int(match["step"]): match["command"] for match in _PLAIN_PROGRESS_STEP_RE.finditer(log)
        }
        for step, command in commands.items():
            if command_needle not in command:
                continue
            if re.search(rf"^#{step} CACHED$", log, re.MULTILINE):
                outcome = "CACHED"
            else:
                assert re.search(rf"^#{step} DONE ", log, re.MULTILINE), (
                    f"build step {step} neither completed nor reported a cache hit:\n{log}"
                )
                outcome = "RAN"
            assert outcome == expected, (
                f"build step {step} ({command_needle!r}) was {outcome}, expected {expected}:\n{log}"
            )
            return
        raise AssertionError(f"no build step containing {command_needle!r} in:\n{log}")

    @staticmethod
    def _read_marker(tag: str) -> bytes:
        result = _docker_run(tag, "cat", "/etc/cache-marker", timeout=30)
        assert result.returncode == 0, result.stderr.decode(errors="replace")
        return result.stdout.strip()

    @staticmethod
    def _build_token_a_a_b(
        spec: ImageSpec,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
        label: str,
    ) -> tuple[list[str], list[str]]:
        """Build ``spec`` for token A, then A again, then B on one fresh builder.

        Returns the three tags and their plain-progress logs, so each test can
        state which step Docker cached and which it re-ran for each token.
        """
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(spec.to_dockerfile(syntax=_pin_e2e_syntax()), encoding="utf-8")
        tags = [
            f"{docker_tag_factory(f'containerspec-test-{label}-{index}')}:latest"
            for index in range(3)
        ]
        logs: list[str] = []
        with _temporary_buildx_container_builder() as builder:
            for tag, token in zip(tags, ("token-a", "token-a", "token-b"), strict=True):
                build = _buildx_build_rendered_dockerfile(
                    context=tmp_path,
                    dockerfile=dockerfile,
                    tag=tag,
                    builder=builder,
                    build_args={"SECURITY_UPDATE": token},
                    progress="plain",
                )
                assert build.returncode == 0, build.stderr.decode(errors="replace")
                logs.append(build.stderr.decode(errors="replace"))
        return tags, logs

    @pytest.mark.asyncio
    async def test_no_cache_update_keeps_the_base_cleanup_hook_under_a_broken_shell(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BuildKitBackend, ImageSpec

        base = _pin_e2e_image("debian:bookworm-slim")
        spec = (
            ImageSpec.from_registry(base)
            .shell(["/bin/false"])
            .arg("SECURITY_UPDATE", "0000")
            .apt_update(no_cache=True, cache_bust_arg="SECURITY_UPDATE")
            .entrypoint([])
        )
        with _temporary_buildx_container_builder() as builder:
            built = await spec.build(
                docker_tag_factory("containerspec-test-update-no-cache"),
                backend=BuildKitBackend(builder=builder),
                build_args={"SECURITY_UPDATE": uuid.uuid4().hex},
                syntax=_pin_e2e_syntax(),
            )

        def read(tag: str, *cmd: str) -> bytes:
            result = _docker_run(tag, *cmd, timeout=60)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            return result.stdout

        # The base hook survives byte for byte, so the cache-enabling prelude
        # never ran; ``ls`` finds nothing, so the same-layer cleanup did.
        assert read(built.tag, "cat", "/etc/apt/apt.conf.d/docker-clean") == read(
            base, "cat", "/etc/apt/apt.conf.d/docker-clean"
        )
        assert read(built.tag, "sh", "-c", "ls -A /var/lib/apt/lists | wc -l").strip() == b"0"

    @pytest.mark.asyncio
    async def test_a_new_cache_bust_token_reruns_only_the_update_layer(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        upstream = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .run_commands(_CACHE_MARKER_COMMAND)
            .with_stage("upstream")
        )
        runtime = (
            ImageSpec.from_stage(upstream)
            .arg("SECURITY_UPDATE", "token-a")
            .apt_update(cache_bust_arg="SECURITY_UPDATE")
            .entrypoint([])
        )
        tags, logs = self._build_token_a_a_b(
            runtime, tmp_path, docker_tag_factory, "update-two-stage"
        )
        cold, repeated, busted = logs

        self._assert_step_outcome(cold, "cache-marker", "RAN")
        self._assert_step_outcome(cold, "apt-get upgrade", "RAN")
        self._assert_step_outcome(repeated, "cache-marker", "CACHED")
        self._assert_step_outcome(repeated, "apt-get upgrade", "CACHED")
        self._assert_step_outcome(busted, "cache-marker", "CACHED")
        self._assert_step_outcome(busted, "apt-get upgrade", "RAN")
        # Only the update layer re-ran: its upstream nondeterministic layer kept
        # both its cache hit and the marker value it wrote on the first build.
        assert self._read_marker(tags[2]) == self._read_marker(tags[0])

    @pytest.mark.asyncio
    async def test_a_new_cache_bust_token_keeps_work_rendered_above_the_arg_cached(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        (tmp_path / "requirements.txt").write_text("httpx==0.28.1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"), context_dir=tmp_path)
            .copy("requirements.txt", "/app/requirements.txt")
            .run_commands(_CACHE_MARKER_COMMAND)
            .arg("SECURITY_UPDATE", "token-a")
            .apt_update(cache_bust_arg="SECURITY_UPDATE")
            .entrypoint([])
        )
        tags, logs = self._build_token_a_a_b(spec, tmp_path, docker_tag_factory, "update-arg-last")
        cold, repeated, busted = logs

        self._assert_step_outcome(cold, "COPY requirements.txt", "RAN")
        self._assert_step_outcome(cold, "cache-marker", "RAN")
        self._assert_step_outcome(cold, "apt-get upgrade", "RAN")
        self._assert_step_outcome(repeated, "COPY requirements.txt", "CACHED")
        self._assert_step_outcome(repeated, "cache-marker", "CACHED")
        self._assert_step_outcome(repeated, "apt-get upgrade", "CACHED")
        # The ARG follows the copied dependency manifest and the marker, so a new
        # token leaves both layers, their cache hits, and the marker value the
        # first build wrote intact.
        self._assert_step_outcome(busted, "COPY requirements.txt", "CACHED")
        self._assert_step_outcome(busted, "cache-marker", "CACHED")
        self._assert_step_outcome(busted, "apt-get upgrade", "RAN")
        assert self._read_marker(tags[2]) == self._read_marker(tags[0])

    @pytest.mark.asyncio
    async def test_a_new_cache_bust_token_rebuilds_work_rendered_below_the_arg(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        (tmp_path / "requirements.txt").write_text("httpx==0.28.1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"), context_dir=tmp_path)
            .arg("SECURITY_UPDATE", "token-a")
            .copy("requirements.txt", "/app/requirements.txt")
            .run_commands(_CACHE_MARKER_COMMAND)
            .apt_update(cache_bust_arg="SECURITY_UPDATE")
            .entrypoint([])
        )
        _tags, logs = self._build_token_a_a_b(
            spec, tmp_path, docker_tag_factory, "update-arg-first"
        )
        cold, repeated, busted = logs

        self._assert_step_outcome(cold, "COPY requirements.txt", "RAN")
        self._assert_step_outcome(cold, "cache-marker", "RAN")
        self._assert_step_outcome(cold, "apt-get upgrade", "RAN")
        self._assert_step_outcome(repeated, "COPY requirements.txt", "CACHED")
        self._assert_step_outcome(repeated, "cache-marker", "CACHED")
        self._assert_step_outcome(repeated, "apt-get upgrade", "CACHED")
        # BuildKit gives every RUN step the ARGs declared before it, so this
        # ordering rebuilds the marker RUN as well, while the COPY before it is
        # keyed on its inputs alone and stays cached. The documentation tells
        # callers to declare the ARG directly above the update to avoid that.
        self._assert_step_outcome(busted, "COPY requirements.txt", "CACHED")
        self._assert_step_outcome(busted, "cache-marker", "RAN")
        self._assert_step_outcome(busted, "apt-get upgrade", "RAN")
