"""Real Docker builds for image targets, tags, and multi-stage composition."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.integration.helpers import (
    _CACHE_MARKER_COMMAND,
    _buildx_build_rendered_dockerfile,
    _debugfs_cat,
    _default_buildkit_backend,
    _docker,
    _docker_run,
    _docker_run_with_entrypoint,
    _e2e_syntax_for_backend,
    _FailOnRebuildBackend,
    _local_image_id,
    _local_image_labels,
    _make_backend,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _read_file_from_oci_tar,
    _require_docker_ok,
    _temporary_buildx_container_builder,
)

if TYPE_CHECKING:
    from containerspec import BuiltImage, DockerfileSpec

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


class TestOciTargetBuild:
    @pytest.mark.asyncio
    async def test_oci_tarball_builds(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec, OciTarget

        marker = tmp_path / "oci-marker.txt"
        marker_bytes = b"containerspec-oci-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .copy(str(marker), "/etc/containerspec-oci-marker.txt")
            .entrypoint([])
        )
        oci_path = tmp_path / "image.tar"
        result = await spec.build(
            OciTarget(path=str(oci_path)),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert oci_path.exists()
        assert result.path == str(oci_path)
        assert (tmp_path / "image.tar.containerspec.json").exists()
        assert (
            _read_file_from_oci_tar(oci_path, "/etc/containerspec-oci-marker.txt") == marker_bytes
        )


class TestFirecrackerRootfsBuild:
    @pytest.mark.asyncio
    async def test_rootfs_alpine_builds(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        marker = tmp_path / "rootfs-marker.txt"
        marker_bytes = b"containerspec-rootfs-copy-ok\n"
        marker.write_bytes(marker_bytes)

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("openrc")
            .copy(str(marker), "/etc/containerspec-rootfs-marker.txt")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        result = await spec.build(
            FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert rootfs_path.exists()
        assert result.path == str(rootfs_path)
        assert (tmp_path / "rootfs.ext4.containerspec.json").exists()
        assert _debugfs_cat(rootfs_path, "/etc/containerspec-rootfs-marker.txt") == marker_bytes

    @pytest.mark.asyncio
    async def test_rootfs_second_build_skips(self, tmp_path: Path) -> None:
        from containerspec import FirecrackerRootfsTarget, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("openrc")
            .entrypoint([])
        )
        rootfs_path = tmp_path / "rootfs.ext4"
        target = FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=256, converter="mke2fs")
        syntax = _pin_e2e_syntax()
        first = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        first_inode = os.stat(rootfs_path).st_ino
        second = await spec.build(
            target,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert first.hash == second.hash
        assert first.path == second.path
        assert os.stat(rootfs_path).st_ino == first_inode


class TestConcurrentBuilds:
    @pytest.mark.asyncio
    async def test_concurrent_different_specs(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec_a = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        spec_b = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("rich")
            .entrypoint([])
        )

        name_a = docker_tag_factory("containerspec-test-conc-a")
        name_b = docker_tag_factory("containerspec-test-conc-b")
        syntax = _pin_e2e_syntax()
        async with asyncio.TaskGroup() as tg:
            task_a: asyncio.Task[BuiltImage] = tg.create_task(spec_a.build(name_a, syntax=syntax))
            task_b: asyncio.Task[BuiltImage] = tg.create_task(spec_b.build(name_b, syntax=syntax))

        built_a = task_a.result()
        built_b = task_b.result()
        assert built_a.tag != built_b.tag

        result_a = _docker_run(built_a.tag, "python", "-c", "import httpx; print('a')")
        assert result_a.returncode == 0, result_a.stderr.decode()
        result_b = _docker_run(built_b.tag, "python", "-c", "import rich; print('b')")
        assert result_b.returncode == 0, result_b.stderr.decode()


def _sibling_target_dockerfile() -> tuple[DockerfileSpec, dict[str, str]]:
    """Compose shared ``base``/``builder`` stages with sibling ``api`` and ``worker`` targets.

    The pins cover the file's one registry base, so neither rendering nor
    ``build()`` resolves a digest when the tests run. Every image carries the
    shared base and builder markers plus its own leaf marker, which is how the
    tests tell a correctly scoped target from one that leaked the sibling's
    layers.
    """
    from containerspec import DockerfileSpec, ImageSpec

    pinned_alpine = _pin_e2e_image("alpine:3.20")
    base_ref, separator, base_digest = pinned_alpine.partition("@")
    assert separator == "@", pinned_alpine
    base = (
        ImageSpec.from_registry(base_ref)
        .run_commands("printf 'shared-base\\n' > /etc/base-marker")
        .with_stage("base")
    )
    builder = (
        ImageSpec.from_stage(base)
        .run_commands(
            "mkdir -p /srv && printf 'shared-builder-artifact\\n' > /srv/builder-artifact"
        )
        .with_stage("builder")
    )
    api = (
        ImageSpec.from_stage(builder)
        .run_commands("printf 'api-leaf\\n' > /etc/api-marker")
        .with_stage("api")
    )
    worker = (
        ImageSpec.from_stage(builder)
        .run_commands("printf 'worker-leaf\\n' > /etc/worker-marker")
        .with_stage("worker")
    )
    return DockerfileSpec.from_stages(api, worker), {base_ref: base_digest}


class TestDockerfileSpecBuild:
    """Build a composed multi-target Dockerfile the way a team ships it."""

    @staticmethod
    def _assert_target_contents(tag: str, *, marker: str, sibling_marker: str, leaf: str) -> None:
        """Assert the shared, own-leaf, and absent-sibling state of one target image."""
        paths = " ".join(("/etc/base-marker", "/srv/builder-artifact", marker, sibling_marker))
        script = (
            f'for path in {paths}; do echo "$path=$(cat "$path" 2>/dev/null || echo absent)"; done'
        )
        check = _docker_run_with_entrypoint(tag, "", "sh", "-c", script)
        assert check.returncode == 0, check.stderr.decode(errors="replace")
        # A single listing reports which marker is wrong instead of only an exit code.
        assert check.stdout == (
            b"/etc/base-marker=shared-base\n"
            b"/srv/builder-artifact=shared-builder-artifact\n"
            + f"{marker}={leaf}\n{sibling_marker}=absent\n".encode()
        )

    @pytest.mark.asyncio
    async def test_dockerfile_spec_builds_each_sibling_target_from_one_file(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        df, pins = _sibling_target_dockerfile()
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(
            df.to_dockerfile(resolved_digests=pins, syntax=_pin_e2e_syntax()),
            encoding="utf-8",
        )
        context = tmp_path / "context"
        context.mkdir()

        def _build_target(target: str) -> str:
            tag = f"{docker_tag_factory(f'containerspec-test-dockerfile-spec-{target}')}:latest"
            result = _buildx_build_rendered_dockerfile(
                context=context, dockerfile=dockerfile_path, tag=tag, target=target
            )
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            return tag

        api_tag = _build_target("api")
        worker_tag = _build_target("worker")

        self._assert_target_contents(
            api_tag,
            marker="/etc/api-marker",
            sibling_marker="/etc/worker-marker",
            leaf="api-leaf",
        )
        self._assert_target_contents(
            worker_tag,
            marker="/etc/worker-marker",
            sibling_marker="/etc/api-marker",
            leaf="worker-leaf",
        )

    @pytest.mark.asyncio
    async def test_dockerfile_spec_loaded_pins_build_the_api_target(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import load_dockerfile_pins

        df, pins = _sibling_target_dockerfile()
        syntax = _pin_e2e_syntax()
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(
            df.to_dockerfile(resolved_digests=pins, syntax=syntax), encoding="utf-8"
        )

        # Read the pins back from the committed file, as a team feeds Dependabot's
        # refreshed digests into the build without resolving them again.
        loaded_pins = load_dockerfile_pins(dockerfile_path)
        assert loaded_pins == pins

        api_spec = df.stage("api").spec
        name = docker_tag_factory("containerspec-test-dockerfile-spec-pins")

        built = await api_spec.build(
            name,
            backend=_default_buildkit_backend(),
            resolved_digests=loaded_pins,
            syntax=syntax,
        )

        assert built.tag == api_spec.tag(
            name, client=None, resolved_digests=loaded_pins, syntax=syntax
        )
        self._assert_target_contents(
            built.tag,
            marker="/etc/api-marker",
            sibling_marker="/etc/worker-marker",
            leaf="api-leaf",
        )


class TestMultiStageBuild:
    @pytest.mark.asyncio
    async def test_multistage_node_nginx(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Build a multi-stage image: node builder compiles, nginx serves."""
        from containerspec import ImageSpec

        index_html = tmp_path / "index.html"
        index_html.write_text("<h1>Hello from containerspec</h1>")

        builder = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .copy(str(index_html), "/app/dist/index.html")
        )
        stage = builder.with_stage("builder")

        runtime = (
            ImageSpec.from_registry(_pin_e2e_image("nginx:alpine"))
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
            .entrypoint(["nginx", "-g", "daemon off;"])
        )
        name = docker_tag_factory("containerspec-test-multistage")
        built = await runtime.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run_with_entrypoint(
            built.tag, "", "cat", "/usr/share/nginx/html/index.html", timeout=30
        )
        assert result.returncode == 0, result.stderr.decode()
        assert b"Hello from containerspec" in result.stdout


class TestDockerTargets:
    """Docker target references, mutable explicit tags, and extra tag aliases."""

    @pytest.mark.asyncio
    async def test_explicit_tag_with_supplied_pins_opens_no_docker_client(
        self, docker_tag_factory: Callable[[str], str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit tag with complete supplied pins exports without a docker-py client."""
        from containerspec import DockerTarget, ImageSpec

        pinned_base = _pin_e2e_image("alpine:3.20")
        base, _, base_digest = pinned_base.partition("@")
        name = docker_tag_factory("containerspec-test-client-free")
        target = DockerTarget(name=name, tag="client-free", labels={"com.example.env": "dev"})
        spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo client-free > /etc/marker")
            .entrypoint([])
        )

        def refuse_client() -> None:
            raise AssertionError("open_docker_client must not be reached")

        monkeypatch.setattr("containerspec._build.open_docker_client", refuse_client)

        built = await spec.build(
            target,
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
            resolved_digests={base: base_digest},
        )

        assert built.tag == f"{name}:client-free"
        assert built.digest is None
        assert built.cached is False
        # The export really reached the daemon, so the missing client was not a no-op.
        assert _local_image_labels(built.tag)["com.example.env"] == "dev"
        assert _local_image_id(built.tag)

    @pytest.mark.asyncio
    async def test_expose_and_cmd(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .expose(8000)
            .cmd(["python", "-c", "print('cmd-works')"])
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-cmd"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"cmd-works" in result.stdout

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_tag_exports_fresh_and_omits_spec_label(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """An explicit tag exports fresh, carries runtime labels, and skips the spec label."""
        from containerspec import SPEC_LABEL, DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        name = docker_tag_factory("containerspec-test-explicit-tag")
        target = DockerTarget(
            name=name,
            labels={"com.example.env": "dev"},
            tag="dev",
            attach_spec_label=False,
        )
        backend = _make_backend(backend_name)
        syntax = _e2e_syntax_for_backend(backend_name)

        first_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo first > /etc/content.txt")
            .entrypoint([])
        )
        first = await first_spec.build(target, backend=backend, syntax=syntax)
        assert first.tag == f"{name}:dev"
        assert first.cached is False
        first_labels = _local_image_labels(first.tag)
        assert first_labels["com.example.env"] == "dev"
        assert SPEC_LABEL not in first_labels
        first_id = _local_image_id(first.tag)

        # An explicit tag is mutable and caller owned: updated content moves the
        # same reference to a freshly exported image instead of being cached.
        updated_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo second > /etc/content.txt")
            .entrypoint([])
        )
        second = await updated_spec.build(target, backend=backend, syntax=syntax)
        assert second.tag == f"{name}:dev"
        assert second.cached is False
        assert _local_image_id(f"{name}:dev") != first_id

    @pytest.mark.asyncio
    async def test_explicit_tag_bypasses_cache_and_attaches_spec_label(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """With an explicit tag, an identical rebuild exports fresh even when the tag exists."""
        from containerspec import SPEC_LABEL, DockerTarget, ImageSpec

        spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
        name = docker_tag_factory("containerspec-test-explicit-tag-cache")
        target = DockerTarget(name=name, tag="dev")
        syntax = _pin_e2e_syntax()

        first = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        assert first.tag == f"{name}:dev"
        assert first.cached is False
        assert SPEC_LABEL in _local_image_labels(first.tag)

        second = await spec.build(target, backend=_default_buildkit_backend(), syntax=syntax)
        assert second.cached is False
        assert second.tag == f"{name}:dev"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_extra_tags_follow_fresh_stale_and_cached_builds(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Extra aliases track the primary tag on fresh exports, re-pointing, and cache hits."""
        from containerspec import DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        name = docker_tag_factory("containerspec-test-extra-tags")
        extra_tags = ("latest", "dev")
        backend = _make_backend(backend_name)
        syntax = _e2e_syntax_for_backend(backend_name)

        first_spec = (
            ImageSpec.from_registry(base).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        first = await first_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags), backend=backend, syntax=syntax
        )
        assert first.cached is False
        first_id = _local_image_id(first.tag)
        assert _local_image_id(f"{name}:latest") == first_id
        assert _local_image_id(f"{name}:dev") == first_id

        # Newer content must pull both aliases off the older image onto the new one.
        second_spec = (
            ImageSpec.from_registry(base)
            .run_commands("echo repointed > /etc/alias-check")
            .entrypoint([])
        )
        second = await second_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags), backend=backend, syntax=syntax
        )
        assert second.cached is False
        second_id = _local_image_id(second.tag)
        assert second_id != first_id
        assert _local_image_id(f"{name}:latest") == second_id
        assert _local_image_id(f"{name}:dev") == second_id

        # Point both aliases back at the older image. The identical spec is cached
        # under the content-hashed primary tag, and the cache-hit path must repair
        # both stale aliases without exporting again.
        for extra_tag in extra_tags:
            alias = f"{name}:{extra_tag}"
            _require_docker_ok(
                _docker("tag", first_id, alias),
                action=f"`docker tag {first_id} {alias}`",
            )
            assert _local_image_id(alias) == first_id

        cached = await second_spec.build(
            DockerTarget(name=name, extra_tags=extra_tags),
            backend=_FailOnRebuildBackend(supports_buildkit=backend.supports_buildkit),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == second.tag
        assert _local_image_id(f"{name}:latest") == second_id
        assert _local_image_id(f"{name}:dev") == second_id

    @pytest.mark.asyncio
    async def test_extra_tags_apply_with_docker_container_builder(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Extra aliases land in the daemon image store after a docker-container builder export."""
        from containerspec import BuildKitBackend, DockerTarget, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        spec = ImageSpec.from_registry(base).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        decoy_spec = ImageSpec.from_registry(base).env({"CONTAINERSPEC_DECOY": "1"}).entrypoint([])
        name = docker_tag_factory("containerspec-test-extra-tags-container-builder")
        decoy_name = docker_tag_factory("containerspec-test-extra-tags-container-decoy")
        syntax = _pin_e2e_syntax()
        with _temporary_buildx_container_builder() as builder:
            backend = BuildKitBackend(builder=builder)
            built = await spec.build(
                DockerTarget(name=name, extra_tags=("latest",)),
                backend=backend,
                syntax=syntax,
            )
            decoy = await decoy_spec.build(
                DockerTarget(name=decoy_name),
                backend=backend,
                syntax=syntax,
            )
        assert built.cached is False
        built_id = _local_image_id(built.tag)
        decoy_id = _local_image_id(decoy.tag)
        assert decoy_id != built_id
        alias = f"{name}:latest"
        assert _local_image_id(alias) == built_id

        _require_docker_ok(
            _docker("tag", decoy_id, alias),
            action=f"`docker tag {decoy_id} {alias}`",
        )
        assert _local_image_id(alias) == decoy_id

        cached = await spec.build(
            DockerTarget(name=name, extra_tags=("latest",)),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == built.tag
        assert _local_image_id(alias) == built_id
