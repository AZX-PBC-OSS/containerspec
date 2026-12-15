from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from containerspec import (
    Arg,
    BindMount,
    Copy,
    CopyFromStage,
    DockerfileSpec,
    ImageSpec,
    PushedImage,
    RegistryTarget,
    SecretMount,
    SpecValidationError,
    StageSpec,
    load_dockerfile_pins,
)
from containerspec._graph import render_dockerfile, selectable_stages
from containerspec.layers import RunCommands, SystemUpdate
from tests.conftest import FakeBackend, FakeDockerClient, _sha256_digest


def _uv_pipeline_spec() -> ImageSpec:
    """Two-stage spec with an annotated layer in each stage."""
    builder = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        .add_python("3.12")
        .uv_pip_install("httpx")
        .with_stage("builder")
    )
    return (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        .copy_from_stage(builder, "/opt/venv", "/opt/venv")
        .pip_install("rich")
    )


class TestMultiStageBuild:
    def test_with_stage_returns_stage_spec(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage = builder.with_stage("builder")
        assert isinstance(stage, StageSpec)
        assert stage.name == "builder"
        assert stage.spec.base == "node:22"

    def test_with_stage_rejects_an_invalid_stage_name(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False)
        with pytest.raises(ValueError, match="Invalid stage name"):
            builder.with_stage("builder\nUSER root")

    def test_stage_spec_rejects_a_non_image_spec_body(self) -> None:
        with pytest.raises(TypeError, match="stage spec must be an ImageSpec"):
            StageSpec(
                name="builder",
                spec="node:22",  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        "bad_stage",
        [
            pytest.param("builder", id="stage-name-string"),
            pytest.param(None, id="none"),
            pytest.param(SimpleNamespace(name="builder"), id="duck-typed-name"),
            pytest.param(ImageSpec.from_registry("node:22", pin_digest=False), id="image-spec"),
        ],
    )
    @pytest.mark.parametrize(
        ("src", "dest"),
        [
            pytest.param([], "/srv/", id="invalid-src"),
            pytest.param("/app/dist", "", id="invalid-dest"),
        ],
    )
    def test_copy_from_stage_rejects_a_non_stage_spec_before_copy_fields(
        self, bad_stage: object, src: str | list[str], dest: str
    ) -> None:
        """The stage check runs before ``src``/``dest`` so the cause is never masked."""
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=False)

        with pytest.raises(TypeError, match="stage must be a StageSpec"):
            runtime.copy_from_stage(bad_stage, src, dest)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        "bad_stage",
        [
            pytest.param("builder", id="stage-name-string"),
            pytest.param(None, id="none"),
            pytest.param(ImageSpec.from_registry("node:22", pin_digest=False), id="image-spec"),
        ],
    )
    def test_direct_construction_validates_every_stage_element(self, bad_stage: object) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")

        with pytest.raises(TypeError, match="stage must be a StageSpec"):
            ImageSpec(base="base", stages=(builder, bad_stage))  # type: ignore[arg-type]  # runtime type boundary

    def test_copy_from_stage_layer(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False)
        stage = builder.with_stage("builder")
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            stage, "/app/dist", "/usr/share/nginx/html"
        )
        copy_layers = [layer for layer in runtime.layers if isinstance(layer, CopyFromStage)]
        assert len(copy_layers) == 1
        assert copy_layers[0].stage_name == "builder"
        assert copy_layers[0].src == "/app/dist"
        assert copy_layers[0].dest == "/usr/share/nginx/html"

    def test_multistage_dockerfile_has_from_as(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage = builder.with_stage("builder")
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
        )
        df = runtime.to_dockerfile()
        assert "FROM node:22 AS builder" in df
        assert "FROM nginx:alpine" in df
        assert "COPY --from=builder /app/dist /usr/share/nginx/html" in df
        assert "EXPOSE 80" in df

    def test_stage_hash_in_payload(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage = builder.with_stage("builder")
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            stage, "/app/dist", "/usr/share/nginx/html"
        )
        payload = runtime._canonical_payload(client=None)
        assert "stages" in payload
        assert payload["stages"][0]["name"] == "builder"
        assert len(payload["stages"][0]["hash"]) == 64

    def test_stage_change_busts_cache(self) -> None:
        builder_a = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage_a = builder_a.with_stage("builder")
        runtime_a = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            stage_a, "/app/dist", "/usr/share/nginx/html"
        )
        builder_b = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .workdir("/app")
            .run_commands("npm run build")
        )
        stage_b = builder_b.with_stage("builder")
        runtime_b = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            stage_b, "/app/dist", "/usr/share/nginx/html"
        )
        assert runtime_a.content_hash(client=None) != runtime_b.content_hash(client=None)

    def test_multiple_stages(self) -> None:
        builder1 = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("deps")
        builder2 = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .workdir("/app")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(builder1, "/app/node_modules", "/usr/share/nginx/html/node_modules")
            .copy_from_stage(builder2, "/app/dist", "/usr/share/nginx/html")
        )
        df = runtime.to_dockerfile()
        assert "FROM node:22 AS deps" in df
        assert "FROM node:22 AS builder" in df
        assert "COPY --from=deps" in df
        assert "COPY --from=builder" in df

    def test_multistage_non_buildkit_omits_syntax_and_mounts(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .apt_install("build-essential")
            .uv_pip_install("httpx")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_stage(builder, "/opt/venv", "/opt/venv")
            .pip_install("rich")
        )
        df = runtime.to_dockerfile(buildkit=False)
        assert df.startswith("FROM python:3.12-slim AS builder\n")
        assert "# syntax=" not in df
        assert "--mount=type=cache" not in df

    def test_from_stage_inherits_distro_and_supports_stage_name(self) -> None:
        base_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, distro="alpine")
            .apk_install("ca-certificates")
            .with_stage("base")
        )
        final = ImageSpec.from_stage(base_stage, stage_name="app").user(
            uid=1000, gid=1000, name="svc"
        )
        df = final.to_dockerfile()
        assert "FROM alpine:3.20 AS base\n" in df
        assert "FROM base AS app\n" in df
        assert "addgroup -g 1000 svc" in df

    def test_from_stage_allows_distro_override(self) -> None:
        base_stage = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, distro="alpine"
        ).with_stage("base")
        final = ImageSpec.from_stage(base_stage, distro="debian").user(
            uid=1000, gid=1000, name="svc"
        )
        assert final.distro == "debian"
        assert "groupadd -g 1000 svc" in final.to_dockerfile()

    def test_from_stage_distro_override_clears_parent_inferred_distro(self) -> None:
        alpine_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("ca-certificates")
            .with_stage("alpine")
        )
        busybox_child = ImageSpec.from_stage(alpine_stage, distro="busybox").add_python("3.12")
        with pytest.raises(ValueError, match="not supported on BusyBox"):
            busybox_child.to_dockerfile(buildkit=False)

        debian_child = ImageSpec.from_stage(alpine_stage, distro="debian").user(
            uid=1000, gid=1000, name="svc"
        )
        assert "groupadd -g 1000 svc" in debian_child.to_dockerfile()
        assert "addgroup" not in debian_child.to_dockerfile()

    def test_inherited_stage_propagates_custom_home(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).uv_pip_install("httpx")

        after_child = child.to_dockerfile().split("FROM base\n", 1)[1]

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in after_child
        )

    def test_inherited_stage_preserves_create_home_false(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage)

        after_child = child.uv_pip_install("httpx").to_dockerfile().split("FROM base\n", 1)[1]
        assert "--mount=type=cache" not in after_child
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in after_child

        with pytest.raises(ValueError, match="create_home=False"):
            child.add_python("3.12").to_dockerfile()

    def test_inherited_stage_propagates_a_reused_account_home(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/var/lib/app",
                on_conflict="reuse",
            )
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).uv_pip_install("httpx")

        after_child = child.to_dockerfile().split("FROM base\n", 1)[1]

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in after_child
        )
        assert child._resolve_uid() == 1000
        assert child._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    def test_inherited_stage_propagates_a_deferred_reused_account(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .env({"HOME": "/var/lib/app"})
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).switch_user("1000:1000")

        after_child = child.uv_pip_install("httpx").to_dockerfile().split("FROM base\n", 1)[1]

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in after_child
        )
        assert child._resolve_uid() == 1000
        assert child._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    def test_inherited_stage_rejects_switching_to_a_reused_alias(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).switch_user("app")

        with pytest.raises(ValueError, match=r'\.switch_user\("1000:1000"\)'):
            child.to_dockerfile()

    def test_transitive_stages_emitted_in_dependency_order_and_deduplicated(self) -> None:
        base = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage("base")
        deps = ImageSpec.from_stage(base).run_commands("echo deps").with_stage("deps")
        assets = ImageSpec.from_stage(base).run_commands("echo assets").with_stage("assets")
        runtime = (
            ImageSpec.from_stage(deps)
            .copy_from_stage(assets, "/assets", "/assets")
            .copy_from_stage(base, "/etc/os-release", "/tmp/os-release")
        )
        df = runtime.to_dockerfile()
        assert df.count("AS base") == 1
        assert df.count("AS deps") == 1
        assert df.count("AS assets") == 1
        assert df.index("AS base") < df.index("AS deps")
        assert df.index("AS base") < df.index("AS assets")
        assert df.index("AS deps") < df.rindex("FROM deps")

    def test_equal_independent_specs_under_same_stage_name_are_deduplicated(self) -> None:
        shared_a = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .workdir("/shared")
            .run_commands("echo shared")
        )
        shared_b = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .workdir("/shared")
            .run_commands("echo shared")
        )
        assert shared_a is not shared_b
        assert shared_a == shared_b

        stage_one = ImageSpec.from_stage(shared_a.with_stage("shared")).with_stage("one")
        stage_two = ImageSpec.from_stage(shared_b.with_stage("shared")).with_stage("two")
        runtime = (
            ImageSpec.from_stage(stage_one)
            .copy_from_stage(stage_two, "/out", "/out")
            .copy_from_stage(shared_b.with_stage("shared"), "/shared/file", "/app/file")
        )

        df = runtime.to_dockerfile()
        assert df.count("AS shared") == 1
        assert df.index("AS shared") < df.index("AS one")
        assert df.index("AS shared") < df.index("AS two")

        payload = runtime._canonical_payload(client=None)
        assert [stage["name"] for stage in payload["stages"]] == ["shared", "one", "two"]

    def test_conflicting_duplicate_stage_name_raises_in_copy_from_stage(self) -> None:
        builder_a = (
            ImageSpec.from_registry("node:22", pin_digest=False).workdir("/a").with_stage("builder")
        )
        builder_b = (
            ImageSpec.from_registry("node:22", pin_digest=False).workdir("/b").with_stage("builder")
        )
        spec = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            builder_a, "/a/dist", "/srv/a"
        )
        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'builder'"):
            spec.copy_from_stage(builder_b, "/b/dist", "/srv/b")

    def test_conflicting_stage_with_different_copy_hashing_mode_raises(self, tmp_path) -> None:
        """Metadata used by canonical Copy identity must participate in stage conflict checks."""
        source = tmp_path / "artifact[1].whl"
        source.write_bytes(b"wheel-bytes")
        auto = ImageSpec.from_registry("base", pin_digest=False).copy(str(source), "/app/")
        auto_layer = auto.layers[0]
        assert isinstance(auto_layer, Copy)
        explicit = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(source), "/app/", content_hash=auto_layer.content_hash
        )
        assert auto.content_hash(client=None) != explicit.content_hash(client=None)
        first = auto.with_stage("builder")
        second = explicit.with_stage("builder")
        runtime = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
            first, "/app/", "/first/"
        )

        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'builder'"):
            runtime.copy_from_stage(second, "/app/", "/second/")

    def test_conflicting_stage_differing_only_in_copy_context_dir_raises(
        self, tmp_path: Path
    ) -> None:
        """Two roots for the same relative source are distinct work, so the name conflicts."""
        roots: list[Path] = []
        for root_name in ("checkout-1", "checkout-2"):
            root = tmp_path / root_name
            (root / "web").mkdir(parents=True)
            (root / "web" / "index.html").write_text("<h1>same</h1>\n")
            roots.append(root)
        first, second = roots

        def builder(root: Path) -> StageSpec:
            return (
                ImageSpec.from_registry("base", pin_digest=False, context_dir=root)
                .copy("web", "/app")
                .with_stage("builder")
            )

        spec = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
            builder(first), "/app/", "/first/"
        )
        # The same root again is identical work, so it deduplicates instead of conflicting.
        spec.copy_from_stage(builder(first), "/app/", "/second/")

        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'builder'"):
            spec.copy_from_stage(builder(second), "/app/", "/third/")

    def test_conflicting_transitive_stage_name_raises(self) -> None:
        shared_a = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .workdir("/a")
            .with_stage("shared")
        )
        shared_b = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .workdir("/b")
            .with_stage("shared")
        )
        stage_one = ImageSpec.from_stage(shared_a).with_stage("one")
        stage_two = ImageSpec.from_stage(shared_b).with_stage("two")
        spec = ImageSpec.from_stage(stage_one)
        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'shared'"):
            spec.copy_from_stage(stage_two, "/out", "/out")

    def test_direct_spec_construction_defers_transitive_stage_conflicts(self) -> None:
        shared_a = ImageSpec(base="base", pin_digest=False).with_stage("shared")
        shared_b = ImageSpec(base="base", pin_digest=False).workdir("/other").with_stage("shared")
        parent = StageSpec(
            name="parent",
            spec=ImageSpec(base="base", pin_digest=False, stages=(shared_a, shared_b)),
        )

        spec = ImageSpec(base="base", pin_digest=False, stages=(parent,))

        assert spec.stages == (parent,)
        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'shared'"):
            spec.to_dockerfile()

    def test_final_stage_name_colliding_with_earlier_stage_raises(self) -> None:
        base = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage("app")
        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            ImageSpec.from_stage(base, stage_name="app")

        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            ImageSpec.from_registry(
                "debian:bookworm-slim", pin_digest=False, stage_name="app"
            ).copy_from_stage(base, "/out", "/out")

        direct = ImageSpec(base="app", pin_digest=False, stages=(base,), stage_name="app")
        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            direct.to_dockerfile()
        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            direct.content_hash(client=None)
        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            direct.tag("myapp", client=None)

    @pytest.mark.asyncio
    async def test_to_dockerfile_pins_stage_digests_and_resolves_once_per_ref(self) -> None:
        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id=_sha256_digest("11"))

        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .workdir("/build")
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_stage(
            builder, "/build/out", "/app/out"
        )

        digests = await runtime.resolve_digests(client=client)
        df = runtime.to_dockerfile(resolved_digests=digests)
        base_digest = _sha256_digest("11")
        assert f"FROM python:3.12-slim@{base_digest} AS builder\n" in df
        assert f"FROM python:3.12-slim@{base_digest}\n" in df
        client.images.get_registry_data.assert_called_once_with("python:3.12-slim")

    @pytest.mark.asyncio
    async def test_uv_version_resolves_across_child_and_main_stages(self) -> None:
        uv_digest = "sha256:" + "22" * 32
        base_digest = "sha256:" + "11" * 32
        digests_by_ref = {
            "python:3.12-slim": base_digest,
            "ghcr.io/astral-sh/uv:0.14.0": uv_digest,
        }
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=digests_by_ref[ref])

        base = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .with_stage("base")
        )
        builder = ImageSpec.from_stage(base).with_stage("builder")
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .copy_from_stage(builder, "/opt/venv", "/opt/venv")
        )

        resolved = await runtime.resolve_digests(client=client)
        df = runtime.to_dockerfile(resolved_digests=resolved)

        pinned_uv = f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/"
        assert df.count(pinned_uv) == 2
        refs = [call.args[0] for call in client.images.get_registry_data.call_args_list]
        assert refs.count("ghcr.io/astral-sh/uv:0.14.0") == 1

    def test_uv_version_in_a_child_stage_fails_closed_without_buildkit(self) -> None:
        builder = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .add_python("3.12", uv_version="0.14.0")
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).copy_from_stage(
            builder, "/opt/venv", "/opt/venv"
        )

        with pytest.raises(ValueError, match="requires BuildKit"):
            runtime.content_hash(client=None, buildkit=False)

    def test_copy_from_stage_chmod_renders_and_requires_buildkit(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            builder, "/app/run.sh", "/usr/local/bin/run.sh", chmod="755"
        )

        assert (
            "COPY --from=builder --chmod=0755 /app/run.sh /usr/local/bin/run.sh"
            in runtime.to_dockerfile()
        )
        with pytest.raises(ValueError, match="COPY chmod='0755' requires BuildKit"):
            runtime.content_hash(client=None, buildkit=False)
        with pytest.raises(ValueError, match="COPY chmod='0755' requires BuildKit"):
            runtime.tag("app", client=None, buildkit=False)

    def test_buildkit_only_layer_in_a_transitive_stage_fails_closed(self) -> None:
        builder = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .run_commands("make", mounts=[SecretMount("build_token")])
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        with pytest.raises(ValueError, match="SecretMount"):
            runtime.to_dockerfile(buildkit=False)
        with pytest.raises(ValueError, match="SecretMount"):
            runtime.content_hash(client=None, buildkit=False)

    def test_run_script_secret_mount_in_a_transitive_stage_fails_closed(self) -> None:
        builder = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .run_script("make\n", mounts=[SecretMount("build_token")])
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        with pytest.raises(ValueError, match=r"run_script\(mounts=\[SecretMount"):
            runtime.to_dockerfile(buildkit=False)

    def test_shebang_run_script_in_a_transitive_stage_fails_closed(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .run_script("#!/usr/bin/env python3\nprint('hi')\n")
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        with pytest.raises(ValueError, match="shebang requires BuildKit"):
            runtime.content_hash(client=None, buildkit=False)
        with pytest.raises(ValueError, match="shebang requires BuildKit"):
            runtime.tag("app", client=None, buildkit=False)

    @pytest.mark.asyncio
    async def test_already_digest_pinned_ref_is_not_re_resolved(self) -> None:
        client = MagicMock()
        pinned_ref = f"python:3.12-slim@{_sha256_digest('de')}"
        builder = ImageSpec.from_registry(pinned_ref, pin_digest=True).with_stage("builder")
        runtime = ImageSpec.from_stage(builder)

        resolved = await runtime.resolve_digests(client=client)
        assert resolved == {}
        df = runtime.to_dockerfile(resolved_digests=resolved)
        assert f"FROM {pinned_ref} AS builder\n" in df
        assert "FROM builder\n" in df
        client.images.get_registry_data.assert_not_called()

    def test_to_dockerfile_without_resolved_digests_renders_tag_only(
        self,
    ) -> None:
        builder = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).with_stage("builder")
        runtime = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_stage(
            builder, "/out", "/out"
        )
        df = runtime.to_dockerfile()
        assert "FROM python:3.12-slim AS builder\n" in df
        assert "FROM python:3.12-slim\n" in df

    def test_deep_linear_stage_chain_hashes_deterministically_and_warns_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stage_count = 15
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).workdir("/s0")
        for i in range(1, stage_count + 1):
            stage = spec.with_stage(f"stage_{i - 1}")
            spec = ImageSpec.from_stage(stage).run_commands(f"echo step {i}")

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            digest = spec.content_hash(client=None)

        assert len(digest) == 64
        assert digest == spec.content_hash(client=None)
        pin_warnings = [
            rec for rec in caplog.records if rec.message == "containerspec.hash.pin_digest_skipped"
        ]
        assert len(pin_warnings) == 2  # once per content_hash() call

    def test_deep_linear_stage_chain_with_client_resolves_root_base_once(self) -> None:
        stage_count = 15
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).workdir("/s0")
        for i in range(1, stage_count + 1):
            stage = spec.with_stage(f"stage_{i - 1}")
            spec = ImageSpec.from_stage(stage).run_commands(f"echo step {i}")

        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id=_sha256_digest("aa"))

        digest = spec.content_hash(client=client)

        assert len(digest) == 64
        client.images.get_registry_data.assert_called_once_with("python:3.12-slim")

    def test_stage_shared_by_sibling_branches_deduplicates_in_payload_and_dockerfile(self) -> None:
        shared = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).run_commands(
            "echo shared"
        )
        left = ImageSpec.from_stage(shared.with_stage("shared")).with_stage("left")
        right = ImageSpec.from_stage(shared.with_stage("shared")).with_stage("right")
        spec = ImageSpec.from_stage(left).copy_from_stage(right, "/out", "/out")

        payload = spec._canonical_payload(client=None)
        stage_names = [entry["name"] for entry in payload["stages"]]
        assert stage_names == ["shared", "left", "right"]
        assert spec.to_dockerfile().count("AS shared") == 1

    def test_stage_resolved_digest_change_busts_parent_hash_and_matches_stages_payload(
        self,
    ) -> None:
        digests = {
            "node:22": _sha256_digest("b1"),
            "nginx:alpine": _sha256_digest("a1"),
        }
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=digests[ref])

        builder = ImageSpec.from_registry("node:22", pin_digest=True).workdir("/app")
        stage = builder.with_stage("builder")
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=True).copy_from_stage(
            stage, "/app/dist", "/usr/share/nginx/html"
        )

        payload_1 = runtime._canonical_payload(client=client)
        copy_layer = next(
            layer for layer in payload_1["layers"] if layer["type"] == "copy_from_stage"
        )
        assert "stage_hash" not in copy_layer
        assert payload_1["stages"][0]["hash"] == builder.content_hash(client=client)
        hash_1 = runtime.content_hash(client=client)

        digests["node:22"] = _sha256_digest("b2")
        payload_2 = runtime._canonical_payload(client=client)
        assert payload_2["stages"][0]["hash"] == builder.content_hash(client=client)
        assert payload_2["stages"][0]["hash"] != payload_1["stages"][0]["hash"]
        hash_2 = runtime.content_hash(client=client)
        assert hash_1 != hash_2


class TestStageProvenanceAndDigests:
    def test_a_stage_hash_ignores_a_sibling_stage_that_uses_copy_parents(self) -> None:
        """Sibling features must not leak into a stage's invocation-independent hash."""
        plain_stage = ImageSpec.from_registry("base", pin_digest=False).run_commands("true")
        parents_stage = ImageSpec.from_registry("base", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/work/", content_hash="sha256:abc", parents=True
        )
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .copy_from_stage(plain_stage.with_stage("plain"), "/out", "/out")
            .copy_from_stage(parents_stage.with_stage("parents"), "/work", "/work")
        )

        payload = spec._canonical_payload(client=None)
        hashes = {entry["name"]: entry["hash"] for entry in payload["stages"]}

        assert hashes["plain"] == plain_stage.content_hash(client=None)
        assert hashes["parents"] == parents_stage.content_hash(client=None)
        assert spec.to_dockerfile().startswith("# syntax=docker/dockerfile:1.20\n")

    def test_from_stage_records_its_parent_stage(self) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )

        assert ImageSpec.from_stage(stage).parent_stage() is stage
        assert ImageSpec.from_registry("base").parent_stage() is None
        assert ImageSpec(base="base").parent_stage() is None

    @pytest.mark.parametrize(
        ("parent_pin_digest", "child_pin_digest"),
        [(True, True), (False, False)],
    )
    def test_from_stage_inherits_the_parent_pin_digest(
        self, parent_pin_digest: bool, child_pin_digest: bool
    ) -> None:
        stage = ImageSpec.from_registry(
            "debian:bookworm-slim", pin_digest=parent_pin_digest
        ).with_stage("builder")

        assert ImageSpec.from_stage(stage).pin_digest is child_pin_digest

    def test_from_stage_pin_digest_override_wins(self) -> None:
        pinned = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=True).with_stage(
            "pinned"
        )
        unpinned = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "unpinned"
        )

        assert ImageSpec.from_stage(pinned, pin_digest=False).pin_digest is False
        assert ImageSpec.from_stage(unpinned, pin_digest=True).pin_digest is True

    @pytest.mark.parametrize(
        ("parent_hash_copies", "child_hash_copies", "expected"),
        [
            pytest.param(False, None, False, id="inherits-disabled"),
            pytest.param(True, None, True, id="inherits-enabled"),
            pytest.param(False, True, True, id="re-enables-hashing"),
            pytest.param(True, False, False, id="disables-hashing"),
        ],
    )
    def test_from_stage_inherits_and_overrides_the_hash_copies_policy(
        self, parent_hash_copies: bool, child_hash_copies: bool | None, expected: bool
    ) -> None:
        stage = ImageSpec.from_registry(
            "debian:bookworm-slim", pin_digest=False, hash_copies=parent_hash_copies
        ).with_stage("builder")

        child = ImageSpec.from_stage(stage, hash_copies=child_hash_copies)

        assert child.hash_copies is expected
        assert stage.spec.hash_copies is parent_hash_copies

    def test_a_hash_copies_override_never_rewrites_parent_layers(self, tmp_path: Path) -> None:
        """Parent layers are built history: a child's policy only governs its own additions."""
        parent_source = tmp_path / "parent.py"
        parent_source.write_text("print('parent')\n")
        child_source = tmp_path / "child.py"
        child_source.write_text("print('child')\n")
        parent = ImageSpec.from_registry(
            "debian:bookworm-slim", pin_digest=False, hash_copies=False
        ).copy(str(parent_source), "/app/parent.py")
        stage = parent.with_stage("builder")

        child = ImageSpec.from_stage(stage, hash_copies=True).copy(
            str(child_source), "/app/child.py"
        )

        assert child.stages == (stage,)
        assert stage.spec.layers == parent.layers
        parent_copy = parent.layers[0]
        child_copy = child.layers[0]
        assert isinstance(parent_copy, Copy)
        assert isinstance(child_copy, Copy)
        assert parent_copy.content_hash == ""
        assert len(child_copy.content_hash) == 64

    def test_from_stage_rejects_non_stage_specs_and_non_bool_overrides(self) -> None:
        stage = ImageSpec.from_registry("base", pin_digest=False).with_stage("builder")

        with pytest.raises(TypeError, match="stage must be a StageSpec"):
            ImageSpec.from_stage("builder")  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(ValueError, match="pin_digest must be a bool"):
            ImageSpec.from_stage(stage, pin_digest="yes")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.asyncio
    async def test_from_stage_pins_its_own_copy_from_image_ref(self) -> None:
        digest = _sha256_digest("a5")
        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id=digest)
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )
        child = ImageSpec.from_stage(stage, pin_digest=True).copy_from_image(
            "assets:1", "/out/", "/app/"
        )

        resolved = await child.resolve_digests(client=client)

        assert resolved == {"assets:1": digest}
        df = child.to_dockerfile(resolved_digests=resolved)
        assert "FROM builder\n" in df
        assert f"COPY --from=assets:1@{digest} /out/ /app/" in df

    @pytest.mark.asyncio
    async def test_from_stage_pins_its_own_uv_image_ref(self) -> None:
        uv_digest = _sha256_digest("22")
        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id=uv_digest)
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )
        child = ImageSpec.from_stage(stage, pin_digest=True).add_python("3.12", uv_version="0.14.0")

        resolved = await child.resolve_digests(client=client)

        assert resolved == {"ghcr.io/astral-sh/uv:0.14.0": uv_digest}
        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/"
            in child.to_dockerfile(resolved_digests=resolved)
        )

    def test_stage_parent_ref_is_never_treated_as_a_registry_image(self) -> None:
        digest = _sha256_digest("bb")
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )
        child = ImageSpec.from_stage(stage, pin_digest=True)

        df = child.to_dockerfile(resolved_digests={"builder": digest})

        assert "FROM builder\n" in df
        assert f"builder@{digest}" not in df
        assert child.content_hash(resolved_digests={"builder": digest}) == child.content_hash(
            resolved_digests={}
        )

    def test_parent_stage_lookup_is_case_insensitive(self) -> None:
        stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .with_stage("Builder")
        )
        child = replace(ImageSpec.from_stage(stage), base="BUILDER").uv_pip_install("httpx")

        after_child = child.to_dockerfile().split("FROM BUILDER\n", 1)[1]

        assert "--mount=type=cache,target=/home/app/.cache/uv" in after_child


class TestStageIdentityAndShadowing:
    def test_stage_names_require_a_leading_letter(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False)

        with pytest.raises(ValueError, match="Invalid stage name"):
            builder.with_stage("1builder")
        with pytest.raises(ValueError, match="Invalid stage name"):
            StageSpec(name="1builder", spec=builder)
        with pytest.raises(ValueError, match="Invalid stage name"):
            ImageSpec.from_registry("node:22", pin_digest=False, stage_name="1builder")

    def test_stage_name_keeps_caller_casing_in_the_dockerfile(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("Builder")
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            builder, "/app/dist", "/srv"
        )

        df = runtime.to_dockerfile()

        assert "FROM node:22 AS Builder\n" in df
        assert "COPY --from=Builder /app/dist /srv" in df

    def test_case_variant_stage_names_collide_even_with_equal_specs(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        upper = builder.with_stage("Builder")
        lower = builder.with_stage("builder")
        runtime = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            upper, "/out", "/out"
        )

        with pytest.raises(ValueError, match="differ only in case"):
            runtime.copy_from_stage(lower, "/out", "/out")

    def test_final_stage_name_conflict_is_case_insensitive(self) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage("App")

        with pytest.raises(ValueError, match="conflicts with an earlier stage"):
            ImageSpec.from_stage(stage, stage_name="app")

    def test_registry_from_shadowing_a_stage_name_is_rejected_eagerly(self) -> None:
        stage = ImageSpec.from_registry("busybox:1.36", pin_digest=False).with_stage("alpine")

        with pytest.raises(ValueError, match="shadows an earlier build stage"):
            ImageSpec.from_registry("alpine", pin_digest=False).copy_from_stage(
                stage, "/out", "/out"
            )

    def test_stage_from_shadowing_a_prior_stage_is_rejected_at_graph_collection(self) -> None:
        prior = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage("base")
        shadow_spec = ImageSpec(base="base", pin_digest=False, stages=(prior,))
        shadow = shadow_spec.with_stage("shadow")

        with pytest.raises(ValueError, match="shadows a build stage"):
            ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
                shadow, "/out", "/out"
            )

    def test_copy_from_image_matching_a_known_stage_is_rejected_eagerly(self) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )
        runtime = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
            stage, "/out", "/out"
        )

        with pytest.raises(ValueError, match=r"copy_from_image\('builder'\) shadows"):
            runtime.copy_from_image("builder", "/x", "/y")

    def test_copy_from_image_matching_a_stage_case_variant_is_rejected_eagerly(self) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "builder"
        )
        runtime = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
            stage, "/out", "/out"
        )

        with pytest.raises(ValueError, match=r"copy_from_image\('Builder'\) shadows"):
            runtime.copy_from_image("Builder", "/x", "/y")

    def test_copy_from_image_matching_a_stage_added_later_is_rejected_at_graph_collection(
        self,
    ) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "assets"
        )
        runtime = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_image(
            "assets", "/x", "/y"
        )

        with pytest.raises(ValueError, match=r"copy_from_image\('assets'\) shadows"):
            runtime.copy_from_stage(stage, "/out", "/out")

    def test_copy_from_image_matching_the_final_stage_name_is_rejected_eagerly(self) -> None:
        with pytest.raises(ValueError, match=r"copy_from_image\('app'\) shadows"):
            ImageSpec.from_registry("runtime", pin_digest=False, stage_name="app").copy_from_image(
                "app", "/x", "/y"
            )


class TestSelectableStages:
    def test_includes_transitive_stages_and_carries_their_specs(self) -> None:
        base = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).with_stage("base")
        builder = ImageSpec.from_stage(base).workdir("/build").with_stage("builder")
        spec = ImageSpec.from_stage(builder, stage_name="runtime")

        stages = selectable_stages(spec)

        assert set(stages) == {"base", "builder", "runtime"}
        assert stages["base"] == ("base", base.spec)
        assert stages["builder"] == ("builder", builder.spec)
        assert stages["runtime"] == ("runtime", spec)

    def test_a_spec_without_named_stages_has_no_selectable_stages(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        assert selectable_stages(spec) == {}

    def test_keys_are_case_folded_while_values_keep_the_declared_spelling(self) -> None:
        spec_registry = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        builder = spec_registry.with_stage("Builder")
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy_from_stage(
            builder, "/build", "/build"
        )

        assert selectable_stages(spec)["builder"][0] == "Builder"

    def test_a_suppressed_stage_spec_alias_is_never_selectable(self) -> None:
        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, stage_name="internal")
            .apk_install("curl")
            .with_stage("tools")
        )
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy_from_stage(
            tools, "/usr/bin/curl", "/usr/local/bin/curl"
        )

        assert set(selectable_stages(spec)) == {"tools"}
        with pytest.raises(SpecValidationError, match="Unknown target_stage 'internal'"):
            spec.content_hash(client=None, target_stage="internal")


class TestMultiStageSyntaxDirective:
    """``to_dockerfile(syntax=...)`` emits the parser directive once per Dockerfile."""

    def test_default_emits_the_default_directive_exactly_once_at_the_top(self) -> None:
        df = _uv_pipeline_spec().to_dockerfile()

        assert df.startswith("# syntax=docker/dockerfile:1.7\nFROM python:3.12-slim AS builder\n")
        assert df.count("# syntax=") == 1

    def test_syntax_none_omits_header_while_retaining_buildkit_features(self) -> None:
        df = _uv_pipeline_spec().to_dockerfile(syntax=None)

        assert df.startswith("FROM python:3.12-slim AS builder\n")
        assert "# syntax=" not in df
        # Dropping the parser directive must not silently drop BuildKit features
        # that BuildKit's built-in frontend already supports without it.
        assert "--mount=type=cache,target=/root/.cache/uv,sharing=locked" in df
        assert "COPY --from=ghcr.io/astral-sh/uv:" in df
        assert "COPY --from=builder" in df

    @pytest.mark.parametrize(
        "syntax",
        [
            "docker/dockerfile:1.10",
            f"docker/dockerfile:1.7@{_sha256_digest('ab')}",
        ],
        ids=["custom-version", "digest-pinned"],
    )
    def test_custom_syntax_emitted_exactly_once_at_the_top(self, syntax: str) -> None:
        df = _uv_pipeline_spec().to_dockerfile(syntax=syntax)

        assert df.startswith(f"# syntax={syntax}\nFROM python:3.12-slim AS builder\n")
        assert df.count("# syntax=") == 1

    def test_a_transitive_stage_using_copy_parents_promotes_the_file_directive(self) -> None:
        """The single directive heads the whole file, so any stage can promote it."""
        builder = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/work/", content_hash="sha256:abc", parents=True
        )
        spec = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            builder.with_stage("builder"), "/work", "/usr/share/nginx/html"
        )

        df = spec.to_dockerfile()

        assert df.startswith("# syntax=docker/dockerfile:1.20\nFROM alpine:3.20 AS builder\n")
        assert df.count("# syntax=") == 1
        assert spec.content_hash(client=None) == spec.content_hash(
            client=None, syntax="docker/dockerfile:1.20"
        )


class TestMultiStagePresentationFormatting:
    """A header belongs to the file, and comment suppression spans every stage."""

    def test_header_is_emitted_once_after_the_single_syntax_directive(self) -> None:
        df = _uv_pipeline_spec().to_dockerfile(
            header=["DO NOT EDIT — generated by containerspec", "Owner: platform"]
        )

        assert df.startswith(
            "# syntax=docker/dockerfile:1.7\n"
            "# DO NOT EDIT — generated by containerspec\n"
            "# Owner: platform\n"
            "\n"
            "FROM python:3.12-slim AS builder\n"
        )
        assert df.count("# Owner: platform") == 1
        assert "FROM python:3.12-slim AS builder" in df
        assert df.count("FROM python:3.12-slim") == 2

    def test_comments_false_suppresses_annotations_in_every_stage(self) -> None:
        df = _uv_pipeline_spec().to_dockerfile(comments=False)

        assert "# add_python" not in df
        assert "# uv_pip_install" not in df
        assert "# copy_from_stage" not in df
        assert "# pip_install" not in df
        # Directives from both stages still render, so suppression stayed
        # presentation-only rather than dropping layer output.
        assert "RUN uv python install 3.12" in df
        assert "COPY --from=builder /opt/venv /opt/venv" in df
        assert '"pip", "install", "rich"' in df
        assert df.count("FROM python:3.12-slim") == 2


class TestStageCommentPlacement:
    """Each stage's presentation comment renders above its own ``FROM``."""

    def test_each_stage_comment_renders_above_its_own_from(self) -> None:
        builder = (
            ImageSpec.from_registry(
                "python:3.12-slim", pin_digest=False, comment=["Wheel builder.", "Not shipped."]
            )
            .run_commands("echo build")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_stage(builder, "/out", "/out")
            .with_stage("runtime", comment="Shipped runtime.")
        )

        df = runtime.spec.to_dockerfile(comments=False)

        assert "# Wheel builder.\n# Not shipped.\nFROM python:3.12-slim AS builder\n" in df
        assert "\n# Shipped runtime.\nFROM python:3.12-slim\n" in df
        assert df.count("# Shipped runtime.") == 1

    def test_from_stage_does_not_inherit_the_parent_stage_comment(self) -> None:
        base = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, comment="Shared base."
        ).with_stage("base")

        runtime = ImageSpec.from_stage(base).run_commands("echo hi")

        df = runtime.to_dockerfile()
        assert df.count("# Shared base.") == 1
        assert "# Shared base." not in df.split("FROM base\n", 1)[1]

    def test_with_stage_comment_overrides_or_keeps_the_spec_comment(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="From registry.")

        kept = spec.with_stage("kept")
        overridden = spec.with_stage("overridden", comment="Stage rationale.")

        assert kept.spec.to_dockerfile().split("FROM", 1)[0].strip().endswith("# From registry.")
        assert (
            overridden.spec.to_dockerfile()
            .split("FROM", 1)[0]
            .strip()
            .endswith("# Stage rationale.")
        )

    def test_a_composed_dockerfile_preserves_stage_and_instruction_comments(self) -> None:
        base = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, comment="Shared base."
        ).with_stage("base")
        api = (
            ImageSpec.from_stage(base, stage_name="suppressed", comment="API target.")
            .comment("API instruction.")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker = (
            ImageSpec.from_stage(base, comment="Worker target.")
            .run_commands("echo worker")
            .with_stage("worker")
        )

        df = DockerfileSpec.from_stages(api, worker)

        rendered = df.to_dockerfile(comments=False)
        assert "\n# Shared base.\nFROM alpine:3.20 AS base\n" in rendered
        assert "\n# API target.\nFROM base AS api\n" in rendered
        assert "# API instruction.\nRUN echo api\n" in rendered
        assert "\n# Worker target.\nFROM base AS worker\n" in rendered

    def test_identical_stages_differing_only_in_comments_keep_the_first_comment(self) -> None:
        first = (
            ImageSpec.from_registry(
                "alpine:3.20", pin_digest=False, comment="First stage rationale."
            )
            .run_commands("echo hi")
            .comment("First rationale.")
            .with_stage("shared")
        )
        second = (
            ImageSpec.from_registry(
                "alpine:3.20", pin_digest=False, comment="Second stage rationale."
            )
            .run_commands("echo hi")
            .comment("Second rationale.")
            .with_stage("shared")
        )
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(first, "/first", "/first")
            .copy_from_stage(second, "/second", "/second")
        )

        df = runtime.to_dockerfile()

        assert df.count("FROM alpine:3.20 AS shared") == 1
        assert "# First stage rationale." in df
        assert "# Second stage rationale." not in df
        assert "# First rationale." in df
        assert "# Second rationale." not in df


class TestStageInheritedShell:
    def test_a_parent_stage_shell_insulates_built_in_layers_in_both_stages(self) -> None:
        parent = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .shell(["cmd.exe", "/S", "/C"])
            .user(uid=1000, gid=1000, name="app")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(parent).chown("/data")

        df = child.to_dockerfile()

        parent_body, child_body = df.split("FROM base\n", 1)
        assert 'RUN ["/bin/sh", "-c", ' in parent_body
        assert "RUN if ! (while IFS=: read -r n" not in parent_body
        assert 'RUN ["/bin/sh", "-c", ' in child_body
        assert '"mkdir -p /data && chown -R 1000:1000 /data"' in child_body

    def test_a_parent_stage_shell_drives_a_child_stage_run_script(self) -> None:
        parent = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-ec"])
            .with_stage("base")
        )
        child = ImageSpec.from_stage(parent).run_script("echo $0")

        df = child.to_dockerfile(buildkit=False)

        assert '# run_script()\nRUN ["/bin/bash", "-ec", "echo $0\\n"]' in df


class TestStageArgScope:
    """Cache-bust ARGs are redeclared after ``FROM``; ENV remains inherited."""

    @staticmethod
    def _parent(arg_name: str) -> StageSpec:
        return (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .arg(arg_name)
            .with_stage("parent")
        )

    def test_a_parent_stage_arg_is_rejected_and_the_error_says_where_to_redeclare(
        self,
    ) -> None:
        child = ImageSpec.from_stage(self._parent("SECURITY_UPDATE"))

        with pytest.raises(
            SpecValidationError, match=r"declared with .arg\(\) only in a parent"
        ) as excinfo:
            child.apt_update(cache_bust_arg="SECURITY_UPDATE")
        assert "redeclare .arg('SECURITY_UPDATE') in this stage" in str(excinfo.value)
        assert "reset ARG scope at FROM" in str(excinfo.value)

    def test_redeclaring_the_arg_in_the_child_stage_renders_the_value(self) -> None:
        child = (
            ImageSpec.from_stage(self._parent("SECURITY_UPDATE"))
            .arg("SECURITY_UPDATE")
            .apt_update(cache_bust_arg="SECURITY_UPDATE")
        )

        parent_body, child_body = child.to_dockerfile().split("FROM parent\n", 1)

        assert "ARG SECURITY_UPDATE" in parent_body
        assert "ARG SECURITY_UPDATE" in child_body
        assert r": \"${SECURITY_UPDATE}\" && " in child_body

    def test_an_inherited_env_still_shadows_a_child_arg(self) -> None:
        parent = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .env({"SECURITY_UPDATE": "daily"})
            .with_stage("parent")
        )
        child = ImageSpec.from_stage(parent).arg("SECURITY_UPDATE")

        with pytest.raises(SpecValidationError, match="shadowed by an active ENV"):
            child.apt_update(cache_bust_arg="SECURITY_UPDATE")

    def test_a_directly_constructed_layer_gets_the_same_parent_stage_error(self) -> None:
        child = replace(
            ImageSpec.from_stage(self._parent("SECURITY_UPDATE")),
            layers=(SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),),
        )

        with pytest.raises(SpecValidationError, match="only in a parent"):
            child.to_dockerfile()


class TestRegistryPushStageTargeting:
    @pytest.mark.asyncio
    async def test_targeted_push_enriches_from_the_selected_stage_spec(self) -> None:
        digest = _sha256_digest("ef")
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        async def write_metadata(**call: Any) -> None:
            await asyncio.to_thread(
                Path(call["metadata_file"]).write_text,
                json.dumps({"containerimage.digest": digest}),
                encoding="utf-8",
            )

        result = await spec.build(
            RegistryTarget(name="registry.example.com/team/app"),
            backend=FakeBackend(on_export=write_metadata),
            target_stage="BUILDER",
        )

        targeted_hash = spec.content_hash(client=None, target_stage="builder")[:16]
        assert isinstance(result, PushedImage)
        assert (result.uid, result.hf_home) == (1000, "/home/app/.cache/huggingface")
        assert result.digest == digest
        assert result.spec_hash == targeted_hash
        assert result.tag == f"registry.example.com/team/app:sha-{targeted_hash}"


class TestBindMountStageGraph:
    def test_run_commands_registers_the_stage_it_reads_from(self) -> None:
        stage = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .workdir("/app")
            .with_stage("assets")
        )
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=stage)]
        )

        assert [collected.name for collected in spec._collect_stages()] == ["assets"]
        df = spec.to_dockerfile()
        assert df.index("FROM node:22 AS assets") < df.index("FROM base")

    def test_run_script_registers_the_stage_it_reads_from(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "ls /assets\n", mounts=[BindMount("/assets", from_stage=stage)]
        )

        assert [collected.name for collected in spec._collect_stages()] == ["assets"]
        assert "FROM node:22 AS assets" in spec.to_dockerfile()

    def test_uv_sync_registers_the_stage_it_reads_from(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            mounts=[BindMount("/assets", from_stage=stage)]
        )

        assert [collected.name for collected in spec._collect_stages()] == ["assets"]
        assert "FROM node:22 AS assets" in spec.to_dockerfile()

    def test_uv_sync_image_reference_shadowing_a_stage_is_rejected(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        base = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(stage, "/a", "/a")

        with pytest.raises(SpecValidationError, match=r"BindMount\(from_image='Assets'\) shadows"):
            base.uv_sync(mounts=[BindMount("/assets", from_image="Assets")])

    def test_pnpm_install_lockfile_registers_the_stage_it_reads_from(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            mounts=[BindMount("/assets", from_stage=stage)]
        )

        assert [collected.name for collected in spec._collect_stages()] == ["assets"]
        assert "FROM node:22 AS assets" in spec.to_dockerfile()

    def test_pnpm_install_lockfile_image_reference_shadowing_a_stage_is_rejected(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        base = ImageSpec.from_registry("node:22-slim", pin_digest=False).copy_from_stage(
            stage, "/a", "/a"
        )

        with pytest.raises(SpecValidationError, match=r"BindMount\(from_image='Assets'\) shadows"):
            base.pnpm_install_lockfile(mounts=[BindMount("/assets", from_image="Assets")])

    @pytest.mark.parametrize("source_kind", ["stage", "image"])
    def test_spec_context_root_is_not_inherited_by_builder_backed_binds(
        self, tmp_path: Path, source_kind: str
    ) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        mount = BindMount(
            "/assets",
            from_stage=stage if source_kind == "stage" else None,
            from_image="ghcr.io/acme/assets:1" if source_kind == "image" else None,
        )

        spec = ImageSpec.from_registry("base", pin_digest=False, context_dir=tmp_path).run_commands(
            "ls /assets", mounts=[mount]
        )

        dockerfile = spec.to_dockerfile()
        expected_from = "assets" if source_kind == "stage" else "ghcr.io/acme/assets:1"
        assert f"--mount=type=bind,from={expected_from},target=/assets" in dockerfile
        assert str(tmp_path) not in dockerfile

    def test_direct_spec_construction_collects_the_bind_stage(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec(
            base="base",
            pin_digest=False,
            layers=(RunCommands(("ls /assets",), (BindMount("/assets", from_stage=stage),)),),
        )

        assert "FROM node:22 AS assets" in spec.to_dockerfile()

    def test_transitive_stage_dependencies_are_emitted_in_order(self) -> None:
        parent = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .workdir("/app")
            .with_stage("parent")
        )
        child = ImageSpec.from_stage(parent).run_commands("node --version").with_stage("assets")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=child)]
        )

        df = spec.to_dockerfile()

        assert df.index("AS parent") < df.index("AS assets") < df.index("FROM base")

    def test_repeating_the_same_stage_keeps_one_registration(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "ls /assets",
            mounts=[
                BindMount("/a", from_stage=stage),
                BindMount("/b", from_stage=stage),
            ],
        )

        assert len(spec.stages) == 1
        assert spec.to_dockerfile().count("FROM node:22 AS assets") == 1

    @pytest.mark.parametrize("method", ["run_commands", "run_script"])
    def test_image_reference_shadowing_a_stage_is_rejected_case_insensitively(
        self, method: str
    ) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        base = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(stage, "/a", "/a")
        mount = BindMount("/assets", from_image="Assets")

        with pytest.raises(SpecValidationError, match=r"BindMount\(from_image='Assets'\) shadows"):
            if method == "run_commands":
                base.run_commands("ls /assets", mounts=[mount])
            else:
                base.run_script("ls /assets\n", mounts=[mount])

    def test_conflicting_duplicate_stage_name_is_rejected_before_any_file_is_read(self) -> None:
        registered = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        conflicting = ImageSpec.from_registry("other:1", pin_digest=False).with_stage("assets")

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name"):
            (
                ImageSpec.from_registry("base", pin_digest=False)
                .copy_from_stage(registered, "/a", "/a")
                .run_commands("ls", mounts=[BindMount("/b", from_stage=conflicting)])
            )

    def test_stage_graph_is_validated_before_host_sources_are_hashed(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")

        with pytest.raises(SpecValidationError, match="shadows a build stage"):
            (
                ImageSpec.from_registry("base", pin_digest=False)
                .copy_from_stage(stage, "/a", "/a")
                .run_commands(
                    "ls",
                    mounts=[
                        BindMount("/missing", source="this-source-does-not-exist"),
                        BindMount("/assets", from_image="assets"),
                    ],
                )
            )


def _shared_target_graph() -> tuple[StageSpec, StageSpec, StageSpec, StageSpec]:
    """``base`` and ``builder`` shared by sibling ``api`` and ``worker`` targets.

    Each leaf also copies one reference only it uses, so a test can tell a
    whole-file digest sweep apart from a target-scoped one.
    """
    base = ImageSpec.from_registry("alpine:3.20").run_commands("setup-base").with_stage("base")
    builder = ImageSpec.from_stage(base).run_commands("build-artifacts").with_stage("builder")
    api = (
        ImageSpec.from_stage(builder)
        .copy_from_image("ghcr.io/acme/api-assets:1.0", "/srv/api", "/srv/api")
        .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
        .run_commands("serve-api")
        .with_stage("api")
    )
    worker = (
        ImageSpec.from_stage(builder)
        .copy_from_image("ghcr.io/acme/worker-assets:1.0", "/srv/worker", "/srv/worker")
        .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
        .run_commands("run-worker")
        .with_stage("worker")
    )
    return base, builder, api, worker


def _recording_resolver(calls: list[str]) -> Callable[[str], str]:
    """A digest resolver that records each reference it is asked to pin."""

    def resolve(ref: str) -> str:
        calls.append(ref)
        return _sha256_digest("ab")

    return resolve


class TestDockerfileSpec:
    def test_shared_stages_emit_once_in_caller_leaf_order(self) -> None:
        base, builder, api, worker = _shared_target_graph()

        df = DockerfileSpec.from_stages(api, worker)

        assert df.stages == (base, builder, api, worker)
        text = df.to_dockerfile()
        assert text.count("FROM alpine:3.20 AS base") == 1
        assert text.count("FROM base AS builder") == 1
        assert text.index("AS builder") < text.index("AS api") < text.index("AS worker")

    def test_reversing_the_targets_reverses_only_the_leaf_order(self) -> None:
        base, builder, api, worker = _shared_target_graph()

        assert DockerfileSpec.from_stages(worker, api).stages == (base, builder, worker, api)

    def test_an_ancestor_and_a_descendant_target_emit_the_ancestor_once(self) -> None:
        base, builder, api, _ = _shared_target_graph()

        assert DockerfileSpec.from_stages(builder, api).stages == (base, builder, api)
        assert DockerfileSpec.from_stages(api, builder).stages == (base, builder, api)

    def test_construction_requires_at_least_one_target(self) -> None:
        with pytest.raises(SpecValidationError, match="at least one target"):
            DockerfileSpec(targets=())

    def test_construction_requires_a_tuple_of_targets(self) -> None:
        _, _, api, _ = _shared_target_graph()

        with pytest.raises(TypeError, match="targets must be a tuple"):
            DockerfileSpec(targets=[api])  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        "stage_name", [pytest.param(None, id="unnamed"), pytest.param("api", id="named")]
    )
    def test_a_raw_image_spec_target_is_rejected(self, stage_name: str | None) -> None:
        image = ImageSpec.from_registry("alpine:3.20", stage_name=stage_name)

        with pytest.raises(TypeError, match=r"create one with ImageSpec\.with_stage\(name\)"):
            DockerfileSpec.from_stages(image)  # type: ignore[arg-type]  # runtime type boundary

    def test_duplicate_targets_are_rejected_before_the_graph_deduplicates_them(self) -> None:
        _, _, api, worker = _shared_target_graph()

        for targets in (
            (api, api),
            (api, worker, api),
            (api, StageSpec(name="API", spec=api.spec)),
        ):
            with pytest.raises(SpecValidationError, match="Duplicate DockerfileSpec target"):
                DockerfileSpec.from_stages(*targets)

    def test_a_shared_stage_name_with_different_specs_is_rejected(self) -> None:
        first_base = ImageSpec.from_registry("alpine:3.20").with_stage("base")
        second_base = ImageSpec.from_registry("alpine:3.21").with_stage("base")
        first = ImageSpec.from_stage(first_base).with_stage("first")
        second = ImageSpec.from_stage(second_base).with_stage("second")

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name"):
            DockerfileSpec.from_stages(first, second)

    def test_a_shared_stage_differing_only_in_hash_copies_deduplicates(self) -> None:
        """Construction policy is not image identity, so the shared stage emits once."""
        disk_free = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, hash_copies=False)
            .copy("./app", "/app")
            .with_stage("base")
        )
        manual = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy("./app", "/app", content_hash="")
            .with_stage("base")
        )
        first = ImageSpec.from_stage(disk_free).with_stage("first")
        second = ImageSpec.from_stage(manual).with_stage("second")

        df = DockerfileSpec.from_stages(first, second)

        assert [stage.name for stage in df.stages] == ["base", "first", "second"]
        assert df.to_dockerfile().count("AS base") == 1

    def test_a_shared_stage_with_a_differing_copy_hash_still_conflicts(self) -> None:
        first_base = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy("./app", "/app", content_hash="")
            .with_stage("base")
        )
        second_base = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy("./app", "/app", content_hash="sha256:abc")
            .with_stage("base")
        )
        first = ImageSpec.from_stage(first_base).with_stage("first")
        second = ImageSpec.from_stage(second_base).with_stage("second")

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name"):
            DockerfileSpec.from_stages(first, second)

    def test_a_normalized_emitted_stage_keeps_the_disk_free_policy(self, tmp_path: Path) -> None:
        source = tmp_path / "app.py"
        source.write_text("print('hi')\n")
        spec = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, hash_copies=False, stage_name="base"
        ).copy(str(source), "/app/app.py")

        normalized = DockerfileSpec.from_stages(spec.with_stage("base")).stages[0].spec

        assert normalized is not spec
        assert normalized.stage_name is None
        assert normalized.hash_copies is False
        copied = normalized.copy(str(source), "/app/other.py").layers[-1]
        assert isinstance(copied, Copy)
        assert copied.content_hash == ""

    def test_case_only_names_in_the_shared_upstream_graph_are_rejected(self) -> None:
        shared = ImageSpec.from_registry("alpine:3.20")
        first = ImageSpec.from_stage(shared.with_stage("base")).with_stage("first")
        second = ImageSpec.from_stage(shared.with_stage("BASE")).with_stage("second")

        with pytest.raises(SpecValidationError, match="differ only in case"):
            DockerfileSpec.from_stages(first, second)

    @pytest.mark.parametrize(
        "reversed_order",
        [pytest.param(False, id="stage-first"), pytest.param(True, id="consumer-first")],
    )
    def test_a_sibling_from_shadowing_another_targets_stage_is_rejected(
        self, reversed_order: bool
    ) -> None:
        stage = ImageSpec.from_registry("alpine:3.20").with_stage("base")
        consumer = ImageSpec.from_registry("base").with_stage("consumer")
        ordered = (consumer, stage) if reversed_order else (stage, consumer)

        with pytest.raises(SpecValidationError, match="shadows a build stage"):
            DockerfileSpec.from_stages(*ordered)

    def test_a_sibling_copy_from_image_shadowing_a_stage_is_rejected(self) -> None:
        tools = ImageSpec.from_registry("ghcr.io/acme/tools:1.2").with_stage("tools")
        consumer = (
            ImageSpec.from_registry("alpine:3.20")
            .copy_from_image("tools", "/bin/tool", "/usr/local/bin/tool")
            .with_stage("consumer")
        )

        with pytest.raises(SpecValidationError, match=r"copy_from_image\('tools'\) shadows"):
            DockerfileSpec.from_stages(tools, consumer)

    def test_a_sibling_bind_mount_image_shadowing_a_stage_is_rejected(self) -> None:
        tools = ImageSpec.from_registry("ghcr.io/acme/tools:1.2").with_stage("tools")
        consumer = (
            ImageSpec.from_registry("alpine:3.20")
            .run_commands("ls /tools", mounts=[BindMount("/tools", from_image="tools")])
            .with_stage("consumer")
        )

        with pytest.raises(SpecValidationError, match=r"BindMount\(from_image='tools'\) shadows"):
            DockerfileSpec.from_stages(tools, consumer)

    def test_stage_lookup_is_case_insensitive(self) -> None:
        _, builder, api, _ = _shared_target_graph()

        df = DockerfileSpec.from_stages(api)

        assert df.stage("BUILDER") == builder
        assert df.stage("api") == api

    def test_stage_lookup_uses_the_emitted_stage_identity(self) -> None:
        ancestor = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("internal")
        inner = ImageSpec(
            base="python:3.12-slim",
            pin_digest=False,
            stages=(ancestor,),
            stage_name="internal",
        )
        df = DockerfileSpec.from_stages(inner.with_stage("api"))

        selected = df.stage("api")
        expected = replace(inner, stage_name=None).content_hash(client=None)

        assert selected.name == "api"
        assert selected in df.targets
        assert selected.spec.content_hash(client=None) == expected
        assert df.targets[0].spec.content_hash(client=None) == expected
        assert df.stages[-1].spec.content_hash(client=None) == expected

    def test_targets_and_stage_lookup_share_identity_when_stage_name_matches_target_name(
        self,
    ) -> None:
        api_spec = ImageSpec.from_registry(
            "python:3.12-slim", pin_digest=False, stage_name="api"
        ).workdir("/app")
        df = DockerfileSpec.from_stages(api_spec.with_stage("api"))

        selected = df.stage("api")

        assert selected in df.targets
        assert df.targets[0].spec.stage_name is None
        assert df.targets[0].spec.content_hash(client=None) == selected.spec.content_hash(
            client=None
        )
        assert selected.spec.content_hash(client=None) == replace(
            api_spec, stage_name=None
        ).content_hash(client=None)

    def test_nested_stages_and_bind_mounts_share_the_normalized_emitted_identity(self) -> None:
        dep = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, stage_name="dep_alias")
            .run_commands("echo dep")
            .with_stage("dep")
        )
        builder = (
            ImageSpec.from_stage(dep, stage_name="builder_alias")
            .run_commands("ls /dep", mounts=[BindMount("/dep", from_stage=dep)])
            .with_stage("builder")
        )
        root = ImageSpec.from_stage(builder, stage_name="root_alias").with_stage("root")
        df = DockerfileSpec.from_stages(root)

        root_stage = df.stage("root")
        builder_stage = df.stage("builder")
        dep_stage = df.stage("dep")

        assert root_stage in df.targets
        assert root_stage.spec.stages[0].spec.content_hash(
            client=None
        ) == builder_stage.spec.content_hash(client=None)
        assert builder_stage.spec.stages[0].spec.content_hash(
            client=None
        ) == dep_stage.spec.content_hash(client=None)
        layer = builder_stage.spec.layers[0]
        assert isinstance(layer, RunCommands)
        mount = layer.mounts[0]
        assert isinstance(mount, BindMount)
        assert mount.from_stage is not None
        assert mount.from_stage.spec.stage_name is None
        assert mount.from_stage.spec.content_hash(client=None) == dep_stage.spec.content_hash(
            client=None
        )
        assert builder_stage.spec.content_hash(client=None) == root.spec.content_hash(
            client=None, target_stage="builder"
        )

    @pytest.mark.parametrize(
        ("name", "match"),
        [
            pytest.param("missing", "available stages: api, base, builder", id="unknown"),
            pytest.param("bad name", "Invalid target_stage", id="invalid-syntax"),
        ],
    )
    def test_stage_lookup_rejects_a_name_the_file_cannot_select(
        self, name: str, match: str
    ) -> None:
        _, _, api, _ = _shared_target_graph()

        with pytest.raises(SpecValidationError, match=match):
            DockerfileSpec.from_stages(api).stage(name)

    def test_presentation_options_apply_once_across_every_stage(self) -> None:
        _, _, api, worker = _shared_target_graph()

        text = DockerfileSpec.from_stages(api, worker).to_dockerfile(
            header=["deploy: api", "deploy: worker"], comments=False
        )

        lines = text.splitlines()
        assert lines[0] == "# syntax=docker/dockerfile:1.7"
        assert lines[1:4] == ["# deploy: api", "# deploy: worker", ""]
        assert text.count("# syntax=") == 1
        assert "# run_commands(" not in text

    def test_copy_parents_in_one_sibling_promotes_the_omitted_syntax(self) -> None:
        _, _, api, worker = _shared_target_graph()
        parents_worker = worker.spec.copy(
            "packages/a/pyproject.toml", "/work/", content_hash="sha256:abc", parents=True
        ).with_stage("worker")

        df = DockerfileSpec.from_stages(api, parents_worker)

        assert df.to_dockerfile().splitlines()[0] == "# syntax=docker/dockerfile:1.20"
        explicit = df.to_dockerfile(syntax="docker/dockerfile:1.7").splitlines()[0]
        assert explicit == "# syntax=docker/dockerfile:1.7"

    def test_portable_rendering_rejects_a_sibling_buildkit_only_feature(self) -> None:
        _, _, api, worker = _shared_target_graph()
        parents_worker = worker.spec.copy(
            "packages/a/pyproject.toml", "/work/", content_hash="sha256:abc", parents=True
        ).with_stage("worker")

        assert "# syntax=" not in DockerfileSpec.from_stages(api).to_dockerfile(buildkit=False)
        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            DockerfileSpec.from_stages(api, parents_worker).to_dockerfile(buildkit=False)

    async def test_resolve_digests_resolves_each_unique_reference_once(self) -> None:
        _, _, api, worker = _shared_target_graph()
        calls: list[str] = []

        pins = await DockerfileSpec.from_stages(api, worker).resolve_digests(
            resolver=_recording_resolver(calls)
        )

        assert calls == [
            "alpine:3.20",
            "ghcr.io/acme/api-assets:1.0",
            "ghcr.io/acme/tools:1.2",
            "ghcr.io/acme/worker-assets:1.0",
        ]
        assert list(pins) == calls

    @pytest.mark.parametrize(
        ("target_stage", "expected"),
        [
            pytest.param(
                "api",
                [
                    "alpine:3.20",
                    "ghcr.io/acme/api-assets:1.0",
                    "ghcr.io/acme/tools:1.2",
                ],
                id="selected-stage",
            ),
            pytest.param("builder", ["alpine:3.20"], id="ancestor-stage"),
            pytest.param(
                "WORKER",
                [
                    "alpine:3.20",
                    "ghcr.io/acme/worker-assets:1.0",
                    "ghcr.io/acme/tools:1.2",
                ],
                id="case-insensitive-sibling",
            ),
        ],
    )
    async def test_resolve_digests_scopes_to_one_target_stage(
        self, target_stage: str, expected: list[str]
    ) -> None:
        _, _, api, worker = _shared_target_graph()
        calls: list[str] = []

        await DockerfileSpec.from_stages(api, worker).resolve_digests(
            resolver=_recording_resolver(calls), target_stage=target_stage
        )

        assert calls == expected

    async def test_resolve_digests_rejects_an_unknown_target_before_any_lookup(self) -> None:
        _, _, api, _ = _shared_target_graph()
        calls: list[str] = []

        with pytest.raises(SpecValidationError, match="Unknown target_stage"):
            await DockerfileSpec.from_stages(api).resolve_digests(
                resolver=_recording_resolver(calls), target_stage="missing"
            )

        assert calls == []

    async def test_resolve_digests_via_client_covers_whole_file_and_target_stage(self) -> None:
        _, _, api, worker = _shared_target_graph()
        df = DockerfileSpec.from_stages(api, worker)
        digests = {
            "alpine:3.20": _sha256_digest("11"),
            "ghcr.io/acme/api-assets:1.0": _sha256_digest("22"),
            "ghcr.io/acme/tools:1.2": _sha256_digest("33"),
            "ghcr.io/acme/worker-assets:1.0": _sha256_digest("44"),
        }

        whole_client = FakeDockerClient(registry_digests=digests)
        whole_pins = await df.resolve_digests(client=whole_client)

        assert whole_pins == digests
        assert whole_client.images.registry_calls == [
            "alpine:3.20",
            "ghcr.io/acme/api-assets:1.0",
            "ghcr.io/acme/tools:1.2",
            "ghcr.io/acme/worker-assets:1.0",
        ]

        scoped_client = FakeDockerClient(registry_digests=digests)
        scoped_pins = await df.resolve_digests(client=scoped_client, target_stage="builder")

        assert scoped_pins == {"alpine:3.20": digests["alpine:3.20"]}
        assert scoped_client.images.registry_calls == ["alpine:3.20"]

    async def test_resolve_digests_requires_exactly_one_provider(self) -> None:
        _, _, api, _ = _shared_target_graph()
        df = DockerfileSpec.from_stages(api)

        with pytest.raises(SpecValidationError, match="exactly one of 'client' or 'resolver'"):
            await df.resolve_digests()
        with pytest.raises(SpecValidationError, match="exactly one of 'client' or 'resolver'"):
            await df.resolve_digests(client=MagicMock(), resolver=_recording_resolver([]))

    async def test_targeted_resolution_ignores_a_sibling_buildkit_only_layer(self) -> None:
        _, _, api, worker = _shared_target_graph()
        parents_worker = worker.spec.copy(
            "packages/a/pyproject.toml", "/work/", content_hash="sha256:abc", parents=True
        ).with_stage("worker")
        df = DockerfileSpec.from_stages(api, parents_worker)
        calls: list[str] = []

        await df.resolve_digests(
            resolver=_recording_resolver(calls), buildkit=False, target_stage="api"
        )

        assert calls == [
            "alpine:3.20",
            "ghcr.io/acme/api-assets:1.0",
            "ghcr.io/acme/tools:1.2",
        ]
        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            await df.resolve_digests(resolver=_recording_resolver([]), buildkit=False)

    def test_resolved_digests_must_cover_every_emitted_stage(self) -> None:
        _, _, api, worker = _shared_target_graph()

        with pytest.raises(SpecValidationError, match="missing digest"):
            DockerfileSpec.from_stages(api, worker).to_dockerfile(
                resolved_digests={"alpine:3.20": _sha256_digest("ab")}
            )

    @pytest.mark.parametrize("strict", [False, True])
    async def test_a_pinned_dockerfile_round_trips_through_load_dockerfile_pins(
        self, tmp_path: Path, strict: bool
    ) -> None:
        _, _, api, worker = _shared_target_graph()
        df = DockerfileSpec.from_stages(api, worker)
        pins = await df.resolve_digests(resolver=_recording_resolver([]))
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(df.to_dockerfile(resolved_digests=pins), encoding="utf-8")

        loaded = load_dockerfile_pins(dockerfile, strict=strict)

        assert loaded == pins
        assert df.stage("api").spec.content_hash(resolved_digests=loaded) == api.spec.content_hash(
            resolved_digests=pins
        )
        assert df.stage("worker").spec.tag(
            "acme/worker", resolved_digests=loaded
        ) == worker.spec.tag("acme/worker", resolved_digests=pins)


class TestImageSpecGlobalArgs:
    """File-global ``ARG`` declarations on ``ImageSpec`` and its projections."""

    def test_declarations_keep_first_seen_order_and_collapse_exact_duplicates(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("APP", "app1")
            .global_arg("TIER", "web")
            .global_arg("APP", "app1")
        )

        assert spec.global_args == (Arg("APP", "app1"), Arg("TIER", "web"))

    def test_global_args_must_be_a_tuple_of_arg(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        with pytest.raises(TypeError, match="global_args must be a tuple of Arg"):
            replace(base, global_args=[Arg("APP", "app1")])  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(TypeError, match="global_args must contain Arg entries"):
            replace(base, global_args=("APP",))  # type: ignore[arg-type]  # runtime type boundary

    def test_a_conflicting_declaration_fails_eagerly_without_echoing_defaults(self) -> None:
        stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("TOKEN", "first-secret")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(stage)

        with pytest.raises(SpecValidationError, match="Conflicting global ARG 'TOKEN'") as exc:
            child.global_arg("TOKEN", "second-secret")

        assert "first-secret" not in str(exc.value)
        assert "second-secret" not in str(exc.value)

    def test_a_conflicting_direct_field_fails_at_construction(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        with pytest.raises(SpecValidationError, match="Conflicting global ARG 'APP'"):
            replace(base, global_args=(Arg("APP", "one"), Arg("APP", "two")))

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param(Arg("TOKEN"), Arg("TOKEN", "now-set"), id="default-presence"),
            pytest.param(
                Arg("TOKEN", "secret-value"),
                Arg("TOKEN", "secret-value", expand=True),
                id="expansion",
            ),
        ],
    )
    def test_a_conflict_covers_default_presence_and_expansion_without_leaking_values(
        self, first: Arg, second: Arg
    ) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        with pytest.raises(SpecValidationError, match="Conflicting global ARG 'TOKEN'") as exc:
            replace(base, global_args=(first, second))

        assert "now-set" not in str(exc.value)
        assert "secret-value" not in str(exc.value)

    def test_global_arg_names_are_case_sensitive(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("APP", "upper")
            .global_arg("app", "lower")
        )

        assert spec.global_args == (Arg("APP", "upper"), Arg("app", "lower"))
        prelude = [line for line in spec.to_dockerfile().splitlines() if line.startswith("ARG ")]
        assert prelude == ["ARG APP=upper", "ARG app=lower"]

    def test_the_same_name_may_also_appear_as_an_in_stage_arg_with_a_different_default(
        self,
    ) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("APP", "global")
            .arg("APP", "stage")
        )

        df = spec.to_dockerfile()

        assert df.count("ARG APP=global") == 1
        assert df.count("ARG APP=stage") == 1

    def test_targeted_projection_keeps_the_complete_file_prelude_in_declaration_order(
        self,
    ) -> None:
        sibling = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("SIBLING", "s")
            .with_stage("sibling")
        )
        upstream = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("BASE_ONLY", "b")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .global_arg("APP", "a")
            .copy_from_stage(sibling, "/sibling", "/sibling")
            .copy_from_stage(upstream, "/app", "/app")
        )

        targeted = render_dockerfile(runtime, target_stage="builder")
        prelude = [line for line in targeted.splitlines() if line.startswith("ARG ")]

        assert prelude == ["ARG SIBLING=s", "ARG BASE_ONLY=b", "ARG APP=a"]
        assert "FROM alpine:3.20 AS builder\n" in targeted
        assert "AS sibling" not in targeted

    def test_a_stage_referenced_only_by_a_bind_mount_contributes_its_declaration(self) -> None:
        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("TOOL_VERSION", "1.2.3")
            .with_stage("tools")
        )
        consumer = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands(
            "tool --version", mounts=[BindMount("/tools", from_stage=tools)]
        )

        df = consumer.to_dockerfile()

        assert df.count("ARG TOOL_VERSION=1.2.3") == 1
        assert df.index("ARG TOOL_VERSION=1.2.3") < df.index("FROM alpine:3.20 AS tools")

    def test_a_targeted_projection_keeps_the_complete_file_order_across_nested_stages(
        self,
    ) -> None:
        sibling = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("SIBLING", "s")
            .with_stage("sibling")
        )
        upstream = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("UPSTREAM", "u")
            .with_stage("upstream")
        )
        builder = (
            ImageSpec.from_stage(upstream)
            .global_arg("BUILDER", "b")
            .run_commands("echo build")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .global_arg("ROOT", "r")
            .copy_from_stage(sibling, "/sibling", "/sibling")
            .copy_from_stage(builder, "/out", "/out")
        )

        targeted = render_dockerfile(runtime, target_stage="builder")
        prelude = [line for line in targeted.splitlines() if line.startswith("ARG ")]

        assert prelude == [
            "ARG SIBLING=s",
            "ARG UPSTREAM=u",
            "ARG BUILDER=b",
            "ARG ROOT=r",
        ]
        assert "AS sibling" not in targeted


class TestDockerfileSpecGlobalArgs:
    """A composed Dockerfile shares one merged ``ARG`` prelude across its handles."""

    @staticmethod
    def _targets() -> tuple[StageSpec, StageSpec]:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base)
            .global_arg("APP", "api")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("JOB", "default")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        return api, worker

    def test_leading_and_stage_declarations_merge_into_one_prelude(self) -> None:
        api, worker = self._targets()

        df = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "l")])

        assert df.global_args == (Arg("LEAD", "l"), Arg("APP", "api"), Arg("JOB", "default"))
        prelude = [line for line in df.to_dockerfile().splitlines() if line.startswith("ARG ")]
        assert prelude == ["ARG LEAD=l", "ARG APP=api", "ARG JOB=default"]

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_every_target_handle_renders_the_same_prelude(self, buildkit: bool) -> None:
        api, worker = self._targets()
        df = DockerfileSpec.from_stages(api, worker)

        file_prelude = df.to_dockerfile(buildkit=buildkit).split("FROM", 1)[0]
        api_prelude = df.stage("api").spec.to_dockerfile(buildkit=buildkit).split("FROM", 1)[0]
        worker_prelude = (
            df.stage("worker").spec.to_dockerfile(buildkit=buildkit).split("FROM", 1)[0]
        )

        assert api_prelude == file_prelude
        assert worker_prelude == file_prelude

    def test_a_nested_stage_declaration_does_not_displace_a_leading_declaration(self) -> None:
        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("TOOL_VERSION", "1.2.3")
            .with_stage("tools")
        )
        consumer = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .run_commands("tool --version", mounts=[BindMount("/tools", from_stage=tools)])
            .with_stage("consumer")
        )
        df = DockerfileSpec.from_stages(consumer, global_args=[Arg("LEAD", "l")])

        handle = df.stage("consumer").spec
        handle_prelude = handle.to_dockerfile().split("FROM", 1)[0]

        assert [line for line in handle_prelude.splitlines() if line.startswith("ARG ")] == [
            "ARG LEAD=l",
            "ARG TOOL_VERSION=1.2.3",
        ]
        assert handle_prelude == df.to_dockerfile().split("FROM", 1)[0]

    def test_a_bind_only_stage_handle_keeps_its_comment_and_the_complete_prelude(self) -> None:
        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="Tooling assets.")
            .global_arg("TOOL_VERSION", "1.2.3")
            .with_stage("tools")
        )
        consumer = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .run_commands("tool --version", mounts=[BindMount("/tools", from_stage=tools)])
            .with_stage("consumer")
        )
        df = DockerfileSpec.from_stages(consumer, global_args=[Arg("LEAD", "l")])

        rendered = df.stage("tools").spec.to_dockerfile(comments=False)

        assert [line for line in rendered.splitlines() if line.startswith("ARG ")] == [
            "ARG LEAD=l",
            "ARG TOOL_VERSION=1.2.3",
        ]
        assert "# Tooling assets.\nFROM alpine:3.20\n" in rendered

    def test_a_sibling_targets_declaration_reaches_every_handle(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = ImageSpec.from_stage(base).run_commands("echo api").with_stage("api")
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("JOB", "migrate")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df = DockerfileSpec.from_stages(api, worker)

        api_handle = df.stage("api").spec

        assert df.global_args == (Arg("JOB", "migrate"),)
        assert api_handle.global_args == ()
        assert "ARG JOB=migrate" in api_handle.to_dockerfile().split("FROM", 1)[0]
        assert api_handle.content_hash(client=None) != api.spec.content_hash(client=None)

    @pytest.mark.parametrize(
        ("worker_authored", "expected_prelude"),
        [
            pytest.param((), [], id="worker-without-authored-globals"),
            pytest.param(
                (Arg("WORKER_OWN", "own"),),
                ["ARG WORKER_OWN=own"],
                id="worker-with-authored-global",
            ),
        ],
    )
    def test_copying_from_a_handle_does_not_leak_originating_file_globals(
        self, worker_authored: tuple[Arg, ...], expected_prelude: list[str]
    ) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base)
            .global_arg("API_ONLY", "secret-api")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker_spec = ImageSpec.from_stage(base).run_commands("echo worker")
        for arg in worker_authored:
            worker_spec = worker_spec.global_arg(arg.name, arg.default, expand=arg.expand)
        df1 = DockerfileSpec.from_stages(
            api, worker_spec.with_stage("worker"), global_args=[Arg("LEAD_ONLY", "lead")]
        )

        new_root = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            df1.stage("worker"), "/out", "/out"
        )
        fresh_root = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            worker_spec.with_stage("worker"), "/out", "/out"
        )

        untargeted_prelude = [
            line
            for line in new_root.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ]
        targeted_prelude = [
            line
            for line in render_dockerfile(new_root, target_stage="worker")
            .split("FROM", 1)[0]
            .splitlines()
            if line.startswith("ARG ")
        ]

        assert untargeted_prelude == expected_prelude
        assert targeted_prelude == expected_prelude
        assert new_root.content_hash(client=None) == fresh_root.content_hash(client=None)
        assert new_root.content_hash(client=None, target_stage="worker") == fresh_root.content_hash(
            client=None, target_stage="worker"
        )

    def test_extending_from_a_handle_with_from_stage_does_not_conflict_with_sibling_globals(
        self,
    ) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base)
            .global_arg("APP", "api")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("WORKER_ONLY", "from-worker")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df1 = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "lead")])

        frontend = ImageSpec.from_stage(df1.stage("api")).global_arg("WORKER_ONLY", "frontend-own")
        prelude = [
            line
            for line in frontend.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ]

        assert prelude == ["ARG APP=api", "ARG WORKER_ONLY=frontend-own"]

    def test_bind_mounting_a_handle_does_not_leak_originating_file_globals(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base)
            .global_arg("API_ONLY", "api-val")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker = ImageSpec.from_stage(base).run_commands("echo worker").with_stage("worker")
        df1 = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "lead")])

        consumer = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands(
            "ls /mnt", mounts=[BindMount("/mnt", from_stage=df1.stage("worker"))]
        )
        prelude = [
            line
            for line in consumer.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ]
        targeted_prelude = [
            line
            for line in render_dockerfile(consumer, target_stage="worker")
            .split("FROM", 1)[0]
            .splitlines()
            if line.startswith("ARG ")
        ]

        assert prelude == []
        assert targeted_prelude == []

    @pytest.mark.parametrize(
        "api_authored",
        [
            pytest.param((), id="api-without-authored-globals"),
            pytest.param((Arg("APP", "api"),), id="api-with-authored-global"),
        ],
    )
    def test_recomposing_a_handle_into_a_new_dockerfile_clears_stale_projections(
        self, api_authored: tuple[Arg, ...]
    ) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api_spec = ImageSpec.from_stage(base).run_commands("echo api")
        for arg in api_authored:
            api_spec = api_spec.global_arg(arg.name, arg.default, expand=arg.expand)
        api = api_spec.with_stage("api")
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("WORKER_ONLY", "job")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df1 = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "l")]).global_arg(
            "EXTRA", "1"
        )

        recomposed = DockerfileSpec.from_stages(df1.stage("api"))
        fresh = DockerfileSpec.from_stages(api)

        assert recomposed.global_args == fresh.global_args
        assert recomposed.to_dockerfile() == fresh.to_dockerfile()
        assert recomposed.stage("api").spec.content_hash(client=None) == fresh.stage(
            "api"
        ).spec.content_hash(client=None)

    def test_direct_fluent_extension_clears_projection_while_comment_preserves_it(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base)
            .global_arg("APP", "api")
            .run_commands("echo api")
            .with_stage("api")
        )
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("WORKER_ONLY", "from-worker")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df1 = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "l")])
        api_handle = df1.stage("api").spec

        with_env = api_handle.env({"X": "1"})
        with_global = api_handle.global_arg("WORKER_ONLY", "own")
        with_comment = api_handle.comment("Trailing note.")

        assert [
            line
            for line in with_env.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ] == ["ARG APP=api"]
        assert [
            line
            for line in with_global.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ] == ["ARG APP=api", "ARG WORKER_ONLY=own"]
        assert [
            line
            for line in with_comment.to_dockerfile().split("FROM", 1)[0].splitlines()
            if line.startswith("ARG ")
        ] == ["ARG LEAD=l", "ARG APP=api", "ARG WORKER_ONLY=from-worker"]
        assert "# Trailing note." in with_comment.to_dockerfile()
        assert with_comment.content_hash(client=None) == api_handle.content_hash(client=None)

    def test_handle_deduplicates_cleanly_alongside_the_original_shared_stage(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = ImageSpec.from_stage(base).run_commands("echo api").with_stage("api")
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("WORKER_ONLY", "job")
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df1 = DockerfileSpec.from_stages(api, worker, global_args=[Arg("LEAD", "l")])

        combined = ImageSpec.from_stage(base).copy_from_stage(df1.stage("api"), "/out", "/out")
        recomposed = DockerfileSpec.from_stages(base, df1.stage("api"))

        assert [stage.name for stage in combined._collect_stages()] == ["base", "api"]
        assert [stage.name for stage in recomposed.stages] == ["base", "api"]
        assert recomposed.global_args == ()
        assert "ARG " not in combined.to_dockerfile().split("FROM", 1)[0]

    def test_the_fluent_declaration_returns_a_new_dockerfile(self) -> None:
        api, _ = self._targets()
        df = DockerfileSpec.from_stages(api)

        extended = df.global_arg("LEAD", "l")

        assert df.global_args == (Arg("APP", "api"),)
        assert extended.global_args == (Arg("APP", "api"), Arg("LEAD", "l"))
        assert extended.to_dockerfile().count("ARG LEAD=l") == 1

    def test_a_conflicting_fluent_declaration_fails_without_echoing_defaults(self) -> None:
        api, _ = self._targets()
        df = DockerfileSpec.from_stages(api)

        with pytest.raises(SpecValidationError, match="Conflicting global ARG 'APP'") as exc:
            df.global_arg("APP", "other-secret")

        assert "other-secret" not in str(exc.value)

    def test_a_leading_declaration_conflicting_with_a_stage_fails_at_construction(self) -> None:
        api, _ = self._targets()

        with pytest.raises(SpecValidationError, match="Conflicting global ARG 'APP'"):
            DockerfileSpec.from_stages(api, global_args=[Arg("APP", "other")])

    def test_from_stages_rejects_a_non_sequence_and_non_arg_entries(self) -> None:
        api, _ = self._targets()

        with pytest.raises(TypeError, match="must be a sequence of Arg"):
            DockerfileSpec.from_stages(api, global_args=Arg("LEAD", "l"))  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(TypeError, match="must contain Arg entries"):
            DockerfileSpec.from_stages(api, global_args=["LEAD"])  # type: ignore[list-item]  # runtime type boundary
