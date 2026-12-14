from __future__ import annotations

from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import cast

import pytest

import containerspec
from containerspec import (
    DEFAULT_UV_PIN,
    ImageSpec,
    SecretMount,
    SpecValidationError,
    UvPin,
    parse_dockerfile_pins,
)

_PUBLIC_EXPORTS = frozenset(
    {
        "SPEC_LABEL",
        "DEFAULT_UV_PIN",
        "UvPin",
        "SpecValidationError",
        "ImageSpec",
        "Layer",
        "AddPython",
        "AptInstall",
        "ApkInstall",
        "Arg",
        "UvPipInstall",
        "UvSync",
        "PipInstall",
        "Env",
        "RunCommands",
        "RunScript",
        "Workdir",
        "Chown",
        "User",
        "SwitchUser",
        "SystemUpdate",
        "Entrypoint",
        "Expose",
        "Cmd",
        "Volume",
        "Healthcheck",
        "Label",
        "Copy",
        "CopyFromImage",
        "CopyFromStage",
        "BuiltImage",
        "BindMount",
        "CacheMount",
        "FirecrackerRootfs",
        "OciArtifact",
        "BuildTarget",
        "AtomicCacheTarget",
        "DockerTarget",
        "DockerfileSpec",
        "FirecrackerRootfsTarget",
        "OciTarget",
        "PushedImage",
        "RegistryTarget",
        "BuildBackend",
        "BuildKitBackend",
        "BuildahBackend",
        "DockerBackend",
        "BuildError",
        "MissingToolError",
        "load_dockerignore",
        "load_dockerfile_pins",
        "match_dockerfile_pin",
        "parse_dockerfile_pins",
        "AurInstall",
        "BrewInstall",
        "CargoInstall",
        "DnfInstall",
        "GemInstall",
        "GoInstall",
        "NpmInstall",
        "NvmInstall",
        "PacmanInstall",
        "PnpmInstall",
        "PnpmInstallLockfile",
        "PnpmSetup",
        "RustInstall",
        "SecretMount",
        "Shell",
        "StageSpec",
        "Stopsignal",
        "UvxInstall",
        "YarnInstall",
        "ZypperInstall",
    }
)


def _conflicting_stage_names() -> None:
    first = ImageSpec.from_registry("base", pin_digest=False).with_stage("builder")
    second = (
        ImageSpec.from_registry("base", pin_digest=False).apt_install("git").with_stage("builder")
    )
    ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
        first, "/first", "/first"
    ).copy_from_stage(second, "/second", "/second")


class TestPublicApi:
    def test_to_dockerfile_no_docker(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        df = spec.to_dockerfile()
        assert isinstance(df, str)
        assert "FROM base" in df

    def test_content_hash_no_docker(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        h = spec.content_hash(client=None)
        assert isinstance(h, str)
        assert len(h) == 64

    def test_tag_no_docker(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        tag = spec.tag("warden/vllm", client=None)
        assert tag.startswith("warden/vllm:sha-")
        assert len(tag.split("sha-")[1]) == 16

    def test_repr_exact_format(self) -> None:
        spec = ImageSpec.from_registry("base").add_python("3.12").uv_pip_install("vllm")
        assert repr(spec) == "ImageSpec(base='base', layers=2)"

    def test_exports_are_exactly_the_documented_public_surface(self) -> None:
        assert len(containerspec.__all__) == len(_PUBLIC_EXPORTS)
        assert set(containerspec.__all__) == _PUBLIC_EXPORTS
        for name in sorted(_PUBLIC_EXPORTS):
            assert hasattr(containerspec, name), f"Missing export: {name}"

    def test_no_validator_helpers_leak_into_the_public_api(self) -> None:
        assert [name for name in containerspec.__all__ if name.startswith("validate_")] == []

    def test_multi_tag_helpers_stay_internal(self) -> None:
        for name in ("validate_tagged_image_refs", "extra_tag_log_fields"):
            assert name not in containerspec.__all__
            assert not hasattr(containerspec, name)

    def test_expandable_path_validator_stays_internal(self) -> None:
        assert not hasattr(containerspec, "validate_expandable_path")

    def test_global_arg_surface_extends_the_existing_types_without_new_exports(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).global_arg("APP", "1")

        assert spec.global_args == (containerspec.Arg("APP", "1"),)

        df = containerspec.DockerfileSpec.from_stages(
            spec.with_stage("app"), global_args=[containerspec.Arg("LEAD", "l")]
        )

        assert [arg.name for arg in df.global_args] == ["LEAD", "APP"]
        for name in ("validate_global_args", "collect_global_args", "render_global_arg"):
            assert name not in containerspec.__all__
            assert not hasattr(containerspec, name)

    def test_comment_surface_extends_the_existing_types_without_new_exports(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False, comment="Stage rationale.")

        assert spec.comment("Step rationale.").to_dockerfile().count("# Step rationale.") == 1
        assert spec.with_stage("app").spec.to_dockerfile().count("# Stage rationale.") == 1
        rendered = containerspec.DockerfileSpec.from_stages(
            spec.with_stage("app", comment="Overridden rationale.")
        ).to_dockerfile()
        assert rendered.count("# Overridden rationale.") == 1
        assert "Comment" not in containerspec.__all__
        assert not hasattr(containerspec, "validate_comment")

    def test_user_switch_spelling_stays_internal(self) -> None:
        assert "UserSwitch" not in containerspec.__all__
        assert not hasattr(containerspec, "UserSwitch")

    def test_exports_the_spec_label_and_validation_error_contracts(self) -> None:
        assert containerspec.SPEC_LABEL == "containerspec.image_spec"
        assert issubclass(SpecValidationError, ValueError)

    def test_caller_facing_validation_raises_the_spec_validation_error(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(SpecValidationError, match="label namespace is reserved"):
            spec.label({"containerspec.runtime": "x"})
        with pytest.raises(SpecValidationError, match="non-empty base image reference"):
            ImageSpec.from_registry("   ")
        with pytest.raises(SpecValidationError, match="requires BuildKit"):
            spec.run_commands("echo hi", mounts=[SecretMount("token")]).to_dockerfile(
                buildkit=False
            )

    @pytest.mark.parametrize(
        "boundary",
        [
            pytest.param(lambda: containerspec.CacheMount("/"), id="mount"),
            pytest.param(
                lambda: ImageSpec.from_registry("base", context_dir=" "), id="context-dir"
            ),
            pytest.param(
                lambda: containerspec.match_dockerfile_pin({}, "python", r"3\.14\.\d+-slim"),
                id="dockerfile-pin-match",
            ),
            pytest.param(
                lambda: containerspec.load_dockerignore("unused", subdir=".."),
                id="dockerignore-subdir",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("base")
                    .copy("src", "/src", content_hash="x", chmod="755")
                    .to_dockerfile(buildkit=False)
                ),
                id="chmod-without-buildkit",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("base")
                    .switch_user("nobody")
                    .run_commands("true", mounts=[SecretMount("token")])
                    .to_dockerfile()
                ),
                id="unreadable-secret-for-unknown-user",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").pip_install(
                    "pkg @ https://user:pw@example.test/pkg.whl"
                ),
                id="python-requirement",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").apt_install(
                    "https://user:pw@example.test/pkg.deb"
                ),
                id="package-url-credentials",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").pip_install(
                    "pkg", index_url="https://user:pw@example.test/simple"
                ),
                id="python-index-url",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").pip_install(
                    "pkg", find_links="https://user:pw@example.test/wheels"
                ),
                id="python-find-links",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").pnpm_install("pkg", pnpm_version="latest"),
                id="npm-version",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("node:22-slim").pnpm_setup("9.x"),
                id="pnpm-setup-version",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("node:22-slim")
                    .user(uid=1000, gid=1000, name="app", create_home=False)
                    .pnpm_setup()
                    .to_dockerfile()
                ),
                id="pnpm-setup-unresolvable-home",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("node:22-slim")
                    .pnpm_install_lockfile(mounts=[SecretMount("token")])
                    .to_dockerfile(buildkit=False)
                ),
                id="pnpm-lockfile-portable-secret",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").yarn_install("pkg", yarn_version="2.4.3"),
                id="yarn-classic",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").content_hash(
                    resolved_digests={"base": "sha256:no"}
                ),
                id="digest",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").uv_sync(group="dev", only_group="docs"),
                id="uv-sync-group-conflict",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").uv_sync(group="dev group"),
                id="uv-sync-group-name",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").uv_sync(package="member a"),
                id="uv-sync-package-name",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").uv_sync(
                    package="member-a", all_packages=True
                ),
                id="uv-sync-package-and-all-packages",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("base")
                    .uv_sync(mounts=[SecretMount("token")])
                    .to_dockerfile(buildkit=False)
                ),
                id="uv-sync-portable-secret",
            ),
            pytest.param(lambda: containerspec.DockerTarget("app:latest"), id="target"),
            pytest.param(
                lambda: containerspec.DockerTarget("app", tag="not a tag"),
                id="target-tag",
            ),
            pytest.param(
                lambda: containerspec.DockerTarget(
                    "app",
                    attach_spec_label=1,  # type: ignore[arg-type]  # runtime type boundary
                ),
                id="target-attach-spec-label",
            ),
            pytest.param(
                lambda: containerspec.DockerTarget("app", extra_tags=["not a tag"]),
                id="target-extra-tags",
            ),
            pytest.param(
                lambda: containerspec.RegistryTarget("app", extra_tags=["not a tag"]),
                id="registry-target-extra-tags",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").stopsignal("SIGSIGTERM"),
                id="stopsignal",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").shell(["sh", "a\nb"]),
                id="shell",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base").run_script("  \n"),
                id="run-script-blank",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=False).to_dockerfile(
                    header="  "
                ),
                id="dockerfile-header-blank",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=False).to_dockerfile(
                    header="syntax=docker/dockerfile:1.7"
                ),
                id="dockerfile-header-directive",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=False).to_dockerfile(
                    comments="no"  # type: ignore[arg-type]  # runtime type boundary
                ),
                id="dockerfile-comments",
            ),
            pytest.param(
                lambda: (
                    ImageSpec.from_registry("base")
                    .run_script("#!/bin/sh\necho hi\n")
                    .to_dockerfile(buildkit=False)
                ),
                id="run-script-portable-shebang",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=1),  # type: ignore[arg-type]  # runtime type boundary
                id="option",
            ),
            pytest.param(lambda: ImageSpec.from_registry("base").workdir("bad path"), id="path"),
            pytest.param(_conflicting_stage_names, id="stage-graph"),
        ],
    )
    def test_validation_boundaries_share_the_public_error_type(
        self, boundary: Callable[[], object]
    ) -> None:
        with pytest.raises(SpecValidationError):
            boundary()

    async def test_secret_mount_build_rejection_uses_the_public_error_type(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "true", mounts=[SecretMount("token")]
        )

        with pytest.raises(SpecValidationError, match="does not forward build secrets"):
            await spec.build("app", client=object(), backend=containerspec.BuildKitBackend())

    async def test_conflicting_docker_clients_use_the_public_error_type(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(SpecValidationError, match="Conflicting Docker clients"):
            await spec.build(
                "app",
                client=object(),
                backend=containerspec.DockerBackend(client=object()),
            )


class TestBuiltInUvPin:
    def test_matches_buildkit_add_python_rendering(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).add_python("3.12")

        dockerfile = spec.to_dockerfile(buildkit=True)

        assert f"COPY --from={DEFAULT_UV_PIN.pinned_image} /uv /uvx /bin/" in dockerfile
        assert (
            parse_dockerfile_pins(dockerfile)[DEFAULT_UV_PIN.image_ref]
            == DEFAULT_UV_PIN.image_digest
        )

    def test_matches_portable_add_python_rendering(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).add_python("3.12")

        dockerfile = spec.to_dockerfile(buildkit=False)

        assert (
            f"https://github.com/astral-sh/uv/releases/download/{DEFAULT_UV_PIN.version}"
            f"/uv-${{target}}.tar.gz"
        ) in dockerfile
        required_targets = {
            "x86_64-unknown-linux-gnu",
            "aarch64-unknown-linux-gnu",
            "x86_64-unknown-linux-musl",
            "aarch64-unknown-linux-musl",
        }
        assert required_targets <= DEFAULT_UV_PIN.tarball_sha256.keys()
        for target, checksum in DEFAULT_UV_PIN.tarball_sha256.items():
            assert f'{target}) sha="{checksum}"' in dockerfile

    def test_compatibility_aliases_match_builtin_metadata(self) -> None:
        from containerspec import layers, renderers

        expected_ref = f"ghcr.io/astral-sh/uv:{DEFAULT_UV_PIN.version}"
        assert layers.uv_image_ref(DEFAULT_UV_PIN.version) == expected_ref
        assert DEFAULT_UV_PIN.image_ref == expected_ref
        assert DEFAULT_UV_PIN.version == renderers.UV_VERSION
        assert DEFAULT_UV_PIN.image_digest == renderers.UV_IMAGE_DIGEST
        assert DEFAULT_UV_PIN.tarball_sha256 == renderers.UV_SHA256
        assert DEFAULT_UV_PIN.pinned_image == renderers.UV_IMAGE

    def test_parses_a_valid_uv_pin_document(self) -> None:
        from containerspec._uv_pins import _parse_uv_pin_document

        pin = _parse_uv_pin_document(
            {
                "version": "1.2.3",
                "image_digest": "sha256:" + "a" * 64,
                "tarball_sha256": {"x86_64-unknown-linux-gnu": "b" * 64},
            }
        )

        assert pin == UvPin(
            version="1.2.3",
            image_digest="sha256:" + "a" * 64,
            tarball_sha256={"x86_64-unknown-linux-gnu": "b" * 64},
        )
        assert pin.image_ref == "ghcr.io/astral-sh/uv:1.2.3"
        assert pin.pinned_image == f"ghcr.io/astral-sh/uv:1.2.3@sha256:{'a' * 64}"

    @pytest.mark.parametrize(
        ("document", "expected_field"),
        [
            pytest.param(["not", "an", "object"], "document", id="non-object-document"),
            pytest.param(None, "document", id="null-document"),
            pytest.param({1: "value"}, "document", id="non-string-document-key"),
            pytest.param(
                {
                    "image_digest": "sha256:" + "0" * 64,
                    "tarball_sha256": {"x86_64-unknown-linux-gnu": "0" * 64},
                },
                "version",
                id="missing-version",
            ),
            pytest.param(
                {
                    "version": 123,
                    "image_digest": "sha256:" + "0" * 64,
                    "tarball_sha256": {"x86_64-unknown-linux-gnu": "0" * 64},
                },
                "version",
                id="non-string-version",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "tarball_sha256": {"x86_64-unknown-linux-gnu": "0" * 64},
                },
                "image_digest",
                id="missing-image-digest",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "image_digest": ["sha256:" + "0" * 64],
                    "tarball_sha256": {"x86_64-unknown-linux-gnu": "0" * 64},
                },
                "image_digest",
                id="non-string-image-digest",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "image_digest": "sha256:" + "0" * 64,
                },
                "tarball_sha256",
                id="missing-tarball-sha256",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "image_digest": "sha256:" + "0" * 64,
                    "tarball_sha256": ["0" * 64],
                },
                "tarball_sha256",
                id="non-object-tarball-sha256",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "image_digest": "sha256:" + "0" * 64,
                    "tarball_sha256": {1: "0" * 64},
                },
                "tarball_sha256",
                id="non-string-tarball-sha256-key",
            ),
            pytest.param(
                {
                    "version": "0.0.0",
                    "image_digest": "sha256:" + "0" * 64,
                    "tarball_sha256": {"x86_64-unknown-linux-gnu": 123},
                },
                r"tarball_sha256\['x86_64-unknown-linux-gnu'\]",
                id="non-string-tarball-sha256-value",
            ),
        ],
    )
    def test_rejects_malformed_uv_pin_documents_naming_the_offending_field(
        self, document: object, expected_field: str
    ) -> None:
        from containerspec._uv_pins import _parse_uv_pin_document

        with pytest.raises(ValueError, match=expected_field):
            _parse_uv_pin_document(document)

    def test_constructor_requires_keyword_arguments(self) -> None:
        with pytest.raises(TypeError):
            UvPin(
                "0.0.0",  # pyright: ignore[reportCallIssue]  # keyword-only contract under test
                "sha256:" + "0" * 64,
                {"x86_64-unknown-linux-gnu": "0" * 64},
            )

    def test_is_frozen_and_its_checksum_mapping_is_read_only(self) -> None:
        pin = UvPin(
            version="0.0.0",
            image_digest="sha256:" + "0" * 64,
            tarball_sha256={"x86_64-unknown-linux-gnu": "0" * 64},
        )

        with pytest.raises(FrozenInstanceError):
            pin.version = "0.0.1"  # pyright: ignore[reportAttributeAccessIssue]  # frozen contract under test
        with pytest.raises(TypeError):
            cast(dict[str, str], pin.tarball_sha256)["x86_64-unknown-linux-gnu"] = "1" * 64

    def test_freezes_a_copy_of_the_caller_checksum_mapping(self) -> None:
        checksums = {"x86_64-unknown-linux-gnu": "0" * 64}

        pin = UvPin(version="0.0.0", image_digest="sha256:" + "0" * 64, tarball_sha256=checksums)
        checksums["x86_64-unknown-linux-gnu"] = "1" * 64

        assert pin.tarball_sha256["x86_64-unknown-linux-gnu"] == "0" * 64

    def test_equality_and_hash_ignore_checksum_insertion_order(self) -> None:
        first = UvPin(
            version="0.0.0",
            image_digest="sha256:" + "0" * 64,
            tarball_sha256={
                "x86_64-unknown-linux-gnu": "0" * 64,
                "aarch64-unknown-linux-gnu": "1" * 64,
            },
        )
        second = UvPin(
            version="0.0.0",
            image_digest="sha256:" + "0" * 64,
            tarball_sha256={
                "aarch64-unknown-linux-gnu": "1" * 64,
                "x86_64-unknown-linux-gnu": "0" * 64,
            },
        )

        assert first == second
        assert hash(first) == hash(second)
