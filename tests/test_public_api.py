from __future__ import annotations

import containerspec
from containerspec import ImageSpec

_PUBLIC_EXPORTS = frozenset(
    {
        "ImageSpec",
        "Layer",
        "AddPython",
        "AptInstall",
        "ApkInstall",
        "Arg",
        "UvPipInstall",
        "PipInstall",
        "Env",
        "RunCommands",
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
        "CacheMount",
        "FirecrackerRootfs",
        "OciArtifact",
        "BuildTarget",
        "AtomicCacheTarget",
        "DockerTarget",
        "FirecrackerRootfsTarget",
        "OciTarget",
        "BuildBackend",
        "BuildKitBackend",
        "BuildahBackend",
        "DockerBackend",
        "BuildError",
        "MissingToolError",
        "load_dockerignore",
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
        "RustInstall",
        "SecretMount",
        "StageSpec",
        "UvxInstall",
        "YarnInstall",
        "ZypperInstall",
    }
)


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
