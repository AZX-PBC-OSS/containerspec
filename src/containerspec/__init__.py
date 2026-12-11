"""ContainerSpec — fluent, content-hashed image builder for Docker, Firecracker, and OCI.

Mirrors Modal's Image API surface but targets any Docker daemon, BuildKit instance,
or Buildah (daemonless) for producing Docker images, Firecracker rootfs ext4 images,
and OCI tarballs. Every method returns a new frozen ``ImageSpec``.

Convenience methods (``nvm_install``, ``npm_install``, ``brew_install``, ``rust_install``,
``cargo_install``, ``uvx_install``) generate the correct bootstrap + install + PATH setup.
For custom tooling, use ``run_commands()`` directly.

``docker`` is imported lazily during ``build()`` — ``to_dockerfile()``,
``content_hash()``, and ``tag()`` work without Docker installed.
"""

from __future__ import annotations

from containerspec._staging import load_dockerignore
from containerspec.backends import (
    BuildahBackend,
    BuildBackend,
    BuildError,
    BuildKitBackend,
    DockerBackend,
)
from containerspec.layers import (
    AddPython,
    ApkInstall,
    AptInstall,
    Arg,
    AurInstall,
    BrewInstall,
    CargoInstall,
    Chown,
    Cmd,
    Copy,
    CopyFromImage,
    CopyFromStage,
    DnfInstall,
    Entrypoint,
    Env,
    Expose,
    GemInstall,
    GoInstall,
    Healthcheck,
    Label,
    Layer,
    NpmInstall,
    NvmInstall,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    RunCommands,
    RustInstall,
    SwitchUser,
    SystemUpdate,
    User,
    UvPipInstall,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
)
from containerspec.rootfs import MissingToolError
from containerspec.spec import ImageSpec, StageSpec
from containerspec.targets import (
    AtomicCacheTarget,
    BuildTarget,
    BuiltImage,
    DockerTarget,
    FirecrackerRootfs,
    FirecrackerRootfsTarget,
    OciArtifact,
    OciTarget,
)

__all__ = [
    "AddPython",
    "ApkInstall",
    "AptInstall",
    "Arg",
    "AtomicCacheTarget",
    "AurInstall",
    "BrewInstall",
    "BuildBackend",
    "BuildError",
    "BuildKitBackend",
    "BuildTarget",
    "BuildahBackend",
    "BuiltImage",
    "CargoInstall",
    "Chown",
    "Cmd",
    "Copy",
    "CopyFromImage",
    "CopyFromStage",
    "DnfInstall",
    "DockerBackend",
    "DockerTarget",
    "Entrypoint",
    "Env",
    "Expose",
    "FirecrackerRootfs",
    "FirecrackerRootfsTarget",
    "GemInstall",
    "GoInstall",
    "Healthcheck",
    "ImageSpec",
    "Label",
    "Layer",
    "MissingToolError",
    "NpmInstall",
    "NvmInstall",
    "OciArtifact",
    "OciTarget",
    "PacmanInstall",
    "PipInstall",
    "PnpmInstall",
    "RunCommands",
    "RustInstall",
    "StageSpec",
    "SwitchUser",
    "SystemUpdate",
    "User",
    "UvPipInstall",
    "UvxInstall",
    "Volume",
    "Workdir",
    "YarnInstall",
    "ZypperInstall",
    "load_dockerignore",
]

__version__ = "0.5.1"  # x-release-please-version
