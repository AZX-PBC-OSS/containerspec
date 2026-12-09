"""Layer types for ImageSpec — frozen dataclasses, discriminated union."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from containerspec._staging import canonical_copy_src
from containerspec.validation import validate_uv_pin

# Registry image that provides the uv/uvx binaries; a custom ``uv_version``
# renders ``<repository>:<version>`` so the reference format lives in one place.
_UV_IMAGE_REPOSITORY = "ghcr.io/astral-sh/uv"


def uv_image_ref(version: str) -> str:
    """Return the tag-only OCI reference for a uv release version."""
    return f"{_UV_IMAGE_REPOSITORY}:{version}"


@dataclass(frozen=True)
class Layer:
    """Base type for all image layers."""


@dataclass(frozen=True)
class AddPython(Layer):
    version: str
    uv_version: str | None = None
    uv_digest: str | None = None


@dataclass(frozen=True)
class AptInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class ApkInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class DnfInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class PacmanInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class ZypperInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class AurInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class UvPipInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class PipInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class Env(Layer):
    vars: Mapping[str, str]
    expand: bool = False


@dataclass(frozen=True)
class Arg(Layer):
    name: str
    default: str | None = None
    expand: bool = False


@dataclass(frozen=True)
class RunCommands(Layer):
    commands: tuple[str, ...]


@dataclass(frozen=True)
class Workdir(Layer):
    path: str


@dataclass(frozen=True)
class Chown(Layer):
    path: str
    uid: int | None = None
    gid: int | None = None


@dataclass(frozen=True)
class User(Layer):
    uid: int
    gid: int
    name: str
    alpine: bool = False


@dataclass(frozen=True)
class SwitchUser(Layer):
    user: str
    home: str | None = None


@dataclass(frozen=True)
class Entrypoint(Layer):
    commands: tuple[str, ...] | None


@dataclass(frozen=True)
class Expose(Layer):
    ports: tuple[int, ...]


@dataclass(frozen=True)
class Cmd(Layer):
    commands: tuple[str, ...] | None


@dataclass(frozen=True)
class Volume(Layer):
    paths: tuple[str, ...]


@dataclass(frozen=True)
class Healthcheck(Layer):
    cmd: str | tuple[str, ...] | None
    interval: str | None = None
    timeout: str | None = None
    start_period: str | None = None
    start_interval: str | None = None
    retries: int | None = None


@dataclass(frozen=True)
class Copy(Layer):
    src: str | tuple[str, ...]
    dest: str
    content_hash: str = ""
    chown: str | None = None
    ignore: tuple[str, ...] = ()
    # Both metadata fields affect canonical_src, so they must participate in
    # equality: stage deduplication uses spec equality to detect name conflicts.
    auto_hashed: bool = field(default=False, repr=False)
    # Directory kind per source, recorded by construction-time hashing. Empty for
    # sources given an explicit ``content_hash=``, which are never statted.
    src_is_dir: tuple[bool, ...] = field(default=(), repr=False)

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src

    @property
    def canonical_src(self) -> str | tuple[str, ...]:
        """Sources with host parent directories removed, for hashing and rendering.

        An explicit ``content_hash=`` source is never statted, so it canonicalises
        as a file: glob patterns stay verbatim and literal paths reduce to their
        basename.
        """
        is_dir_flags = self.src_is_dir or (False,) * len(self.src_paths)
        names = tuple(
            canonical_copy_src(path, is_dir=is_dir, is_glob=not self.auto_hashed)
            for path, is_dir in zip(self.src_paths, is_dir_flags, strict=True)
        )
        return names[0] if isinstance(self.src, str) else names


@dataclass(frozen=True)
class NvmInstall(Layer):
    version: str


@dataclass(frozen=True)
class NpmInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class PnpmInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class BrewInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class RustInstall(Layer):
    pass


@dataclass(frozen=True)
class CargoInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class UvxInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class YarnInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class GemInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class GoInstall(Layer):
    packages: tuple[str, ...]


@dataclass(frozen=True)
class CopyFromStage(Layer):
    stage_name: str
    src: str | tuple[str, ...]
    dest: str
    chown: str | None = None

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src


@dataclass(frozen=True)
class CopyFromImage(Layer):
    image: str
    src: str | tuple[str, ...]
    dest: str
    chown: str | None = None

    @property
    def src_paths(self) -> tuple[str, ...]:
        return (self.src,) if isinstance(self.src, str) else self.src


def frozen_mapping(vars: Mapping[str, str]) -> Mapping[str, str]:
    """Wrap a dict in MappingProxyType for immutability."""
    return MappingProxyType(dict(vars))


def layer_payload(
    layer: Layer,
    *,
    resolved_digests: Mapping[str, str] | None = None,
    pin_digest: bool = False,
) -> dict[str, Any]:
    """Serialize a layer to its semantic canonical dict for hashing.

    Renderer-derived output (constants, distro profiles, cache mounts, and
    expanded directives) is captured systematically by the top-level
    ``render_sha256`` field added in ``ImageSpec._build_canonical_payload``.
    """
    if isinstance(layer, AddPython):
        add_python_payload: dict[str, Any] = {"type": "add_python", "version": layer.version}
        uv_version, uv_digest = validate_uv_pin(layer.uv_version, layer.uv_digest)
        if uv_version is not None:
            add_python_payload["uv_version"] = uv_version
            if uv_digest is None and pin_digest and resolved_digests is not None:
                uv_digest = resolved_digests.get(uv_image_ref(uv_version))
            if uv_digest is not None:
                # One key for either digest source: an explicit pin and its
                # registry-resolved equivalent render the same image reference,
                # so they must share a cache key.
                add_python_payload["uv_digest"] = uv_digest
        return add_python_payload
    if isinstance(layer, AptInstall):
        return {"type": "apt_install", "packages": list(layer.packages)}
    if isinstance(layer, ApkInstall):
        return {"type": "apk_install", "packages": list(layer.packages)}
    if isinstance(layer, DnfInstall):
        return {"type": "dnf_install", "packages": list(layer.packages)}
    if isinstance(layer, PacmanInstall):
        return {"type": "pacman_install", "packages": list(layer.packages)}
    if isinstance(layer, ZypperInstall):
        return {"type": "zypper_install", "packages": list(layer.packages)}
    if isinstance(layer, AurInstall):
        return {"type": "aur_install", "packages": list(layer.packages)}
    if isinstance(layer, UvPipInstall):
        return {"type": "uv_pip_install", "packages": list(layer.packages)}
    if isinstance(layer, PipInstall):
        return {"type": "pip_install", "packages": list(layer.packages)}
    if isinstance(layer, Env):
        payload: dict[str, Any] = {"type": "env", "vars": dict(layer.vars)}
        if layer.expand:
            payload["expand"] = True
        elif any("$" in v for v in layer.vars.values()):
            payload["expand"] = False
        return payload
    if isinstance(layer, Arg):
        arg_payload: dict[str, Any] = {"type": "arg", "name": layer.name}
        if layer.default is not None:
            arg_payload["default"] = layer.default
            if layer.expand:
                arg_payload["expand"] = True
            elif "$" in layer.default:
                arg_payload["expand"] = False
        return arg_payload
    if isinstance(layer, RunCommands):
        return {"type": "run_commands", "commands": list(layer.commands)}
    if isinstance(layer, Workdir):
        return {"type": "workdir", "path": layer.path}
    if isinstance(layer, Chown):
        return {"type": "chown", "path": layer.path, "uid": layer.uid, "gid": layer.gid}
    if isinstance(layer, User):
        return {
            "type": "user",
            "uid": layer.uid,
            "gid": layer.gid,
            "name": layer.name,
            "alpine": layer.alpine,
        }
    if isinstance(layer, SwitchUser):
        switch_payload: dict[str, Any] = {"type": "switch_user", "user": layer.user}
        if layer.home is not None:
            switch_payload["home"] = layer.home
        return switch_payload
    if isinstance(layer, Entrypoint):
        return {
            "type": "entrypoint",
            "commands": list(layer.commands) if layer.commands is not None else None,
        }
    if isinstance(layer, Expose):
        return {"type": "expose", "ports": list(layer.ports)}
    if isinstance(layer, Cmd):
        return {
            "type": "cmd",
            "commands": list(layer.commands) if layer.commands is not None else None,
        }
    if isinstance(layer, Volume):
        return {"type": "volume", "paths": list(layer.paths)}
    if isinstance(layer, Healthcheck):
        hc_payload: dict[str, Any] = {
            "type": "healthcheck",
            "cmd": list(layer.cmd) if isinstance(layer.cmd, tuple) else layer.cmd,
        }
        if layer.interval is not None:
            hc_payload["interval"] = layer.interval
        if layer.timeout is not None:
            hc_payload["timeout"] = layer.timeout
        if layer.start_period is not None:
            hc_payload["start_period"] = layer.start_period
        if layer.start_interval is not None:
            hc_payload["start_interval"] = layer.start_interval
        if layer.retries is not None:
            hc_payload["retries"] = layer.retries
        return hc_payload
    if isinstance(layer, Copy):
        canonical_src = layer.canonical_src
        copy_payload: dict[str, Any] = {
            "type": "copy",
            "src": canonical_src if isinstance(canonical_src, str) else list(canonical_src),
            "dest": layer.dest,
            "content_hash": layer.content_hash,
        }
        if layer.chown is not None:
            copy_payload["chown"] = layer.chown
        if layer.ignore:
            copy_payload["ignore"] = list(layer.ignore)
        return copy_payload
    if isinstance(layer, NvmInstall):
        return {"type": "nvm_install", "version": layer.version}
    if isinstance(layer, NpmInstall):
        return {"type": "npm_install", "packages": list(layer.packages)}
    if isinstance(layer, PnpmInstall):
        return {"type": "pnpm_install", "packages": list(layer.packages)}
    if isinstance(layer, BrewInstall):
        return {"type": "brew_install", "packages": list(layer.packages)}
    if isinstance(layer, RustInstall):
        return {"type": "rust_install"}
    if isinstance(layer, CargoInstall):
        return {"type": "cargo_install", "packages": list(layer.packages)}
    if isinstance(layer, UvxInstall):
        return {"type": "uvx_install", "packages": list(layer.packages)}
    if isinstance(layer, YarnInstall):
        return {"type": "yarn_install", "packages": list(layer.packages)}
    if isinstance(layer, GemInstall):
        return {"type": "gem_install", "packages": list(layer.packages)}
    if isinstance(layer, GoInstall):
        return {"type": "go_install", "packages": list(layer.packages)}
    if isinstance(layer, CopyFromStage):
        stage_copy_payload: dict[str, Any] = {
            "type": "copy_from_stage",
            "stage_name": layer.stage_name,
            "src": layer.src if isinstance(layer.src, str) else list(layer.src),
            "dest": layer.dest,
        }
        if layer.chown is not None:
            stage_copy_payload["chown"] = layer.chown
        return stage_copy_payload
    if isinstance(layer, CopyFromImage):
        image_copy_payload: dict[str, Any] = {
            "type": "copy_from_image",
            "image": layer.image,
            "src": layer.src if isinstance(layer.src, str) else list(layer.src),
            "dest": layer.dest,
        }
        if (
            pin_digest
            and "@" not in layer.image
            and resolved_digests is not None
            and layer.image in resolved_digests
        ):
            image_copy_payload["image_digest"] = resolved_digests[layer.image]
        if layer.chown is not None:
            image_copy_payload["chown"] = layer.chown
        return image_copy_payload
    raise TypeError(f"Unknown layer type: {type(layer).__name__}")
