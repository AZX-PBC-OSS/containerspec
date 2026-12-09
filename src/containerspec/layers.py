"""Frozen layer dataclasses, closed ``AnyLayer`` union, and canonical payload serialization."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, assert_never

from containerspec._staging import canonical_copy_src
from containerspec.validation import validate_int, validate_label_mapping, validate_uv_pin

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

    def __post_init__(self) -> None:
        uv_version, uv_digest = validate_uv_pin(self.uv_version, self.uv_digest)
        object.__setattr__(self, "uv_version", uv_version)
        object.__setattr__(self, "uv_digest", uv_digest)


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
class Label(Layer):
    labels: Mapping[str, str]

    def __post_init__(self) -> None:
        sorted_labels = validate_label_mapping(self.labels)
        object.__setattr__(self, "labels", frozen_mapping(sorted_labels))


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

    def __post_init__(self) -> None:
        if (self.uid is None) != (self.gid is None):
            raise ValueError(
                f'chown("{self.path}"): uid and gid must both be specified or both omitted'
            )
        if self.uid is not None:
            validate_int(self.uid, field="chown uid", min_value=0)
        if self.gid is not None:
            validate_int(self.gid, field="chown gid", min_value=0)


@dataclass(frozen=True)
class User(Layer):
    uid: int
    gid: int
    name: str
    alpine: bool = False

    def __post_init__(self) -> None:
        validate_int(self.uid, field="user uid", min_value=0)
        validate_int(self.gid, field="user gid", min_value=0)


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

    def __post_init__(self) -> None:
        if not self.ports:
            raise ValueError("expose requires at least one port")
        for port in self.ports:
            validate_int(port, field="expose port", min_value=1, max_value=65535)


@dataclass(frozen=True)
class Cmd(Layer):
    commands: tuple[str, ...] | None


@dataclass(frozen=True)
class Volume(Layer):
    paths: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.paths:
            raise ValueError("volume requires at least one path")


@dataclass(frozen=True)
class Healthcheck(Layer):
    cmd: str | tuple[str, ...] | None
    interval: str | None = None
    timeout: str | None = None
    start_period: str | None = None
    start_interval: str | None = None
    retries: int | None = None

    def __post_init__(self) -> None:
        if self.cmd is None:
            if any(
                opt is not None
                for opt in (
                    self.interval,
                    self.timeout,
                    self.start_period,
                    self.start_interval,
                    self.retries,
                )
            ):
                raise ValueError("healthcheck(None) does not accept timing/retry options")
            return
        if isinstance(self.cmd, str):
            if not self.cmd or not self.cmd.strip():
                raise ValueError("healthcheck command cannot be empty")
        elif not self.cmd:
            raise ValueError("healthcheck command sequence cannot be empty")
        if self.retries is not None:
            validate_int(self.retries, field="healthcheck retries", min_value=1)


@dataclass(frozen=True)
class Copy(Layer):
    src: str | tuple[str, ...]
    dest: str
    content_hash: str = ""
    chown: str | None = None
    ignore: tuple[str, ...] = ()
    # ``auto_hashed`` and ``src_is_dir`` affect ``canonical_src``, so they must
    # participate in equality (stage deduplication uses spec equality to detect
    # name conflicts). ``src_hashes`` is staging-only per-source digest metadata.
    auto_hashed: bool = field(default=False, repr=False)
    # Directory kind per source, recorded by construction-time hashing. Empty for
    # sources given an explicit ``content_hash=``, which are never statted.
    src_is_dir: tuple[bool, ...] = field(default=(), repr=False)
    # Per-source sha256 hex digests, recorded by construction-time hashing so
    # staging addresses each source by content without extra I/O. Empty for
    # explicit-hash layers.
    src_hashes: tuple[str, ...] = field(default=(), repr=False)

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


type AnyLayer = (
    AddPython
    | AptInstall
    | ApkInstall
    | DnfInstall
    | PacmanInstall
    | ZypperInstall
    | AurInstall
    | UvPipInstall
    | PipInstall
    | Env
    | Arg
    | Label
    | RunCommands
    | Workdir
    | Chown
    | User
    | SwitchUser
    | Entrypoint
    | Expose
    | Cmd
    | Volume
    | Healthcheck
    | Copy
    | NvmInstall
    | NpmInstall
    | PnpmInstall
    | BrewInstall
    | RustInstall
    | CargoInstall
    | UvxInstall
    | YarnInstall
    | GemInstall
    | GoInstall
    | CopyFromStage
    | CopyFromImage
)


def frozen_mapping(vars: Mapping[str, str]) -> Mapping[str, str]:
    """Wrap a dict in MappingProxyType for immutability."""
    return MappingProxyType(dict(vars))


def layer_payload(
    layer: AnyLayer,
    *,
    resolved_digests: Mapping[str, str] | None = None,
    pin_digest: bool = False,
) -> dict[str, Any]:
    """Serialize a layer to its semantic canonical dict for hashing.

    Renderer-derived output (constants, distro profiles, cache mounts, and
    expanded directives) is captured systematically by the top-level
    ``render_sha256`` field added in ``ImageSpec._build_canonical_payload``.
    """
    match layer:
        case AddPython():
            add_python_payload: dict[str, Any] = {"type": "add_python", "version": layer.version}
            if layer.uv_version is not None:
                add_python_payload["uv_version"] = layer.uv_version
                uv_digest = layer.uv_digest
                if uv_digest is None and pin_digest and resolved_digests is not None:
                    uv_digest = resolved_digests.get(uv_image_ref(layer.uv_version))
                if uv_digest is not None:
                    # One key for either digest source: an explicit pin and its
                    # registry-resolved equivalent render the same image reference,
                    # so they must share a cache key.
                    add_python_payload["uv_digest"] = uv_digest
            return add_python_payload
        case AptInstall():
            return {"type": "apt_install", "packages": list(layer.packages)}
        case ApkInstall():
            return {"type": "apk_install", "packages": list(layer.packages)}
        case DnfInstall():
            return {"type": "dnf_install", "packages": list(layer.packages)}
        case PacmanInstall():
            return {"type": "pacman_install", "packages": list(layer.packages)}
        case ZypperInstall():
            return {"type": "zypper_install", "packages": list(layer.packages)}
        case AurInstall():
            return {"type": "aur_install", "packages": list(layer.packages)}
        case UvPipInstall():
            return {"type": "uv_pip_install", "packages": list(layer.packages)}
        case PipInstall():
            return {"type": "pip_install", "packages": list(layer.packages)}
        case Env():
            payload: dict[str, Any] = {"type": "env", "vars": dict(layer.vars)}
            if layer.expand:
                payload["expand"] = True
            elif any("$" in v for v in layer.vars.values()):
                payload["expand"] = False
            return payload
        case Arg():
            arg_payload: dict[str, Any] = {"type": "arg", "name": layer.name}
            if layer.default is not None:
                arg_payload["default"] = layer.default
                if layer.expand:
                    arg_payload["expand"] = True
                elif "$" in layer.default:
                    arg_payload["expand"] = False
            return arg_payload
        case Label():
            return {"type": "label", "labels": dict(layer.labels)}
        case RunCommands():
            return {"type": "run_commands", "commands": list(layer.commands)}
        case Workdir():
            return {"type": "workdir", "path": layer.path}
        case Chown():
            return {"type": "chown", "path": layer.path, "uid": layer.uid, "gid": layer.gid}
        case User():
            return {
                "type": "user",
                "uid": layer.uid,
                "gid": layer.gid,
                "name": layer.name,
                "alpine": layer.alpine,
            }
        case SwitchUser():
            switch_payload: dict[str, Any] = {"type": "switch_user", "user": layer.user}
            if layer.home is not None:
                switch_payload["home"] = layer.home
            return switch_payload
        case Entrypoint():
            return {
                "type": "entrypoint",
                "commands": list(layer.commands) if layer.commands is not None else None,
            }
        case Expose():
            return {"type": "expose", "ports": list(layer.ports)}
        case Cmd():
            return {
                "type": "cmd",
                "commands": list(layer.commands) if layer.commands is not None else None,
            }
        case Volume():
            return {"type": "volume", "paths": list(layer.paths)}
        case Healthcheck():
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
        case Copy():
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
        case NvmInstall():
            return {"type": "nvm_install", "version": layer.version}
        case NpmInstall():
            return {"type": "npm_install", "packages": list(layer.packages)}
        case PnpmInstall():
            return {"type": "pnpm_install", "packages": list(layer.packages)}
        case BrewInstall():
            return {"type": "brew_install", "packages": list(layer.packages)}
        case RustInstall():
            return {"type": "rust_install"}
        case CargoInstall():
            return {"type": "cargo_install", "packages": list(layer.packages)}
        case UvxInstall():
            return {"type": "uvx_install", "packages": list(layer.packages)}
        case YarnInstall():
            return {"type": "yarn_install", "packages": list(layer.packages)}
        case GemInstall():
            return {"type": "gem_install", "packages": list(layer.packages)}
        case GoInstall():
            return {"type": "go_install", "packages": list(layer.packages)}
        case CopyFromStage():
            stage_copy_payload: dict[str, Any] = {
                "type": "copy_from_stage",
                "stage_name": layer.stage_name,
                "src": layer.src if isinstance(layer.src, str) else list(layer.src),
                "dest": layer.dest,
            }
            if layer.chown is not None:
                stage_copy_payload["chown"] = layer.chown
            return stage_copy_payload
        case CopyFromImage():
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
        case _:
            assert_never(layer)
