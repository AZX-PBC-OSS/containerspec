"""Dockerfile rendering with build context state tracking.

Dockerfile is a stateful, sequential format — USER, WORKDIR, ENV persist
for all subsequent layers. The RenderContext tracks this accumulated state
so each layer renders with correct paths, cache mounts, and user switches.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from containerspec.distros import distro_from_pm, get_profile, infer_distro_from_base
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
    Layer,
    NpmInstall,
    NvmInstall,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    RunCommands,
    RustInstall,
    SwitchUser,
    User,
    UvPipInstall,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    uv_image_ref,
)
from containerspec.validation import (
    escape_copy_literal,
    require_buildkit_for_uv_version,
    validate_chown,
    validate_copy_dest,
    validate_directive_value,
    validate_duration,
    validate_env_key,
    validate_fs_path,
    validate_image_ref,
    validate_int,
    validate_name,
    validate_package,
    validate_path,
    validate_user_spec,
    validate_uv_pin,
    validate_version,
)

if TYPE_CHECKING:
    from containerspec.spec import ImageSpec

NVM_VERSION = "0.40.6"


def _nvm_install_script() -> str:
    """Build the nvm installer URL dynamically from ``NVM_VERSION``."""
    return f"https://raw.githubusercontent.com/nvm-sh/nvm/v{NVM_VERSION}/install.sh"


UV_VERSION = "0.13.13"
UV_IMAGE_DIGEST = "sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af"
UV_IMAGE = f"{uv_image_ref(UV_VERSION)}@{UV_IMAGE_DIGEST}"
UV_SHA256: dict[str, str] = {
    "x86_64-unknown-linux-gnu": "f5721ccf97321af0b405ca7d615a830a332848e3dfb293bcd93e95c829ab37a9",
    "aarch64-unknown-linux-gnu": "0fde2c32458c8679c6abfd391a99a3c313527d777859ac2331aa9882bff0aa9e",
    "x86_64-unknown-linux-musl": "926d1122d4033fc7ff0d710d65430d98fdb2fad1fd527ee7fb78ad244910a271",
    "aarch64-unknown-linux-musl": "f6eab0649a3544e687ef5ecacac27130054fbbb53251f9bc97302bd10cd95fbe",
}


def _curl_installer(distro: str) -> str:
    """Return a distro's curl installer, which every distro in the generic fallback defines.

    ``DistroProfile.ensure_curl`` is optional only for BusyBox, which is rejected
    for ``add_python()`` before rendering; a ``None`` here would silently emit the
    word ``None`` into a shell command, so it fails loudly instead.
    """
    command = get_profile(distro).ensure_curl
    if command is None:
        raise ValueError(f"distro {distro!r} does not define a curl installer")
    return command


_GENERIC_ENSURE_CURL = (
    f"if command -v apt-get >/dev/null 2>&1; then {_curl_installer('debian')}; "
    f"elif command -v apk >/dev/null 2>&1; then {_curl_installer('alpine')}; "
    f"elif command -v dnf >/dev/null 2>&1; then {_curl_installer('rhel')}; "
    f"elif command -v pacman >/dev/null 2>&1; then {_curl_installer('arch')}; "
    f"elif command -v zypper >/dev/null 2>&1; then {_curl_installer('opensuse')}; "
    "else echo 'containerspec: portable add_python() requires curl, wget, python3, or a supported package manager' >&2; exit 1; fi"
)


def _uv_portable_install_cmd(dest_dir: str, *, ensure_downloader: str | None) -> str:
    """Render a POSIX ``/bin/sh`` command that downloads, verifies, and extracts uv.

    Portable mode (``buildkit=False``) uses SHA-256-verified release tarballs
    instead of ``COPY --from=<image>`` or a named ``FROM ... AS uv-bootstrap``
    stage because hosted remote builders such as Modal's
    ``Image.from_dockerfile(..., registry_secret=...)`` explicitly reject
    multi-stage Dockerfiles (``is_multi_stage_dockerfile``), so portable output
    must remain single-stage.
    """
    sha_cases = " ".join(f'{target}) sha="{digest}" ;;' for target, digest in UV_SHA256.items())
    parts: list[str] = []
    if ensure_downloader is not None:
        # Alpine ships wget and python:*-slim ships python3, so a package-manager
        # install of curl must be the last resort after probing all three.
        parts.append(
            "(command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 "
            f"|| command -v python3 >/dev/null 2>&1 || ({ensure_downloader}))"
        )
    parts.extend(
        [
            'arch="$(uname -m)"',
            'case "$arch" in x86_64|amd64) arch=x86_64 ;; aarch64|arm64) arch=aarch64 ;; '
            '*) echo "containerspec: unsupported architecture: $arch" >&2; exit 1 ;; esac',
            "if ls /lib/ld-musl-*.so.1 >/dev/null 2>&1; then libc=musl; else libc=gnu; fi",
            'target="${arch}-unknown-linux-${libc}"',
            f'case "$target" in {sha_cases} '
            '*) echo "containerspec: unsupported uv target: $target" >&2; exit 1 ;; esac',
            f'url="https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-${{target}}.tar.gz"',
            'if command -v curl >/dev/null 2>&1; then curl -LsSf "$url" -o /tmp/uv.tar.gz; '
            'elif command -v wget >/dev/null 2>&1; then wget -qO /tmp/uv.tar.gz "$url"; '
            "elif command -v python3 >/dev/null 2>&1; then "
            "python3 -c 'import urllib.request, sys; urllib.request.urlretrieve(sys.argv[1], sys.argv[2])' "
            '"$url" /tmp/uv.tar.gz; '
            "else echo 'containerspec: portable add_python() requires curl, wget, or python3' >&2; exit 1; fi",
            "printf '%s  %s\\n' \"$sha\" /tmp/uv.tar.gz | sha256sum -c -",
            f"mkdir -p {dest_dir} /tmp/uv-extract",
            "tar -xzf /tmp/uv.tar.gz -C /tmp/uv-extract",
            f"mv /tmp/uv-extract/*/uv /tmp/uv-extract/*/uvx {dest_dir}/",
            "rm -rf /tmp/uv.tar.gz /tmp/uv-extract",
        ]
    )
    return " && ".join(parts)


def _exec_run(mounts: list[str], args: list[str]) -> str:
    """Render an exec-form RUN line with optional BuildKit cache ``mounts``.

    Exec form (``RUN ["cmd", "arg"]``) bypasses the shell completely — the JSON
    array elements are passed to ``exec`` as literal strings, so no shell
    quoting is needed and version specifiers like ``httpx>=0.27.0`` are safe.
    ``mounts`` are ``--mount=type=cache,...`` flags that BuildKit parses before
    the exec array; empty mount strings are skipped so non-BuildKit rendering
    emits plain exec-form RUN instructions.
    """
    active_mounts = [m for m in mounts if m]
    return " ".join(["RUN", *active_mounts, json.dumps(args)])


def _cache_mount(
    target: str,
    ctx: RenderContext,
    *,
    sharing: str = "locked",
    root_only: bool = False,
) -> str:
    """Render a ``--mount=type=cache`` flag owned by the current build user.

    Returns an empty string when ``ctx.buildkit`` is False, or when a non-root
    named user has no known numeric uid (omitting ``uid=`` would create a
    root-owned BuildKit mount that fails with EACCES for that user).

    BuildKit cache mounts default to uid=0/gid=0 regardless of the target
    path, even when a non-root ``USER`` is active — the tool then hits
    EACCES writing into what looks like its own home directory. Passing
    ``uid``/``gid`` makes the mount's backing volume owned by the active
    user so it's actually writable.
    """
    if not ctx.buildkit:
        return ""
    if not root_only and not ctx.is_root and ctx.uid is None:
        return ""
    if root_only or ctx.is_root:
        owner = ""
    elif ctx.gid is not None:
        owner = f",uid={ctx.uid},gid={ctx.gid}"
    else:
        owner = f",uid={ctx.uid}"
    return f"--mount=type=cache,target={target},sharing={sharing}{owner}"


def _empty_known_users() -> dict[str, tuple[int, int, str]]:
    return {}


def _empty_known_uids() -> dict[int, tuple[int, int, str]]:
    return {}


@dataclass
class RenderContext:
    """Tracks accumulated Dockerfile state from preceding layers."""

    current_user: User | None = None
    switched_user: str | None = None
    switched_home: str | None = None
    # Distinguishes "root by default" from an explicit .switch_user("root"), since
    # both leave current_user/switched_user unset while ctx.uid/ctx.gid are 0.
    has_selected_user: bool = False
    cargo_home: str | None = None
    package_manager: str | None = None
    distro: str | None = None
    buildkit: bool = True
    known_users: dict[str, tuple[int, int, str]] = field(default_factory=_empty_known_users)
    known_uids: dict[int, tuple[int, int, str]] = field(default_factory=_empty_known_uids)

    @property
    def known_home(self) -> str | None:
        """Return the active user's home directory when it is statically known.

        ``None`` when a non-root user has no explicit ``home=`` and neither its name
        nor numeric uid was recorded by a preceding ``User`` layer.
        """
        if self.is_root:
            return "/root"
        if self.switched_home is not None:
            return self.switched_home
        if self.switched_user is not None:
            user_part = self.switched_user.partition(":")[0]
            if user_part.isdigit():
                uid_entry = self.known_uids.get(int(user_part))
                return uid_entry[2] if uid_entry is not None else None
            if user_part in self.known_users:
                return self.known_users[user_part][2]
            return None
        if self.current_user is not None:
            return f"/home/{self.current_user.name}"
        return "/root"

    @property
    def home(self) -> str:
        """The active user's home directory, assuming ``/home/<name>`` for named accounts."""
        resolved = self.known_home
        if resolved is not None:
            return resolved
        user_part = (self.switched_user or "").partition(":")[0]
        if user_part and not user_part.isdigit():
            return f"/home/{user_part}"
        raise ValueError(
            f"Cannot determine home directory for numeric USER {self.switched_user!r}; "
            "pass home= to switch_user() or create the user with .user() first"
        )

    @property
    def is_root(self) -> bool:
        if self.switched_user is not None:
            user_part = self.switched_user.partition(":")[0]
            return user_part in ("root", "0")
        return self.current_user is None or self.current_user.uid == 0

    @property
    def uid(self) -> int | None:
        if self.switched_user is not None:
            user_part = self.switched_user.partition(":")[0]
            if user_part == "root":
                return 0
            if user_part.isdigit():
                return int(user_part)
            if user_part in self.known_users:
                return self.known_users[user_part][0]
            return None
        return self.current_user.uid if self.current_user else 0

    @property
    def gid(self) -> int | None:
        if self.switched_user is not None:
            user_part, sep, group_part = self.switched_user.partition(":")
            if sep:
                if group_part == "root":
                    return 0
                if group_part.isdigit():
                    return int(group_part)
                if group_part in self.known_users:
                    return self.known_users[group_part][1]
                return None
            if user_part in ("root", "0"):
                return 0
            if user_part.isdigit():
                uid_entry = self.known_uids.get(int(user_part))
                return uid_entry[1] if uid_entry is not None else None
            if user_part in self.known_users:
                return self.known_users[user_part][1]
            return None
        return self.current_user.gid if self.current_user else 0

    @property
    def user_directive(self) -> str:
        """The exact argument to emit after ``USER`` when restoring the active user."""
        if self.switched_user is not None:
            return self.switched_user
        if self.current_user is not None:
            return f"{self.current_user.uid}:{self.current_user.gid}"
        return "root"

    def uv_cache(self) -> str:
        return f"{self.home}/.cache/uv"

    def pip_cache(self) -> str:
        return f"{self.home}/.cache/pip"

    def npm_cache(self) -> str:
        return f"{self.home}/.npm"

    def cargo_registry(self) -> str:
        return f"{self.cargo_home or '/opt/cargo'}/registry"

    def cargo_git(self) -> str:
        return f"{self.cargo_home or '/opt/cargo'}/git"

    def pnpm_store(self) -> str:
        return f"{self.home}/.local/share/pnpm/store"

    def update(self, layer: Layer) -> None:
        """Update context state after a layer has been rendered."""
        if isinstance(layer, User):
            user_home = f"/home/{layer.name}"
            identity = (layer.uid, layer.gid, user_home)
            self.known_users[layer.name] = identity
            self.known_uids[layer.uid] = identity
            self.current_user = layer
            self.switched_user = None
            self.switched_home = None
            self.has_selected_user = True
        elif isinstance(layer, SwitchUser):
            self.has_selected_user = True
            user_part, _, group_part = layer.user.partition(":")
            if user_part in ("root", "0") and group_part in ("", "root", "0"):
                self.current_user = None
                self.switched_user = None
                self.switched_home = None
            else:
                self.current_user = None
                self.switched_user = layer.user
                self.switched_home = layer.home
        elif isinstance(layer, RustInstall):
            self.cargo_home = "/opt/cargo" if self.is_root else f"{self.home}/.cargo"
        elif isinstance(layer, AptInstall):
            self.package_manager = "apt"
        elif isinstance(layer, ApkInstall):
            self.package_manager = "apk"
        elif isinstance(layer, DnfInstall):
            self.package_manager = "dnf"
        elif isinstance(layer, PacmanInstall | AurInstall):
            self.package_manager = "pacman"
        elif isinstance(layer, ZypperInstall):
            self.package_manager = "zypper"


_DISTRO_TO_PM = {
    "debian": "apt",
    "alpine": "apk",
    "rhel": "dnf",
    "fedora": "dnf",
    "arch": "pacman",
    "opensuse": "zypper",
}


def _root_base_image(spec: ImageSpec) -> str:
    """Walk parent stages to find the underlying registry base image reference."""
    current = spec
    while True:
        parent = next((s for s in current.stages if s.name == current.base), None)
        if parent is None:
            return current.base
        current = parent.spec


def build_render_context(
    spec: ImageSpec, *, up_to: int | None = None, buildkit: bool = True
) -> RenderContext:
    """Build accumulated RenderContext for ``spec``, inheriting from a parent stage when present."""
    parent = next((s for s in spec.stages if s.name == spec.base), None)
    if parent is not None:
        ctx = build_render_context(parent.spec, up_to=None, buildkit=buildkit)
    else:
        ctx = RenderContext(buildkit=buildkit)

    if spec.distro:
        ctx.distro = spec.distro
        if spec.distro in _DISTRO_TO_PM:
            ctx.package_manager = _DISTRO_TO_PM[spec.distro]

    layers = spec.layers if up_to is None else spec.layers[:up_to]
    for preceding in layers:
        ctx.update(preceding)
    return ctx


def render_layer(
    spec: ImageSpec,
    layer: Layer,
    index: int,
    ctx: RenderContext,
    *,
    resolved_digests: Mapping[str, str] | None = None,
    canonical_copy_sources: bool = False,
) -> list[str]:
    """Render a single layer to Dockerfile lines using the current build context.

    ``canonical_copy_sources`` renders ``COPY`` sources by their canonical,
    host-path-independent identity instead of the caller's path; only the
    canonical payload hash uses it, so ``to_dockerfile()`` keeps emitting the
    paths the caller wrote.
    """
    if isinstance(layer, AddPython):
        return _render_add_python(spec, layer, ctx, resolved_digests=resolved_digests)
    if isinstance(layer, AptInstall):
        return _render_apt_install(layer, ctx)
    if isinstance(layer, ApkInstall):
        return _render_apk_install(layer, ctx)
    if isinstance(layer, DnfInstall):
        return _render_dnf_install(layer, ctx)
    if isinstance(layer, PacmanInstall):
        return _render_pacman_install(layer)
    if isinstance(layer, AurInstall):
        return _render_aur_install(layer)
    if isinstance(layer, ZypperInstall):
        return _render_zypper_install(layer)
    if isinstance(layer, UvPipInstall):
        return _render_uv_pip_install(layer, ctx)
    if isinstance(layer, PipInstall):
        return _render_pip_install(layer, ctx)
    if isinstance(layer, Env):
        return _render_env(layer)
    if isinstance(layer, Arg):
        return _render_arg(layer)
    if isinstance(layer, RunCommands):
        return _render_run_commands(layer)
    if isinstance(layer, Workdir):
        return _render_workdir(layer)
    if isinstance(layer, Chown):
        return _render_chown(spec, layer, index, ctx)
    if isinstance(layer, User):
        return _render_user(layer, ctx)
    if isinstance(layer, SwitchUser):
        return _render_switch_user(layer)
    if isinstance(layer, Entrypoint):
        return _render_entrypoint(layer)
    if isinstance(layer, Expose):
        return _render_expose(layer)
    if isinstance(layer, Cmd):
        return _render_cmd(layer)
    if isinstance(layer, Volume):
        return _render_volume(layer)
    if isinstance(layer, Healthcheck):
        return _render_healthcheck(layer)
    if isinstance(layer, Copy):
        return _render_copy(layer, canonical_copy_sources=canonical_copy_sources)
    if isinstance(layer, CopyFromStage):
        return _render_copy_from_stage(layer)
    if isinstance(layer, CopyFromImage):
        return _render_copy_from_image(spec, layer, resolved_digests=resolved_digests)
    if isinstance(layer, NvmInstall):
        return _render_nvm_install(layer, ctx)
    if isinstance(layer, NpmInstall):
        return _render_npm_install(layer, ctx)
    if isinstance(layer, PnpmInstall):
        return _render_pnpm_install(layer, ctx)
    if isinstance(layer, BrewInstall):
        return _render_brew_install(layer, ctx)
    if isinstance(layer, RustInstall):
        return _render_rust_install(ctx)
    if isinstance(layer, CargoInstall):
        return _render_cargo_install(layer, ctx)
    if isinstance(layer, UvxInstall):
        return _render_uvx_install(layer, ctx)
    if isinstance(layer, YarnInstall):
        return _render_yarn_install(layer, ctx)
    if isinstance(layer, GemInstall):
        return _render_gem_install(layer, ctx)
    if isinstance(layer, GoInstall):
        return _render_go_install(layer, ctx)
    raise TypeError(f"Unknown layer type: {type(layer).__name__}")


def _add_python_distro(spec: ImageSpec, ctx: RenderContext) -> str | None:
    """Identify the distro whose toolchain runs uv, preferring an explicit ``distro=``.

    ``distro_from_pm("apk")`` reports Alpine, so a package-manager-derived distro
    cannot distinguish BusyBox; an explicit ``distro=`` or the root base image
    reference can.
    """
    return ctx.distro or infer_distro_from_base(_root_base_image(spec))


def _add_python_uv_image(
    uv_version: str | None,
    uv_digest: str | None,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
) -> str:
    """Return the ``COPY --from`` uv image reference for BuildKit rendering.

    The built-in release stays ``UV_IMAGE``. A custom version renders tag-only
    unless the caller pinned a digest or ``pin_digest`` resolution found one, so
    ``to_dockerfile()`` stays network-free and an explicit digest is kept even
    when ``pin_digest=False``.
    """
    if uv_version is None:
        return UV_IMAGE
    ref = uv_image_ref(uv_version)
    digest = uv_digest
    if digest is None and pin_digest and resolved_digests is not None:
        digest = resolved_digests.get(ref)
    if digest is None:
        return ref
    return validate_image_ref(f"{ref}@{digest}", field="add_python uv image")


def _render_add_python(
    spec: ImageSpec,
    layer: AddPython,
    ctx: RenderContext,
    *,
    resolved_digests: Mapping[str, str] | None = None,
) -> list[str]:
    version = validate_version(layer.version, field="add_python version")
    uv_version, uv_digest = validate_uv_pin(layer.uv_version, layer.uv_digest)
    require_buildkit_for_uv_version(uv_version, buildkit=ctx.buildkit)
    if _add_python_distro(spec, ctx) == "busybox":
        raise ValueError(
            "add_python() is not supported on BusyBox bases: uv-managed Python needs a "
            "glibc or musl loader (BusyBox lacks libdl.so.2). Use an Alpine or "
            "Debian/Ubuntu base instead."
        )
    if ctx.is_root:
        python_dir = "/opt/uv-python"
        venv_dir = "/opt/venv"
    else:
        python_dir = f"{ctx.home}/.local/share/uv/python"
        venv_dir = f"{ctx.home}/.venv"

    lines = [f'# add_python("{version}")']
    if ctx.buildkit:
        uv_image = _add_python_uv_image(
            uv_version,
            uv_digest,
            pin_digest=spec.pin_digest,
            resolved_digests=resolved_digests,
        )
        # Keep uv/uvx in /bin/ even for non-root users: COPY creates missing
        # parent directories as root, which would make {home}/.local unwritable.
        lines.append(f"COPY --from={uv_image} /uv /uvx /bin/")
    elif ctx.is_root:
        effective_distro = (
            (ctx.package_manager and distro_from_pm(ctx.package_manager))
            or ctx.distro
            or infer_distro_from_base(_root_base_image(spec))
        )
        ensure_downloader = (
            get_profile(effective_distro).ensure_curl
            if effective_distro is not None
            else _GENERIC_ENSURE_CURL
        )
        install_cmd = _uv_portable_install_cmd("/bin", ensure_downloader=ensure_downloader)
        lines.append(f"RUN {install_cmd}")
    else:
        uv_bin_dir = f"{ctx.home}/.local/bin"
        install_cmd = _uv_portable_install_cmd(uv_bin_dir, ensure_downloader=None)
        lines.append(f"RUN {install_cmd}")
        lines.append(f"ENV PATH={uv_bin_dir}:$PATH")

    lines.extend(
        [
            f"ENV UV_PYTHON_INSTALL_DIR={python_dir}",
            f"RUN uv python install {version} && uv venv --python {version} {venv_dir}",
            f"ENV PATH={venv_dir}/bin:$PATH",
            f"ENV VIRTUAL_ENV={venv_dir}",
        ]
    )
    return lines


def _render_apt_install(layer: AptInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [
        _cache_mount("/var/cache/apt", ctx, root_only=True),
        _cache_mount("/var/lib/apt", ctx, root_only=True),
    ]
    # Split update/install into separate exec-form RUN lines so no shell is
    # invoked. DEBIAN_FRONTEND persists via ENV for all subsequent layers.
    # Both mounts appear on each line: /var/lib/apt is a shared BuildKit cache,
    # so update writes the apt lists into it and install reads from the same
    # cache (mounting it only on install would shadow the fresh lists).
    return [
        f"# apt_install({pkgs_repr})",
        "ENV DEBIAN_FRONTEND=noninteractive",
        _exec_run(mounts, ["apt-get", "update"]),
        _exec_run(mounts, ["apt-get", "install", "-y", "--no-install-recommends", *validated]),
    ]


def _render_apk_install(layer: ApkInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# apk_install({pkgs_repr})",
        _exec_run(
            [_cache_mount("/var/cache/apk", ctx, root_only=True)],
            ["apk", "add", "--no-cache", *validated],
        ),
    ]


def _render_dnf_install(layer: DnfInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# dnf_install({pkgs_repr})",
        _exec_run(
            [_cache_mount("/var/cache/dnf", ctx, root_only=True)],
            ["dnf", "install", "-y", *validated],
        ),
        _exec_run([], ["dnf", "clean", "all"]),
    ]


def _render_uv_pip_install(layer: UvPipInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(ctx.uv_cache(), ctx)] if ctx.buildkit else []
    # UV_LINK_MODE persists via ENV for subsequent layers (standard pattern).
    return [
        f"# uv_pip_install({pkgs_repr})",
        "ENV UV_LINK_MODE=copy",
        _exec_run(
            mounts,
            ["uv", "pip", "install", *validated],
        ),
    ]


def _render_pip_install(layer: PipInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(ctx.pip_cache(), ctx)] if ctx.buildkit else []
    return [
        f"# pip_install({pkgs_repr})",
        _exec_run(
            mounts,
            ["pip", "install", "--no-cache-dir", *validated],
        ),
    ]


def format_directive_value(value: str, *, expand: bool, quote_empty: bool = False) -> str:
    """Format an ``ENV`` or ``ARG`` value, double-quoting when Dockerfile parsing needs it.

    Route values containing whitespace, double or single quotes, backslashes, or
    literal dollar signs (when ``expand=False``) through the double-quoted branch.
    Docker's Dockerfile parser treats unquoted ``'`` as a quoting delimiter, so
    double-quoting preserves apostrophes literally without escaping them.
    """
    needs_quote = (
        (quote_empty and value == "")
        or " " in value
        or '"' in value
        or "'" in value
        or "\\" in value
        or (not expand and "$" in value)
    )
    if not needs_quote:
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    if not expand:
        escaped = escaped.replace("$", "\\$")
    return f'"{escaped}"'


def _render_env(layer: Env) -> list[str]:
    lines = [f"# env({json.dumps(dict(layer.vars))})"]
    for k, v in layer.vars.items():
        # Keys are env-var names; values may hold anything EXCEPT control
        # characters (a tab/newline can start a second ENV assignment or a new
        # directive) or a trailing backslash (a line-continuation that swallows
        # the next directive).
        validate_env_key(k, field="env key")
        validated = validate_directive_value(v, field=f"env value for {k!r}")
        formatted = format_directive_value(validated, expand=layer.expand)
        lines.append(f"ENV {k}={formatted}")
    return lines


def _render_arg(layer: Arg) -> list[str]:
    name = validate_env_key(layer.name, field="arg name")
    if layer.default is None:
        return [f'# arg("{name}")', f"ARG {name}"]
    default = validate_directive_value(layer.default, field=f"arg default for {name!r}")
    comment = f'# arg("{name}", {json.dumps(default)})'
    formatted = format_directive_value(default, expand=layer.expand, quote_empty=True)
    return [comment, f"ARG {name}={formatted}"]


def _render_run_commands(layer: RunCommands) -> list[str]:
    validated = [
        validate_directive_value(cmd, field=f"run_commands command {idx}")
        for idx, cmd in enumerate(layer.commands)
    ]
    cmds_repr = ", ".join(json.dumps(cmd) for cmd in validated)
    if len(validated) == 1:
        return [f"# run_commands({cmds_repr})", f"RUN {validated[0]}"]
    chained = " && ".join(validated)
    return [f"# run_commands({cmds_repr})", f"RUN {chained}"]


def _render_workdir(layer: Workdir) -> list[str]:
    path = validate_fs_path(layer.path, field="workdir path")
    return [f'# workdir("{path}")', f"WORKDIR {path}"]


def _render_chown(spec: ImageSpec, layer: Chown, index: int, ctx: RenderContext) -> list[str]:
    """Render chown with USER root sandwich when non-root user is active."""
    uid, gid = spec.resolve_chown_uid_gid(layer, index=index, ctx=ctx)
    path = validate_fs_path(layer.path, field="chown path")
    source = " from active user" if layer.uid is None and layer.gid is None else ""
    lines: list[str] = [f'# chown("{path}") — resolved to uid={uid}, gid={gid}{source}']

    if not ctx.is_root:
        lines.append("USER root")
        lines.append(f"RUN mkdir -p {path} && chown -R {uid}:{gid} {path}")
        lines.append(f"USER {ctx.user_directive}")
    else:
        lines.append(f"RUN mkdir -p {path} && chown -R {uid}:{gid} {path}")
    return lines


def _render_switch_user(layer: SwitchUser) -> list[str]:
    user = validate_user_spec(layer.user, field="switch_user user")
    if layer.home is not None:
        validate_fs_path(layer.home, field="switch_user home")
    return [f'# switch_user("{user}")', f"USER {user}"]


def _render_user(layer: User, ctx: RenderContext) -> list[str]:
    """Render user creation using distro-specific commands from DistroProfile."""
    effective_distro = (
        (layer.alpine and "alpine")
        or (ctx.package_manager and distro_from_pm(ctx.package_manager))
        or ctx.distro
    )
    profile = get_profile(effective_distro if effective_distro else "debian")
    name = validate_name(layer.name, field="user name")
    uid = validate_int(layer.uid, field="user uid")
    gid = validate_int(layer.gid, field="user gid")
    group_cmd = profile.group_add.format(gid=gid, name=name)
    user_cmd = profile.user_add.format(uid=uid, gid=gid, name=name)
    return [
        f'# user(uid={uid}, gid={gid}, name="{name}")',
        f"RUN {group_cmd} && {user_cmd}",
        f"USER {uid}:{gid}",
    ]


def _render_entrypoint(layer: Entrypoint) -> list[str]:
    if layer.commands is None:
        return ["# entrypoint(None)"]
    # json.dumps each element so a newline in a command can't break out of the
    # comment into a live directive (the ENTRYPOINT line itself is exec-form).
    cmds_repr = ", ".join(json.dumps(c) for c in layer.commands)
    return [f"# entrypoint([{cmds_repr}])", f"ENTRYPOINT {json.dumps(list(layer.commands))}"]


def _render_expose(layer: Expose) -> list[str]:
    ports = [validate_int(p, field="expose port") for p in layer.ports]
    ports_repr = ", ".join(str(p) for p in ports)
    return [f"# expose({ports_repr})", f"EXPOSE {' '.join(str(p) for p in ports)}"]


def _render_cmd(layer: Cmd) -> list[str]:
    if layer.commands is None:
        return ["# cmd(None)"]
    cmds_repr = ", ".join(json.dumps(c) for c in layer.commands)
    return [f"# cmd([{cmds_repr}])", f"CMD {json.dumps(list(layer.commands))}"]


def _render_volume(layer: Volume) -> list[str]:
    paths_repr = ", ".join(json.dumps(p) for p in layer.paths)
    return [f"# volume({paths_repr})", f"VOLUME {json.dumps(list(layer.paths))}"]


def _render_healthcheck(layer: Healthcheck) -> list[str]:
    if layer.cmd is None:
        if any(
            opt is not None
            for opt in (
                layer.interval,
                layer.timeout,
                layer.start_period,
                layer.start_interval,
                layer.retries,
            )
        ):
            raise ValueError("healthcheck(None) does not accept timing/retry options")
        return ["# healthcheck(None)", "HEALTHCHECK NONE"]

    flags: list[str] = []
    comment_opts: list[str] = []
    for flag_name, kw_name, val in (
        ("--interval", "interval", layer.interval),
        ("--timeout", "timeout", layer.timeout),
        ("--start-period", "start_period", layer.start_period),
        ("--start-interval", "start_interval", layer.start_interval),
    ):
        if val is not None:
            validated = validate_duration(val, field=f"healthcheck {kw_name}")
            flags.append(f"{flag_name}={validated}")
            comment_opts.append(f'{kw_name}="{validated}"')

    if layer.retries is not None:
        retries = validate_int(layer.retries, field="healthcheck retries")
        if retries < 1:
            raise ValueError(f"healthcheck retries must be >= 1, got {retries}")
        flags.append(f"--retries={retries}")
        comment_opts.append(f"retries={retries}")

    if isinstance(layer.cmd, tuple):
        if not layer.cmd:
            raise ValueError("healthcheck command sequence cannot be empty")
        cmds_repr = ", ".join(json.dumps(c) for c in layer.cmd)
        cmd_repr = f"[{cmds_repr}]"
        cmd_part = f"CMD {json.dumps(list(layer.cmd))}"
    else:
        if not layer.cmd or not layer.cmd.strip():
            raise ValueError("healthcheck command cannot be empty")
        cmd = validate_directive_value(layer.cmd, field="healthcheck cmd")
        cmd_repr = json.dumps(cmd)
        cmd_part = f"CMD {cmd}"

    comment_args = ", ".join([cmd_repr, *comment_opts])
    directive = f"HEALTHCHECK {' '.join(flags)} {cmd_part}" if flags else f"HEALTHCHECK {cmd_part}"
    return [f"# healthcheck({comment_args})", directive]


def _format_copy_parts(
    src: str | tuple[str, ...],
    dest: str,
    chown: str | None,
    *,
    prefix: str,
) -> tuple[str, str, str, str]:
    """Validate and format COPY sources, destination, optional chown flag, and comment args."""
    raw_srcs = (src,) if isinstance(src, str) else src
    validated_srcs = [validate_path(s, field=f"{prefix} src") for s in raw_srcs]
    validated_dest = validate_copy_dest(dest, field=f"{prefix} dest", source_count=len(raw_srcs))
    srcs_str = " ".join(validated_srcs)
    src_repr = f'"{validated_srcs[0]}"' if isinstance(src, str) else json.dumps(validated_srcs)
    if chown is not None:
        validated_chown = validate_chown(chown, field=f"{prefix} chown")
        chown_flag = f"--chown={validated_chown} "
        chown_repr = f', chown="{validated_chown}"'
    else:
        chown_flag = ""
        chown_repr = ""
    return srcs_str, validated_dest, chown_flag, f'{src_repr}, "{validated_dest}"{chown_repr}'


def copy_src_tokens(layer: Copy, *, canonical: bool = False) -> tuple[str, ...]:
    """Return the source tokens a ``COPY`` directive carries for ``layer``.

    Auto-hashed sources name real files, so glob metacharacters in them are
    literal and get escaped for Docker; an explicit-``content_hash=`` source is a
    pattern and stays verbatim so glob semantics survive. ``canonical`` selects
    the host-path-independent spelling used for hashing instead of the path the
    caller wrote. ``ImageSpec._prepare_build_context`` matches rendered ``COPY``
    lines against this spelling, so escaping lives in exactly one place.
    """
    src = layer.canonical_src if canonical else layer.src
    tokens = (src,) if isinstance(src, str) else src
    if not layer.auto_hashed:
        return tokens
    return tuple(escape_copy_literal(token) for token in tokens)


def _render_copy(layer: Copy, *, canonical_copy_sources: bool = False) -> list[str]:
    """Render a ``COPY`` layer, optionally by canonical source identity.

    The raw sources are validated before any substitution: a host parent that
    canonicalisation discards must still fail the allowlist, or the discarded
    directory could smuggle a directive or shell metacharacter past it.
    """
    for raw_src in layer.src_paths:
        validate_path(raw_src, field="copy src")
    source = layer.canonical_src if canonical_copy_sources else layer.src
    # ``copy_src_tokens`` escapes glob syntax in a literal source name for the
    # directive; the provenance comment uses the selected raw or canonical spelling.
    _, dest, chown_flag, comment_args = _format_copy_parts(
        source, layer.dest, layer.chown, prefix="copy"
    )
    sources = " ".join(copy_src_tokens(layer, canonical=canonical_copy_sources))
    return [
        f"# copy({comment_args})",
        f"COPY {chown_flag}{sources} {dest}",
    ]


def _render_copy_from_stage(layer: CopyFromStage) -> list[str]:
    stage_name = validate_name(layer.stage_name, field="copy_from_stage stage name")
    srcs_str, dest, chown_flag, comment_args = _format_copy_parts(
        layer.src, layer.dest, layer.chown, prefix="copy_from_stage"
    )
    return [
        f'# copy_from_stage("{stage_name}", {comment_args})',
        f"COPY --from={stage_name} {chown_flag}{srcs_str} {dest}",
    ]


def _render_copy_from_image(
    spec: ImageSpec,
    layer: CopyFromImage,
    *,
    resolved_digests: Mapping[str, str] | None = None,
) -> list[str]:
    image = validate_image_ref(layer.image, field="copy_from_image image")
    from_ref = image
    if (
        spec.pin_digest
        and "@" not in image
        and resolved_digests is not None
        and image in resolved_digests
    ):
        from_ref = validate_image_ref(
            f"{image}@{resolved_digests[image]}",
            field="copy_from_image image",
        )
    srcs_str, dest, chown_flag, comment_args = _format_copy_parts(
        layer.src, layer.dest, layer.chown, prefix="copy_from_image"
    )
    return [
        f'# copy_from_image("{image}", {comment_args})',
        f"COPY --from={from_ref} {chown_flag}{srcs_str} {dest}",
    ]


def _render_nvm_install(layer: NvmInstall, ctx: RenderContext) -> list[str]:
    version = validate_version(layer.version, field="nvm version")
    # If we're still root at this point, a later .user() may switch to a
    # non-root account that needs to run the installed node/npm/npx. /root
    # is mode 0700 (unreadable by others), so installing under ctx.home
    # there would leave the bin-dir symlinks below permission-denied for
    # that user. /opt is traversable by everyone. If a non-root user is
    # already active (ctx.is_root is False — .user() ran before this layer),
    # ctx.home is that user's own, correctly-owned home — keep using it.
    #
    # The symlink target has the same root/non-root split: /usr/local/bin
    # is root-owned, so a non-root user can't `ln` into it — symlink into
    # their own ~/.local/bin instead and put that on PATH.
    # npm's global install prefix must be writable by whoever runs later
    # npm_install() layers — /usr/local only works for root; a non-root user
    # gets a permission-denied on `npm install -g` if the prefix is left
    # pointing there.
    if ctx.is_root:
        nvm_dir = "/opt/nvm"
        bin_dir = "/usr/local/bin"
        npm_prefix = "/usr/local"
    else:
        nvm_dir = f"{ctx.home}/.nvm"
        bin_dir = f"{ctx.home}/.local/bin"
        npm_prefix = f"{ctx.home}/.local"
    path_env = [] if ctx.is_root else [f"ENV PATH={bin_dir}:$PATH"]
    return [
        f'# nvm_install("{version}")',
        'SHELL ["/bin/bash", "-o", "pipefail", "-c"]',
        f'RUN mkdir -p "{nvm_dir}" "{bin_dir}" && export NVM_DIR="{nvm_dir}" \\\n'
        f"    && curl -o- {_nvm_install_script()} | bash \\\n"
        f'    && . "$NVM_DIR/nvm.sh" \\\n'
        f"    && nvm install {version} \\\n"
        f"    && nvm alias default {version} \\\n"
        f"    && npm config set prefix {npm_prefix} \\\n"
        f"    && NODE_DIR=$(dirname $(which node)) \\\n"
        f"    && ln -sf $NODE_DIR/node {bin_dir}/node \\\n"
        f"    && ln -sf $NODE_DIR/npm {bin_dir}/npm \\\n"
        f"    && ln -sf $NODE_DIR/npx {bin_dir}/npx",
        f"ENV NVM_DIR={nvm_dir}",
        *path_env,
    ]


def _render_npm_install(layer: NpmInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(ctx.npm_cache(), ctx)] if ctx.buildkit else []
    return [
        f"# npm_install({pkgs_repr})",
        _exec_run(
            mounts,
            ["npm", "install", "-g", *validated],
        ),
    ]


def _render_pnpm_install(layer: PnpmInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(ctx.pnpm_store(), ctx)] if ctx.buildkit else []
    # pnpm refuses `add -g` unless PNPM_HOME is set and its bin dir is on
    # PATH ("configured global bin directory ... is not in PATH") — this is
    # a hard build failure, not just a permissions issue. Fixed /opt path
    # (not ctx.home) so a later non-root .user() can still traverse into it.
    pnpm_home = "/opt/pnpm"
    # Split: install pnpm itself, then add packages with the pnpm store cache.
    return [
        f"# pnpm_install({pkgs_repr})",
        _exec_run([], ["npm", "install", "-g", "pnpm"]),
        f"ENV PNPM_HOME={pnpm_home}",
        f"ENV PATH={pnpm_home}/bin:$PATH",
        _exec_run(
            mounts,
            ["pnpm", "add", "-g", *validated],
        ),
    ]


def _render_brew_install(layer: BrewInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    brew_prefix = "/home/linuxbrew/.linuxbrew"
    # The Homebrew setup script is the library's own code (no user input), so it
    # stays shell-form. The package install is exec-form: ENV PATH puts brew on
    # PATH for the subsequent exec-form RUN, so no shell is needed to find it.
    return [
        f"# brew_install({pkgs_repr})",
        'SHELL ["/bin/bash", "-o", "pipefail", "-c"]',
        "RUN if ! command -v brew &>/dev/null; then \\\n"
        '    /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"; \\\n'
        f"    echo 'eval \"$({brew_prefix}/bin/brew shellenv)\"' >> {ctx.home}/.bashrc; \\\n"
        "fi",
        f"ENV PATH={brew_prefix}/bin:$PATH",
        _exec_run([], ["brew", "install", *validated]),
    ]


def _render_rust_install(ctx: RenderContext) -> list[str]:
    # Same rationale as _render_nvm_install: if still root, use /opt so a
    # later .user() switch can still traverse into CARGO_HOME/RUSTUP_HOME
    # (default $HOME/.cargo under /root is mode 0700). If a non-root user
    # is already active, use their own home — it's correctly owned and
    # writable by them, and /opt would not be.
    if ctx.is_root:
        cargo_home = "/opt/cargo"
        rustup_home = "/opt/rustup"
    else:
        cargo_home = f"{ctx.home}/.cargo"
        rustup_home = f"{ctx.home}/.rustup"
    return [
        "# rust_install()",
        'SHELL ["/bin/bash", "-o", "pipefail", "-c"]',
        f"ENV CARGO_HOME={cargo_home}",
        f"ENV RUSTUP_HOME={rustup_home}",
        "RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
        f"ENV PATH={cargo_home}/bin:$PATH",
    ]


def _render_cargo_install(layer: CargoInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    registry = ctx.cargo_registry()
    git = ctx.cargo_git()
    return [
        f"# cargo_install({pkgs_repr})",
        _exec_run(
            [_cache_mount(registry, ctx), _cache_mount(git, ctx)],
            ["cargo", "install", *validated],
        ),
    ]


def _render_uvx_install(layer: UvxInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    cache = ctx.uv_cache()
    if ctx.is_root:
        lines = [
            f"# uvx_install({pkgs_repr})",
            "ENV UV_TOOL_DIR=/opt/uv-tools",
            "ENV UV_TOOL_BIN_DIR=/usr/local/bin",
        ]
    else:
        lines = [
            f"# uvx_install({pkgs_repr})",
            f"ENV UV_TOOL_DIR={ctx.home}/.local/share/uv/tools",
            f"ENV UV_TOOL_BIN_DIR={ctx.home}/.local/bin",
            f"ENV PATH={ctx.home}/.local/bin:$PATH",
        ]
    for pkg in validated:
        lines.append(_exec_run([_cache_mount(cache, ctx)], ["uv", "tool", "install", pkg]))
    return lines


def _render_pacman_install(layer: PacmanInstall) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# pacman_install({pkgs_repr})",
        _exec_run([], ["pacman", "-S", "--noconfirm", "--needed", *validated]),
        _exec_run([], ["pacman", "-Scc", "--noconfirm"]),
    ]


def _render_aur_install(layer: AurInstall) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# aur_install({pkgs_repr})",
        _exec_run([], ["yay", "-S", "--noconfirm", *validated]),
    ]


def _render_zypper_install(layer: ZypperInstall) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# zypper_install({pkgs_repr})",
        _exec_run([], ["zypper", "install", "-y", *validated]),
        _exec_run([], ["zypper", "clean", "-a"]),
    ]


def _render_yarn_install(layer: YarnInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(f"{ctx.home}/.cache/yarn", ctx)] if ctx.buildkit else []
    # yarn isn't bundled with nvm-installed node (only official Docker node
    # images ship it via corepack), so yarn_install() must not assume it's
    # already on PATH — bootstrap it via npm first, same pattern as pnpm.
    return [
        f"# yarn_install({pkgs_repr})",
        _exec_run([], ["npm", "install", "-g", "yarn"]),
        _exec_run(
            mounts,
            ["yarn", "global", "add", *validated],
        ),
    ]


def _render_gem_install(layer: GemInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    return [
        f"# gem_install({pkgs_repr})",
        _exec_run([], ["gem", "install", *validated]),
    ]


def _render_go_install(layer: GoInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    validated = [validate_package(p) for p in layer.packages]
    mounts = [_cache_mount(f"{ctx.home}/.cache/go-build", ctx)] if ctx.buildkit else []
    return [
        f"# go_install({pkgs_repr})",
        _exec_run(
            mounts,
            ["go", "install", *validated],
        ),
    ]
