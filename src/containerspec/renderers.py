"""Dockerfile rendering with build context state tracking.

Dockerfile is a stateful, sequential format — USER, WORKDIR, ENV persist
for all subsequent layers. The RenderContext tracks this accumulated state
so each layer renders with correct paths, cache mounts, and user switches.
"""

from __future__ import annotations

import json
import posixpath
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, NamedTuple, assert_never

from containerspec._uv_pins import DEFAULT_UV_PIN, uv_image_ref
from containerspec.distros import (
    DistroProfile,
    UserCreationCommands,
    build_group_exists_check,
    build_reuse_user_setup,
    build_user_exists_check,
    get_profile,
    infer_distro_from_base,
    resolve_user_creation_commands,
)
from containerspec.layers import (
    AddPython,
    AnyLayer,
    ApkInstall,
    AptInstall,
    Arg,
    AurInstall,
    BindMount,
    BrewInstall,
    CacheMount,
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
    NpmInstall,
    NvmInstall,
    PackageManager,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    PnpmInstallLockfile,
    PnpmSetup,
    RunCommands,
    RunMount,
    RunScript,
    RustInstall,
    SecretMount,
    Shell,
    Stopsignal,
    SwitchUser,
    SystemUpdate,
    User,
    UvPipInstall,
    UvSync,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    require_buildkit_for_layer,
)
from containerspec.validation import (
    MAX_UID_GID,
    SpecValidationError,
    escape_copy_literal,
    is_root_user_part,
    normalize_abs_path,
    validate_abs_fs_path,
    validate_image_ref,
    validate_int,
    validate_mount_target,
)

if TYPE_CHECKING:
    from containerspec.spec import ImageSpec

NVM_VERSION = "0.41.0"


def _nvm_install_script() -> str:
    """Build the nvm installer URL dynamically from ``NVM_VERSION``."""
    return f"https://raw.githubusercontent.com/nvm-sh/nvm/v{NVM_VERSION}/install.sh"


# Backward-compatible aliases derived from the single built-in pin in ``_uv_pins``.
UV_VERSION: str = DEFAULT_UV_PIN.version
UV_IMAGE_DIGEST: str = DEFAULT_UV_PIN.image_digest
UV_SHA256: Mapping[str, str] = DEFAULT_UV_PIN.tarball_sha256
UV_IMAGE: str = DEFAULT_UV_PIN.pinned_image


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


def _generic_ensure_curl() -> str:
    """Build the package-manager probe fallback dynamically from ``DISTRO_PROFILES``."""
    return (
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

    Exec form (``RUN ["cmd", "arg"]``) makes Docker pass the JSON array
    elements to ``exec`` as literal strings without adding a shell, so no shell
    quoting is needed and version specifiers like ``httpx>=0.27.0`` are safe.
    An explicit ``/bin/sh -c`` argv still runs a shell, with any following
    arguments delivered literally as its positional parameters.
    ``mounts`` are ``--mount=type=cache,...`` flags that BuildKit parses before
    the exec array; empty mount strings are skipped so non-BuildKit rendering
    emits plain exec-form RUN instructions.
    """
    active_mounts = [m for m in mounts if m]
    return " ".join(["RUN", *active_mounts, json.dumps(args)])


def _posix_run(command: str, ctx: RenderContext) -> str:
    """Render a built-in POSIX ``RUN`` line, insulated from a custom ``SHELL``.

    Docker applies an earlier ``SHELL`` directive to every later shell-form
    ``RUN``, so a stage that selects a non-POSIX shell would break the built-in
    layers that emit POSIX shell syntax. Without a custom shell these keep the
    legacy shell form byte-for-byte; with one active they run explicitly under
    ``/bin/sh -c``, which is the interpreter their syntax was written for.
    """
    if ctx.shell is not None:
        return _exec_run([], ["/bin/sh", "-c", command])
    return f"RUN {command}"


def _inherited_owner_params(ctx: RenderContext) -> list[str] | None:
    """Ownership params a mount inherits from the active build user.

    Returns ``None`` when the active user is non-root with no statically known
    numeric uid: BuildKit would then create a root-owned mount that user cannot
    access, so a cache mount is omitted and a non-world-readable secret mount
    raises ``ValueError``.
    """
    if ctx.is_root:
        return []
    if ctx.uid is None:
        return None
    params = [f"uid={ctx.uid}"]
    if ctx.gid is not None:
        params.append(f"gid={ctx.gid}")
    return params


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
    if root_only:
        owner: list[str] = []
    else:
        inherited = _inherited_owner_params(ctx)
        if inherited is None:
            return ""
        owner = inherited
    return ",".join([f"--mount=type=cache,target={target}", f"sharing={sharing}", *owner])


_UV_CACHE_REL_PATH = ".cache/uv"
_NPM_CACHE_REL_PATH = ".npm"
_PNPM_STORE_REL_PATH = ".local/share/pnpm/store"
# pnpm's registry metadata cache: ``$XDG_CACHE_HOME/pnpm`` when XDG_CACHE_HOME
# is set and non-empty, otherwise ``$HOME/.cache/pnpm``.
_PNPM_CACHE_REL_PATH = ".cache/pnpm"


def _safe_literal_abs_path(value: str | None, *, field: str) -> str | None:
    """Return ``value`` when it is a literal absolute path safe for rendering."""
    if value is None:
        return None
    try:
        return validate_abs_fs_path(value, field=field)
    except ValueError:
        return None


def _validated_mount_target(candidate: str | None) -> str | None:
    """Return ``candidate`` normalized as a BuildKit mount target, or ``None`` if unsafe."""
    if candidate is None:
        return None
    try:
        return validate_mount_target(candidate, field="cache mount target")
    except ValueError:
        return None


# The npm bootstrap installs pnpm globally for pnpm_setup and pnpm_install.
# Suppressing the funding and audit reports keeps the build log readable and
# avoids the audit request, which needs registry metadata the bootstrap does
# not otherwise fetch. npm_install and yarn_install intentionally keep their
# own argv and content hashes.
_NPM_GLOBAL_INSTALL_ARGS: Final[tuple[str, ...]] = (
    "npm",
    "install",
    "-g",
    "--no-fund",
    "--no-audit",
)


def _home_cache_target(rel_path: str, ctx: RenderContext) -> str | None:
    """Return a tool cache directory inside the active user's known home.

    ``None`` when the home is not statically known or ``create_home=False``
    suppresses implicit home-cache derivation, which is the same condition
    that makes deriving a BuildKit cache mount there unsafe.
    """
    home = ctx.known_home
    return None if home is None else f"{home.rstrip('/')}/{rel_path}"


def _effective_home_cache_target(rel_path: str, ctx: RenderContext) -> str | None:
    """Return a tool cache directory inside the active user's effective home.

    Includes accounts created with ``create_home=False`` whose ``/etc/passwd``
    home (or explicit literal ``ENV HOME``) is statically known, so an explicit
    caller ``CacheMount`` on that directory is recognized without newly
    deriving implicit cache mounts for those accounts.
    """
    home = ctx.effective_home
    return None if home is None else f"{home.rstrip('/')}/{rel_path}"


def _uv_cache_target(ctx: RenderContext) -> str | None:
    """Return uv's cache directory inside the active user's known home, if any."""
    return _home_cache_target(_UV_CACHE_REL_PATH, ctx)


def _home_cache_mount(rel_path: str, ctx: RenderContext, *, sharing: str = "locked") -> str:
    """Render a BuildKit cache mount inside the active user's statically known home.

    Returns ``""`` when BuildKit is disabled or the active non-root user's home
    is not statically known (for example ``switch_user("1000")`` without ``home=``).
    """
    if not ctx.buildkit:
        return ""
    target = _home_cache_target(rel_path, ctx)
    if target is None:
        return ""
    return _cache_mount(target, ctx, sharing=sharing)


class _ResolvedCacheMount(NamedTuple):
    """The cache mount a run layer resolves for one of its cache directories."""

    # Normalized target path, or ``None`` when no target can be resolved.
    target: str | None
    # The derived ``--mount=type=cache`` flag, empty when omitted or replaced.
    flag: str
    # Whether a cache mount is actually rendered at the target.
    mounted: bool
    # Whether the caller explicitly declared a ``CacheMount`` on ``target``.
    caller_override: bool = False

    @property
    def mounted_target(self) -> str | None:
        """The target when a cache mount is actually rendered there."""
        return self.target if self.mounted else None


def _is_cache_mount_on(mount: RunMount, target: str) -> bool:
    """Whether ``mount`` is a caller cache mount on the normalized ``target``."""
    return isinstance(mount, CacheMount) and mount.target == target


def _resolve_cache_mount(
    target: str,
    ctx: RenderContext,
    resolved_mounts: Sequence[tuple[RunMount, str]],
    *,
    derived_target: str | None,
) -> _ResolvedCacheMount:
    """Resolve a cache mount at ``target`` from caller mounts and ``ctx``.

    A caller ``CacheMount`` on ``target`` replaces any derived mount, so its
    ``id``, sharing mode, and ownership win without rendering the same target
    twice. ``derived_target`` is the path the layer would mount itself, spelled
    exactly as it must render (or ``None`` when no mount may be derived).
    """
    normalized = normalize_abs_path(target)
    caller_flags = [
        flag for mount, flag in resolved_mounts if _is_cache_mount_on(mount, normalized)
    ]
    if caller_flags:
        return _ResolvedCacheMount(normalized, "", any(caller_flags), caller_override=True)
    if derived_target is None:
        return _ResolvedCacheMount(normalized, "", False)
    flag = _cache_mount(derived_target, ctx)
    return _ResolvedCacheMount(normalized, flag, bool(flag))


def _resolve_home_cache_mount(
    rel_path: str,
    ctx: RenderContext,
    resolved_mounts: Sequence[tuple[RunMount, str]],
    *,
    derive: bool = True,
) -> _ResolvedCacheMount:
    """Resolve a tool's home cache mount from caller mounts and ``ctx``.

    A caller ``CacheMount`` on the active user's statically known effective
    home cache directory replaces any derived mount (and is honoured even when
    ``create_home=False`` suppresses implicit derivation), so its ``id``,
    sharing mode, and ownership win without rendering the same target twice.
    ``mounted`` reports whether a cache mount is actually rendered, which is
    what decides between a cached and an uncached command; ``caller_override``
    reports whether the caller declared a ``CacheMount`` on that target at all,
    including when portable rendering omits cache mount flags.
    """
    effective_target = _effective_home_cache_target(rel_path, ctx)
    if effective_target is None:
        return _ResolvedCacheMount(None, "", False)
    # The raw home spelling stays the derived target so a legacy unnormalized
    # ``ENV HOME`` keeps rendering the mount it always has.
    derived_target = _home_cache_target(rel_path, ctx) if derive else None
    return _resolve_cache_mount(
        effective_target, ctx, resolved_mounts, derived_target=derived_target
    )


def _pnpm_metadata_cache_target(ctx: RenderContext, *, effective: bool) -> str | None:
    """Return pnpm's normalized metadata cache target, or ``None`` if statically unknown.

    An active ``ENV XDG_CACHE_HOME`` wins over the home directory, matching both
    the XDG Base Directory Specification and pnpm's own truthy check. An unsafe
    or expanded value fails closed instead of falling back to the home path or
    to an earlier ``XDG_CACHE_HOME``, because the real cache may live outside
    the image and a wrong mount would hide that. ``effective`` selects the
    effective home (a mount the layer derives) or the known home (a path a
    caller named), matching how the store mount is resolved.
    """
    if ctx.env_xdg_cache_home_set:
        xdg = _safe_literal_abs_path(ctx.env_xdg_cache_home, field="ENV XDG_CACHE_HOME")
        if xdg is None:
            return None
        return _validated_mount_target(f"{xdg.rstrip('/')}/pnpm")
    home = ctx.effective_home if effective else ctx.known_home
    if home is None:
        return None
    return _validated_mount_target(f"{home.rstrip('/')}/{_PNPM_CACHE_REL_PATH}")


def _has_non_cache_mount_on(resolved_mounts: Sequence[tuple[RunMount, str]], target: str) -> bool:
    """Whether a caller bind or secret mount already occupies ``target``.

    BuildKit rejects two ``--mount`` flags that resolve to one target, so a
    caller mount on pnpm's store or metadata cache directory has to suppress the
    derived cache mount even though it is not itself a cache. A bind target may be
    relative to ``WORKDIR``, which is not statically known here, so only an
    absolute target can match.
    """
    for mount, _ in resolved_mounts:
        match mount:
            case CacheMount():
                continue
            case BindMount():
                if not mount.target.startswith("/"):
                    continue
                mount_target = mount.target
            case SecretMount():
                mount_target = mount.target or f"/run/secrets/{mount.id}"
        if normalize_abs_path(mount_target) == target:
            return True
    return False


def _resolve_pnpm_metadata_cache_mount(
    ctx: RenderContext,
    resolved_mounts: Sequence[tuple[RunMount, str]],
    *,
    covered_target: str | None = None,
) -> _ResolvedCacheMount:
    """Resolve pnpm's metadata cache mount from ``XDG_CACHE_HOME``, home, and caller mounts.

    ``covered_target`` is the covered store mount target. When the metadata
    target is that same directory, the store already covers it, so the metadata
    resolver emits no flag and owns no parent preparation. That keeps
    ``create_home=False`` with ``store_dir=<home>/.cache/pnpm`` from emitting a
    ``mkdir -p`` the non-root user cannot perform.
    """
    effective_target = _pnpm_metadata_cache_target(ctx, effective=True)
    if effective_target is None:
        return _ResolvedCacheMount(None, "", False)
    if covered_target is not None and effective_target == covered_target:
        return _ResolvedCacheMount(effective_target, "", False)
    derived_target = (
        None
        if _has_non_cache_mount_on(resolved_mounts, effective_target)
        else _pnpm_metadata_cache_target(ctx, effective=False)
    )
    return _resolve_cache_mount(
        effective_target, ctx, resolved_mounts, derived_target=derived_target
    )


def _mount_owner_params(uid: int | None, gid: int | None, ctx: RenderContext) -> list[str] | None:
    """Ownership params for a typed mount: explicit ``uid``/``gid`` win, else inherit.

    Returns ``None`` only when the mount sets no explicit ownership and the
    active non-root user has no statically known numeric uid (see
    :func:`_inherited_owner_params`).
    """
    if uid is None and gid is None:
        return _inherited_owner_params(ctx)
    params: list[str] = []
    if uid is not None:
        params.append(f"uid={uid}")
    if gid is not None:
        params.append(f"gid={gid}")
    return params


def _pinned_image_ref(
    image: str,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    field: str,
) -> str:
    """Return ``image`` pinned to its resolved digest when it is eligible."""
    if (
        pin_digest
        and "@" not in image
        and resolved_digests is not None
        and image in resolved_digests
    ):
        return validate_image_ref(f"{image}@{resolved_digests[image]}", field=field)
    return image


def _bind_mount_from_ref(
    mount: BindMount,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
) -> str | None:
    """Return the ``from=`` value for a stage or image bind mount, if it has one."""
    if mount.from_stage is not None:
        return mount.from_stage.name
    image = mount.from_image
    if image is None:
        return None
    return _pinned_image_ref(
        image,
        pin_digest=pin_digest,
        resolved_digests=resolved_digests,
        field="bind mount from_image",
    )


def _bind_mount_source(
    mount: BindMount, *, canonical_source: bool, staged_source: str | None
) -> str | None:
    """Return the source spelling a bind mount renders, or ``None`` for a root.

    A build renders the staged context path, the canonical payload renders the
    host-independent spelling, and ``to_dockerfile()`` renders the path the
    caller wrote. The flag and the layer comment both read this helper so the
    directive and its annotation can never disagree.
    """
    if staged_source is not None:
        return staged_source
    return mount.canonical_source if canonical_source else mount.source


def _run_mount_flag(
    mount: RunMount,
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool,
    staged_source: str | None,
) -> str:
    """Render one mount flag for a ``RUN`` layer, or ``""`` when it must be omitted.

    An explicit ``uid``/``gid`` on a cache or secret mount wins verbatim.
    Otherwise the mount inherits the active non-root user's ownership, which is
    what makes a cache writable or a secret readable by that user; with no
    statically known owner, a cache mount is omitted (a root-owned volume it
    cannot write to is worse than no cache), while a secret mount raises
    ``ValueError`` unless it sets a world-readable ``mode`` (other-read bit set,
    such as ``"0444"``). A bind mount never carries ``uid``, ``gid``, or
    ``mode`` because the builder rejects those options on ``type=bind``.
    """
    match mount:
        case CacheMount():
            if not ctx.buildkit:
                return ""
            owner = _mount_owner_params(mount.uid, mount.gid, ctx)
            if owner is None:
                return ""
            params = [f"type=cache,target={mount.target}", f"sharing={mount.sharing}"]
            if mount.id is not None:
                params.append(f"id={mount.id}")
            if mount.mode is not None:
                params.append(f"mode={mount.mode}")
        case SecretMount():
            owner = _mount_owner_params(mount.uid, mount.gid, ctx)
            if owner is None:
                effective_mode = mount.mode or "0400"
                if (int(effective_mode, 8) & 0o004) == 0:
                    raise SpecValidationError(
                        f"SecretMount({mount.id!r}) cannot be read by active user "
                        f"{ctx.user_directive!r}: its numeric uid is not statically known, "
                        f"so BuildKit would mount the secret as root with mode {effective_mode}. "
                        "Pass explicit uid=/gid=, a world-readable mode= (for example "
                        'mode="0444"), or switch to a numeric UID or .user()-created account.'
                    )
                owner = []
            params = [f"type=secret,id={mount.id}"]
            if mount.target is not None:
                params.append(f"target={mount.target}")
            if mount.required:
                params.append("required=true")
            if mount.mode is not None:
                params.append(f"mode={mount.mode}")
        case BindMount():
            params = ["type=bind"]
            from_ref = _bind_mount_from_ref(
                mount, pin_digest=pin_digest, resolved_digests=resolved_digests
            )
            if from_ref is not None:
                params.append(f"from={from_ref}")
            else:
                mount.require_content_hash()
            source = _bind_mount_source(
                mount, canonical_source=canonical_source, staged_source=staged_source
            )
            if source is not None:
                params.append(f"source={source}")
            params.append(f"target={mount.target}")
            if mount.rw:
                params.append("rw")
            return f"--mount={','.join(params)}"
        case _:
            assert_never(mount)
    return f"--mount={','.join([*params, *owner])}"


class _KnownUser(NamedTuple):
    uid: int
    gid: int
    # Render-time home when the account was created by ``.user()`` with
    # ``create_home=True``; ``None`` when no home is owned or the reused
    # account's home is unknown at render time.
    home: str | None
    # The ``/etc/passwd`` home this spec created. ``None`` for an account reused
    # via ``on_conflict="reuse"``: the existing entry's home is unknown here.
    passwd_home: str | None
    create_home: bool


def _empty_known_users() -> dict[str, _KnownUser]:
    return {}


def _empty_known_uids() -> dict[int, _KnownUser]:
    return {}


def _empty_reuse_aliases() -> dict[str, tuple[int, int]]:
    return {}


def _empty_str_set() -> set[str]:
    return set()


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
    distro: str | None = None
    inferred_distro: str | None = None
    buildkit: bool = True
    # Runtime $HOME override from ENV HOME=...: env_home_set tracks whether an
    # ENV HOME directive is active; env_home is the literal value when statically
    # known, or None when expand=True and the value references a variable ($).
    env_home_set: bool = False
    env_home: str | None = None
    # Runtime ENV XDG_CACHE_HOME=...: env_xdg_cache_home_set tracks whether a
    # non-empty directive is active; env_xdg_cache_home is the literal value when
    # statically known, or None when expand=True and it references a variable ($).
    # An empty value resets the pair so pnpm falls back to $HOME/.cache.
    env_xdg_cache_home_set: bool = False
    env_xdg_cache_home: str | None = None
    # Active SHELL layer argv. Built-in POSIX layers switch to an explicit
    # ``/bin/sh -c`` when set; ``None`` keeps their legacy shell-form output.
    shell: tuple[str, ...] | None = None
    known_users: dict[str, _KnownUser] = field(default_factory=_empty_known_users)
    known_uids: dict[int, _KnownUser] = field(default_factory=_empty_known_uids)
    # Names requested by ``on_conflict="reuse"``. The account that actually owns
    # the uid/gid may carry a different name, so these are only used to fail
    # ``switch_user()`` fast with the unambiguous numeric spelling.
    reuse_aliases: dict[str, tuple[int, int]] = field(default_factory=_empty_reuse_aliases)
    # ``ARG`` names declared in the current stage, and those only declared by an
    # ancestor stage. Buildah and classic Docker reset ``ARG`` scope at ``FROM``,
    # so the two sets are kept apart to explain a missing declaration precisely.
    stage_args: set[str] = field(default_factory=_empty_str_set)
    inherited_args: set[str] = field(default_factory=_empty_str_set)
    # Every ``ENV`` variable name in scope (from explicit ``Env`` layers and
    # from layers that emit ``ENV`` directives), whatever its value or
    # ``expand`` flag: an ``ENV`` shadows an ``ARG`` of the same name in every
    # later ``RUN``.
    env_names: set[str] = field(default_factory=_empty_str_set)

    @property
    def _safe_env_home(self) -> str | None:
        """Return ``env_home`` when it is a literal absolute path safe for rendering."""
        if not self.env_home_set:
            return None
        return _safe_literal_abs_path(self.env_home, field="ENV HOME")

    @property
    def _has_disabled_home(self) -> bool:
        """True when the active user was created with ``create_home=False`` without opt-in."""
        if self.is_root or self.switched_home is not None:
            return False
        if self.switched_user is not None:
            identity = self._switched_identity()
            return identity is not None and not identity.create_home
        if self.current_user is not None:
            return not self.current_user.create_home
        return False

    @property
    def effective_home(self) -> str | None:
        """Return the active user's runtime ``$HOME`` when statically known.

        Unlike :attr:`known_home`, this does not return ``None`` merely because
        an account was created with ``create_home=False``: account creation
        still writes ``effective_home`` to ``/etc/passwd`` (or an explicit
        literal ``ENV HOME`` sets it), so explicit caller cache mounts on that
        directory still match what tools use at runtime. Still returns ``None``
        for unknown users without ``home=``, reused accounts whose
        ``/etc/passwd`` home is unknown without ``ENV HOME``, or an active
        ``ENV HOME`` that cannot be resolved safely.
        """
        if self.env_home_set:
            return self._safe_env_home
        if self.is_root:
            return "/root"
        if self.switched_home is not None:
            return self.switched_home
        if self.switched_user is not None:
            identity = self._switched_identity()
            return identity.passwd_home if identity is not None else None
        if self.current_user is not None:
            return self.current_user.effective_home
        return None

    @property
    def known_home(self) -> str | None:
        """Return the active user's home directory when it is statically known.

        An active literal ``ENV HOME`` overrides ``/etc/passwd`` once safe for
        rendering, except while a ``create_home=False`` account has not opted
        back in via ``switch_user(..., home=...)``. Returns ``None`` when the
        active account has ``create_home=False`` without opt-in, when an active
        ``ENV HOME`` cannot be resolved safely, when ``switch_user()`` targets an
        unknown user without ``home=``, or when a reused account's home is
        otherwise unknown and no ``ENV HOME`` pins it.
        """
        if self._has_disabled_home:
            return None
        if self.env_home_set:
            return self._safe_env_home
        if self.is_root:
            return "/root"
        if self.switched_home is not None:
            return self.switched_home
        if self.switched_user is not None:
            identity = self._switched_identity()
            return identity.home if identity is not None else None
        if self.current_user is not None:
            return self.current_user.effective_home
        return None

    def _lookup_identity(self, user: str) -> _KnownUser | None:
        """Look up a ``User``-created identity by username or numeric UID."""
        user_part = user.partition(":")[0]
        if user_part.isdigit():
            return self.known_uids.get(int(user_part))
        return self.known_users.get(user_part)

    def _switched_identity(self) -> _KnownUser | None:
        """Recorded identity of the switched user, when a ``User`` layer created it."""
        if self.switched_user is None:
            return None
        return self._lookup_identity(self.switched_user)

    def _reject_reuse_aliases(self, user: str) -> None:
        """Reject switching by a name whose reused account is only known by its id."""
        user_part, _, group_part = user.partition(":")
        for part in (user_part, group_part):
            if not part or part.isdigit() or part in self.known_users:
                continue
            reused = self.reuse_aliases.get(part)
            if reused is None:
                continue
            uid, gid = reused
            raise SpecValidationError(
                f'switch_user({user!r}) is ambiguous: .user(..., on_conflict="reuse") '
                f"reuses whichever account already owns uid {uid}, gid {gid}, which may "
                f'not be named {part!r}. Call .switch_user("{uid}:{gid}").'
            )

    @property
    def home(self) -> str:
        """The active user's home directory.

        Honors an active literal ``ENV HOME`` when it is a safe absolute path.
        Raises rather than inventing ``/home/<name>`` when the active account was
        created with ``create_home=False`` (including after a named or numeric
        ``switch_user()``) or when an active ``ENV HOME`` uses variable expansion
        or is not a safe absolute path. Unknown named users switched to without
        ``.user()`` and without an active ``ENV HOME`` keep the conventional
        ``/home/<name>`` assumption, and ``switch_user(..., home=...)`` restores
        home-based operations when ``home`` agrees with the account's runtime
        ``$HOME``. A reused account's ``/etc/passwd`` home is unknown at render
        time, so pair ``home=`` with a matching ``ENV HOME`` for those accounts.
        """
        resolved = self.known_home
        if resolved is not None:
            return resolved
        if self._has_disabled_home:
            raise SpecValidationError(
                "Cannot determine home directory for the active user: it was created with "
                "create_home=False. Place home-dependent installers before .user(), set "
                "create_home=True, or provision the account's matching home= (or set "
                '.env({"HOME": ...})) before calling switch_user(..., home=...)'
            )
        if self.env_home_set:
            if self.env_home is None:
                raise SpecValidationError(
                    "Cannot determine home directory: active ENV HOME uses variable expansion "
                    "(expand=True) and cannot be statically resolved. Set a literal absolute "
                    'ENV HOME (for example .env({"HOME": "/var/lib/app"})) before home-dependent '
                    "layers."
                )
            raise SpecValidationError(
                f"Cannot determine home directory: active ENV HOME={self.env_home!r} is not a "
                "safe absolute filesystem path. Set a literal absolute path such as "
                '.env({"HOME": "/var/lib/app"}) before home-dependent layers.'
            )
        user_part = (self.switched_user or "").partition(":")[0]
        if user_part and not user_part.isdigit():
            return f"/home/{user_part}"
        if self.switched_user is not None:
            identity = self._switched_identity()
            if identity is not None and identity.passwd_home is None:
                raise SpecValidationError(
                    f"Cannot determine home directory for reused account "
                    f'{self.switched_user!r}: .user(..., on_conflict="reuse") does not '
                    "know its /etc/passwd home at render time. Set "
                    '.env({"HOME": "/absolute/path"}) before the home-dependent layer '
                    "(and pass the matching home= to switch_user())."
                )
        raise SpecValidationError(
            f"Cannot determine home directory for numeric USER {self.switched_user!r}; "
            "pass home= to switch_user() or create the user with .user() first"
        )

    @property
    def is_root(self) -> bool:
        return self.uid == 0

    @property
    def uid(self) -> int | None:
        if self.switched_user is not None:
            user_part = self.switched_user.partition(":")[0]
            if is_root_user_part(user_part):
                return 0
            if user_part.isdigit():
                return int(user_part)
            if user_part in self.known_users:
                return self.known_users[user_part].uid
            return None
        return self.current_user.uid if self.current_user else 0

    @property
    def gid(self) -> int | None:
        if self.switched_user is not None:
            user_part, sep, group_part = self.switched_user.partition(":")
            if sep:
                if is_root_user_part(group_part):
                    return 0
                if group_part.isdigit():
                    return int(group_part)
                if group_part in self.known_users:
                    return self.known_users[group_part].gid
                return None
            if is_root_user_part(user_part):
                return 0
            if user_part.isdigit():
                uid_entry = self.known_uids.get(int(user_part))
                return uid_entry.gid if uid_entry is not None else None
            if user_part in self.known_users:
                return self.known_users[user_part].gid
            return None
        return self.current_user.gid if self.current_user else 0

    @property
    def user_directive(self) -> str:
        """The exact argument to emit after ``USER`` when restoring the active user."""
        if self.switched_user is not None:
            return self.switched_user
        if self.current_user is not None:
            directive = self.current_user.user_directive
            # ``update()`` only promotes a switching account, so a deferred account
            # never reaches here; root is what such a layer leaves active anyway.
            if directive is not None:
                return directive
        return "root"

    def cargo_registry(self) -> str:
        return f"{self.cargo_home or '/opt/cargo'}/registry"

    def cargo_git(self) -> str:
        return f"{self.cargo_home or '/opt/cargo'}/git"

    def _validate_switch_user_home(self, user: str, home: str) -> None:
        """Ensure an explicit ``switch_user(..., home=...)`` agrees with runtime ``$HOME``."""
        norm_home = normalize_abs_path(home)
        if self.env_home_set:
            if self.env_home is None:
                raise SpecValidationError(
                    f"switch_user({user!r}, home={home!r}) cannot be verified against "
                    "runtime $HOME because an active ENV HOME uses variable expansion "
                    "(expand=True): a bare USER directive does not override ENV HOME. Set a "
                    f'literal .env({{"HOME": {home!r}}}) before switch_user().'
                )
            if norm_home != normalize_abs_path(self.env_home):
                hint = (
                    f" or pass home={self.env_home!r}." if self._safe_env_home is not None else "."
                )
                raise SpecValidationError(
                    f"switch_user({user!r}, home={home!r}) conflicts with active "
                    f"ENV HOME={self.env_home!r}: a bare USER directive does not "
                    f"override ENV HOME, so runtime $HOME would still be {self.env_home!r}. "
                    f'Set .env({{"HOME": {home!r}}}) before switch_user(){hint}'
                )
            return

        identity = self._lookup_identity(user)
        if identity is not None:
            if identity.passwd_home is None:
                raise SpecValidationError(
                    f"switch_user({user!r}, home={home!r}) cannot be verified against "
                    'runtime $HOME because .user(..., on_conflict="reuse") does not '
                    "know the reused account's /etc/passwd home at render time. Set "
                    f'.env({{"HOME": {home!r}}}) before switch_user() so runtime $HOME '
                    "and the render-time home agree."
                )
            if norm_home != normalize_abs_path(identity.passwd_home):
                raise SpecValidationError(
                    f"switch_user({user!r}, home={home!r}) conflicts with the account's "
                    f"/etc/passwd home {identity.passwd_home!r}: a bare USER directive does "
                    f"not change runtime $HOME from {identity.passwd_home!r}. Create the home "
                    f"via .user(..., home={home!r}), record matching home={home!r} on "
                    f".user(..., create_home=False, home={home!r}) when provisioning it "
                    f'outside .user(), or set .env({{"HOME": {home!r}}}) before switch_user().'
                )

    def update(self, layer: AnyLayer) -> None:
        """Update context state after a layer has been rendered."""
        if isinstance(layer, User):
            if layer.on_conflict == "reuse":
                identity = _KnownUser(
                    uid=layer.uid,
                    gid=layer.gid,
                    home=None,
                    passwd_home=None,
                    create_home=layer.create_home,
                )
                # The requested name is not necessarily the reused account's name,
                # so only the uid is registered for a new identity. When the spec
                # created the account, retain its known passwd/home paths while the
                # latest layer's create_home controls home-based operations. Keep the
                # named and numeric lookups on that same merged identity.
                existing = self.known_uids.get(layer.uid)
                if existing is None or existing.passwd_home is None:
                    self.known_uids[layer.uid] = identity
                else:
                    # Reuse leaves passwd unchanged. Its create_home=True only makes
                    # the known passwd home usable when that path was already enabled
                    # or is the path this layer creates.
                    same_home = normalize_abs_path(layer.effective_home) == normalize_abs_path(
                        existing.passwd_home
                    )
                    merged = existing._replace(
                        home=(
                            existing.passwd_home
                            if layer.create_home and (existing.home is not None or same_home)
                            else None
                        ),
                        create_home=layer.create_home,
                    )
                    self.known_uids[layer.uid] = merged
                    for name, known in self.known_users.items():
                        if known is existing:
                            self.known_users[name] = merged
                self.reuse_aliases[layer.name] = (layer.uid, layer.gid)
                if _reuse_emits_env_home(layer, self):
                    self.env_home_set = True
                    self.env_home = layer.effective_home
                    self.env_names.add("HOME")
            else:
                identity = _KnownUser(
                    uid=layer.uid,
                    gid=layer.gid,
                    home=layer.effective_home if layer.create_home else None,
                    passwd_home=layer.effective_home,
                    create_home=layer.create_home,
                )
                # The account is always registered for later .switch_user() lookups;
                # with switch=False the previously active user stays active.
                self.known_users[layer.name] = identity
                self.known_uids[layer.uid] = identity
            if layer.user_directive is not None:
                self.current_user = layer
                self.switched_user = None
                self.switched_home = None
                self.has_selected_user = True
        elif isinstance(layer, Env):
            self.env_names.update(layer.vars)
            if "HOME" in layer.vars:
                raw_home = layer.vars["HOME"]
                self.env_home_set = True
                self.env_home = None if (layer.expand and "$" in raw_home) else raw_home
            if "XDG_CACHE_HOME" in layer.vars:
                raw_xdg = layer.vars["XDG_CACHE_HOME"]
                if raw_xdg == "":
                    # An empty XDG_CACHE_HOME is unset for both the XDG spec and
                    # pnpm's truthy check, so the cache falls back to $HOME/.cache.
                    # Whitespace-only values stay truthy and fail closed below.
                    self.env_xdg_cache_home_set = False
                    self.env_xdg_cache_home = None
                else:
                    self.env_xdg_cache_home_set = True
                    self.env_xdg_cache_home = None if (layer.expand and "$" in raw_xdg) else raw_xdg
        elif isinstance(layer, Arg):
            self.stage_args.add(layer.name)
        elif isinstance(layer, SwitchUser):
            self._reject_reuse_aliases(layer.user)
            self.has_selected_user = True
            user_part, _, group_part = layer.user.partition(":")
            if is_root_user_part(user_part) and (not group_part or is_root_user_part(group_part)):
                self.current_user = None
                self.switched_user = None
                self.switched_home = None
            else:
                if layer.home is not None:
                    self._validate_switch_user_home(layer.user, layer.home)
                self.current_user = None
                self.switched_user = layer.user
                self.switched_home = layer.home
        elif isinstance(layer, Shell):
            self.shell = layer.commands
        elif isinstance(layer, RustInstall):
            self.cargo_home = "/opt/cargo" if self.is_root else f"{self.home}/.cargo"
            self.env_names.update(("CARGO_HOME", "RUSTUP_HOME", "PATH"))
        elif isinstance(layer, AddPython):
            self.env_names.update(("UV_PYTHON_INSTALL_DIR", "PATH", "VIRTUAL_ENV"))
        elif isinstance(layer, UvPipInstall):
            self.env_names.add("UV_LINK_MODE")
        elif isinstance(layer, NvmInstall):
            self.env_names.add("NVM_DIR")
            if not self.is_root:
                self.env_names.add("PATH")
        elif isinstance(layer, PnpmInstall | PnpmSetup):
            self.env_names.update(("PNPM_HOME", "PATH"))
        elif isinstance(layer, BrewInstall):
            self.env_names.add("PATH")
        elif isinstance(layer, UvxInstall):
            self.env_names.update(("UV_TOOL_DIR", "UV_TOOL_BIN_DIR"))
            if not self.is_root:
                self.env_names.add("PATH")
        elif isinstance(layer, SystemUpdate):
            self.inferred_distro = _PACKAGE_MANAGER_RENDERS[layer.manager].distro
        elif isinstance(layer, AptInstall | DnfInstall | PacmanInstall | ZypperInstall):
            self.inferred_distro = _PACKAGE_MANAGER_RENDERS[_native_install_manager(layer)].distro
        elif isinstance(layer, ApkInstall):
            self.inferred_distro = "alpine"
        elif isinstance(layer, AurInstall):
            self.inferred_distro = "arch"


def _root_base_image(spec: ImageSpec) -> str:
    """Walk parent stages to find the underlying registry base image reference."""
    current = spec
    while (parent := current.parent_stage()) is not None:
        current = parent.spec
    return current.base


def build_render_context(
    spec: ImageSpec, *, up_to: int | None = None, buildkit: bool = True
) -> RenderContext:
    """Build accumulated RenderContext for ``spec``, inheriting from a parent stage when present."""
    parent = spec.parent_stage()
    if parent is not None:
        ctx = build_render_context(parent.spec, up_to=None, buildkit=buildkit)
        # For cross-builder parity, ARG scope resets at FROM: what the parent
        # declared is visible here only as inherited, even though BuildKit can
        # inherit it and the parent's own RUN steps saw it directly.
        ctx.inherited_args.update(ctx.stage_args)
        ctx.stage_args.clear()
    else:
        ctx = RenderContext(buildkit=buildkit)

    if spec.distro is not None:
        ctx.distro = spec.distro
        ctx.inferred_distro = None

    layers = spec.layers if up_to is None else spec.layers[:up_to]
    for preceding in layers:
        ctx.update(preceding)
    return ctx


def render_layer(
    spec: ImageSpec,
    layer: AnyLayer,
    ctx: RenderContext,
    *,
    resolved_digests: Mapping[str, str] | None = None,
    canonical_copy_sources: bool = False,
    staged_copy_sources: Sequence[str] | None = None,
    staged_bind_sources: Mapping[int, str] | None = None,
    comments: bool = True,
) -> list[str]:
    """Render a single layer to Dockerfile lines using the current build context.

    ``canonical_copy_sources`` renders ``COPY`` and host bind sources by their
    canonical, host-path-independent identity instead of the caller's path; only
    the canonical payload hash uses it, so ``to_dockerfile()`` keeps emitting the
    paths the caller wrote. ``staged_copy_sources`` and ``staged_bind_sources``
    substitute the staged context paths directly when rendering the build
    Dockerfile. ``comments`` drops only the layer's leading generated
    annotation, leaving directives and any heredoc body (including its own ``#``
    lines) untouched; a layer whose output is the annotation alone therefore
    renders no lines at all.
    """
    require_buildkit_for_layer(layer, buildkit=ctx.buildkit)
    lines = _render_layer_instructions(
        spec,
        layer,
        ctx,
        resolved_digests=resolved_digests,
        canonical_copy_sources=canonical_copy_sources,
        staged_copy_sources=staged_copy_sources,
        staged_bind_sources=staged_bind_sources,
    )
    if not comments and lines and lines[0].startswith("#"):
        return lines[1:]
    return lines


def _render_layer_instructions(
    spec: ImageSpec,
    layer: AnyLayer,
    ctx: RenderContext,
    *,
    resolved_digests: Mapping[str, str] | None,
    canonical_copy_sources: bool,
    staged_copy_sources: Sequence[str] | None,
    staged_bind_sources: Mapping[int, str] | None,
) -> list[str]:
    match layer:
        case AddPython():
            return _render_add_python(spec, layer, ctx, resolved_digests=resolved_digests)
        case AptInstall() | DnfInstall() | PacmanInstall() | ZypperInstall():
            return _render_native_install(layer, ctx)
        case SystemUpdate():
            return _render_system_update(layer, ctx)
        case ApkInstall():
            return _render_apk_install(layer, ctx)
        case AurInstall():
            return _render_aur_install(layer)
        case UvPipInstall():
            return _render_uv_pip_install(layer, ctx)
        case UvSync():
            return _render_uv_sync(
                layer,
                ctx,
                pin_digest=spec.pin_digest,
                resolved_digests=resolved_digests,
                canonical_source=canonical_copy_sources,
                staged_bind_sources=staged_bind_sources,
            )
        case PnpmInstallLockfile():
            return _render_pnpm_install_lockfile(
                layer,
                ctx,
                pin_digest=spec.pin_digest,
                resolved_digests=resolved_digests,
                canonical_source=canonical_copy_sources,
                staged_bind_sources=staged_bind_sources,
            )
        case PipInstall():
            return _render_pip_install(layer, ctx)
        case Env():
            return _render_env(layer)
        case Arg():
            return _render_arg(layer)
        case Label():
            return _render_label(layer)
        case RunCommands():
            return _render_run_commands(
                layer,
                ctx,
                pin_digest=spec.pin_digest,
                resolved_digests=resolved_digests,
                canonical_source=canonical_copy_sources,
                staged_bind_sources=staged_bind_sources,
            )
        case RunScript():
            return _render_run_script(
                layer,
                ctx,
                pin_digest=spec.pin_digest,
                resolved_digests=resolved_digests,
                canonical_source=canonical_copy_sources,
                staged_bind_sources=staged_bind_sources,
            )
        case Workdir():
            return _render_workdir(layer)
        case Chown():
            return _render_chown(layer, ctx)
        case User():
            return _render_user(layer, ctx)
        case SwitchUser():
            return _render_switch_user(layer)
        case Entrypoint():
            return _render_entrypoint(layer)
        case Expose():
            return _render_expose(layer)
        case Cmd():
            return _render_cmd(layer)
        case Volume():
            return _render_volume(layer)
        case Stopsignal():
            return _render_stopsignal(layer)
        case Shell():
            return _render_shell(layer)
        case Healthcheck():
            return _render_healthcheck(layer)
        case Copy():
            return _render_copy(
                layer,
                canonical_copy_sources=canonical_copy_sources,
                staged_sources=staged_copy_sources,
            )
        case CopyFromStage():
            return _render_copy_from_stage(layer)
        case CopyFromImage():
            return _render_copy_from_image(spec, layer, resolved_digests=resolved_digests)
        case NvmInstall():
            return _render_nvm_install(layer, ctx)
        case NpmInstall():
            return _render_npm_install(layer, ctx)
        case PnpmInstall():
            return _render_pnpm_install(layer, ctx)
        case PnpmSetup():
            return _render_pnpm_setup(layer, ctx)
        case BrewInstall():
            return _render_brew_install(layer, ctx)
        case RustInstall():
            return _render_rust_install(ctx)
        case CargoInstall():
            return _render_cargo_install(layer, ctx)
        case UvxInstall():
            return _render_uvx_install(layer, ctx)
        case YarnInstall():
            return _render_yarn_install(layer, ctx)
        case GemInstall():
            return _render_gem_install(layer)
        case GoInstall():
            return _render_go_install(layer, ctx)
        case _:
            assert_never(layer)


def _add_python_distro(spec: ImageSpec, ctx: RenderContext) -> str | None:
    """Identify the distro whose toolchain runs uv, preferring an explicit ``distro=``.

    An inferred package-manager distro never identifies BusyBox; an explicit
    ``distro=`` or the root base image reference does.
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
    version = layer.version
    if _add_python_distro(spec, ctx) == "busybox":
        raise SpecValidationError(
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
            layer.uv_version,
            layer.uv_digest,
            pin_digest=spec.pin_digest,
            resolved_digests=resolved_digests,
        )
        # Keep uv/uvx in /bin/ even for non-root users: COPY creates missing
        # parent directories as root, which would make {home}/.local unwritable.
        lines.append(f"COPY --from={uv_image} /uv /uvx /bin/")
    elif ctx.is_root:
        effective_distro = (
            ctx.distro or ctx.inferred_distro or infer_distro_from_base(_root_base_image(spec))
        )
        ensure_downloader = (
            get_profile(effective_distro).ensure_curl
            if effective_distro is not None
            else _generic_ensure_curl()
        )
        install_cmd = _uv_portable_install_cmd("/bin", ensure_downloader=ensure_downloader)
        lines.append(_posix_run(install_cmd, ctx))
    else:
        uv_bin_dir = f"{ctx.home}/.local/bin"
        install_cmd = _uv_portable_install_cmd(uv_bin_dir, ensure_downloader=None)
        lines.append(_posix_run(install_cmd, ctx))
        lines.append(f"ENV PATH={uv_bin_dir}:$PATH")

    lines.extend(
        [
            f"ENV UV_PYTHON_INSTALL_DIR={python_dir}",
            _posix_run(
                f"uv python install {version} && uv venv --python {version} {venv_dir}", ctx
            ),
            f"ENV PATH={venv_dir}/bin:$PATH",
            f"ENV VIRTUAL_ENV={venv_dir}",
        ]
    )
    return lines


@dataclass(frozen=True)
class _PackageManagerRender:
    """Per-manager install and update commands shared by install layers and ``SystemUpdate``.

    ``install`` and ``update`` are POSIX shell scripts; package names reach
    ``install`` only through ``"$@"`` (positional argv), never as shell text.
    ``prelude`` runs only while BuildKit cache mounts are active and configures
    the distro's own cache handling so it cannot wipe or bypass the mounted cache.
    ``install_with_cache`` and ``update_with_cache`` override the base commands
    for managers that otherwise delete downloaded packages after installation.
    ``cleanup`` runs only when unmounted: reclaiming a cache's space requires
    deleting it in the same ``RUN`` layer that wrote it, so it is chained onto
    that command instead of a later layer.
    """

    distro: str
    cache_mounts: tuple[str, ...]
    install: str
    update: str
    cleanup: str
    prelude: str = ""
    install_with_cache: str | None = None
    update_with_cache: str | None = None


_PACKAGE_MANAGER_RENDERS: Mapping[PackageManager, _PackageManagerRender] = {
    "apt": _PackageManagerRender(
        distro="debian",
        cache_mounts=("/var/cache/apt", "/var/lib/apt"),
        # Remove APT's own cache-cleanup hook, which would empty the mounted
        # cache after every install.
        prelude="rm -f /etc/apt/apt.conf.d/docker-clean",
        # DEBIAN_FRONTEND is scoped to this layer (never an image-wide ENV) so
        # debconf cannot prompt.
        install=(
            "export DEBIAN_FRONTEND=noninteractive && apt-get update && "
            'apt-get install -y --no-install-recommends "$@"'
        ),
        update=(
            "export DEBIAN_FRONTEND=noninteractive && apt-get update && "
            "apt-get upgrade -y --no-install-recommends"
        ),
        cleanup="apt-get clean && rm -rf /var/lib/apt/lists/*",
    ),
    "dnf": _PackageManagerRender(
        distro="rhel",
        cache_mounts=("/var/cache/dnf",),
        install='dnf install -y "$@"',
        update="dnf upgrade -y",
        cleanup="dnf clean all",
        # DNF defaults to keepcache=False and deletes downloaded RPMs even when
        # their cache directory is a BuildKit mount.
        install_with_cache='dnf install -y --setopt=keepcache=True "$@"',
        update_with_cache="dnf upgrade -y --setopt=keepcache=True",
    ),
    "pacman": _PackageManagerRender(
        distro="arch",
        cache_mounts=("/var/cache/pacman/pkg",),
        # Arch's post-transaction hook clears the package cache, which would wipe
        # the mounted cache on every build.
        prelude="rm -f /usr/share/libalpm/hooks/package-cleanup.hook",
        install='pacman -Syu --needed --noconfirm "$@"',
        update="pacman -Syu --noconfirm",
        cleanup="pacman -Scc --noconfirm",
    ),
    "zypper": _PackageManagerRender(
        distro="opensuse",
        cache_mounts=("/var/cache/zypp",),
        # Zypper deletes downloaded RPMs unless each repository opts into package
        # caching. This rewrites /etc/zypp/repos.d, so the setting outlives the
        # layer: later zypper runs, and the built image, keep their downloads too.
        prelude="zypper --non-interactive modifyrepo --all --keep-packages",
        install='zypper --non-interactive install --no-recommends "$@"',
        update="zypper --non-interactive update",
        cleanup="zypper clean -a",
    ),
}


def _native_install_manager(
    layer: AptInstall | DnfInstall | PacmanInstall | ZypperInstall,
) -> PackageManager:
    """Return the package manager a native install layer uses, matching subclasses.

    Exact-type dict lookup would raise ``KeyError`` for a subclass of a public
    install layer, which pattern matching (and payload serialization) accept.
    """
    match layer:
        case AptInstall():
            return "apt"
        case DnfInstall():
            return "dnf"
        case PacmanInstall():
            return "pacman"
        case ZypperInstall():
            return "zypper"
        case _:
            assert_never(layer)


def _render_package_manager(
    manager: PackageManager,
    ctx: RenderContext,
    *,
    packages: tuple[str, ...] | None,
    no_cache: bool,
    cache_bust_arg: str | None,
) -> list[str]:
    """Render an install (with ``packages``) or a system update (``None``) as one atomic ``RUN``.

    ``no_cache`` and ``cache_bust_arg`` are system-update options: the install
    caller passes ``False`` and ``None`` because installs do not expose these
    update-only controls.
    """
    render = _PACKAGE_MANAGER_RENDERS[manager]
    if packages is None:
        comment = f'# system_update("{manager}"'
        if no_cache:
            comment += ", no_cache=True"
        if cache_bust_arg is not None:
            comment += f", cache_bust_arg={json.dumps(cache_bust_arg)}"
        comment += ")"
    else:
        pkgs_repr = ", ".join(f'"{package}"' for package in packages)
        comment = f"# {manager}_install({pkgs_repr})"
    mounts = (
        []
        if no_cache
        else [_cache_mount(target, ctx, root_only=True) for target in render.cache_mounts]
    )
    # Every native-manager cache is a root-only system path, so the mounts are
    # either all active (BuildKit) or all omitted (portable rendering, no_cache).
    cache_mounted = bool(mounts) and all(mounts)
    commands: list[str] = []
    if cache_bust_arg is not None:
        # Docker and BuildKit already include active in-stage ARG values in
        # subsequent RUN cache keys; this leading no-op makes that cache-bust
        # dependency explicit in the rendered RUN and avoids unused-ARG linter
        # warnings. The explicit ``/bin/sh -c`` exec form below keeps it
        # insulated from a custom SHELL.
        commands.append(f': "${{{cache_bust_arg}}}"')
    if cache_mounted and render.prelude:
        commands.append(render.prelude)
    command = render.update if packages is None else render.install
    if cache_mounted:
        cached_command = render.update_with_cache if packages is None else render.install_with_cache
        command = cached_command or command
    commands.append(command)
    if not cache_mounted:
        commands.append(render.cleanup)
    argv = ["/bin/sh", "-c", " && ".join(commands)]
    if packages is not None:
        argv.extend(("--", *packages))
    return [comment, _exec_run(mounts, argv)]


def _render_native_install(
    layer: AptInstall | DnfInstall | PacmanInstall | ZypperInstall, ctx: RenderContext
) -> list[str]:
    return _render_package_manager(
        _native_install_manager(layer),
        ctx,
        packages=layer.packages,
        no_cache=False,
        cache_bust_arg=None,
    )


def resolve_system_update_cache_bust_arg(layer: SystemUpdate, ctx: RenderContext) -> str | None:
    """Return the cache-bust ``ARG`` name once it is usable in the current ``RUN``.

    Shared by the eager :meth:`ImageSpec.apt_update` family and render-time
    ``SystemUpdate`` rendering, so a layer built directly obeys the same rules as
    one built through the fluent API. Returns ``None`` when no ARG was requested.
    """
    name = layer.cache_bust_arg
    if name is None:
        return None
    if name not in ctx.stage_args:
        if name in ctx.inherited_args:
            raise SpecValidationError(
                f"system_update cache_bust_arg {name!r} is declared with .arg() only in a "
                "parent stage. Buildah and classic Docker (buildkit=False) reset ARG scope "
                f"at FROM, so redeclare .arg({name!r}) in this stage before "
                f"{layer.manager}_update()."
            )
        raise SpecValidationError(
            f"system_update cache_bust_arg {name!r} is not declared in the current stage. "
            f"Declare .arg({name!r}) before {layer.manager}_update()."
        )
    if name in ctx.env_names:
        raise SpecValidationError(
            f"system_update cache_bust_arg {name!r} is shadowed by an active ENV of the same "
            "name: ENV overrides ARG inside RUN regardless of declaration order or expand, so "
            "the build ARG would never reach the update. Rename the ENV variable or the "
            "cache-bust ARG."
        )
    return name


def _render_system_update(layer: SystemUpdate, ctx: RenderContext) -> list[str]:
    cache_bust_arg = resolve_system_update_cache_bust_arg(layer, ctx)
    return _render_package_manager(
        layer.manager,
        ctx,
        packages=None,
        no_cache=layer.no_cache,
        cache_bust_arg=cache_bust_arg,
    )


def _render_apk_install(layer: ApkInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    cache_dir = "/var/cache/apk"
    cache_mount = _cache_mount(cache_dir, ctx, root_only=True)
    # ``apk add --no-cache`` sets APK_OPENF_NO_CACHE, which writes nothing to
    # /var/cache/apk and leaves the cache mount empty forever. Pointing apk at the
    # mount and letting it refresh its indexes fills the mount with indexes and
    # .apk files without adding them to the image layer.
    cache_args = ["--cache-dir", cache_dir, "--update-cache"] if cache_mount else ["--no-cache"]
    return [
        f"# apk_install({pkgs_repr})",
        _exec_run([cache_mount], ["apk", "add", *cache_args, *layer.packages]),
    ]


def _python_install_flags(layer: UvPipInstall | PipInstall, *, prerelease_flag: str) -> list[str]:
    """Render index and install flags in deterministic, priority-preserving order."""
    flags: list[str] = []
    if layer.index_url is not None:
        flags.extend(("--index-url", layer.index_url))
    for url in layer.extra_index_url:
        flags.extend(("--extra-index-url", url))
    for path in layer.find_links:
        flags.extend(("--find-links", path))
    if layer.no_deps:
        flags.append("--no-deps")
    if layer.no_build_isolation:
        flags.append("--no-build-isolation")
    if layer.pre:
        flags.append(prerelease_flag)
    return flags


def _render_uv_pip_install(layer: UvPipInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(json.dumps(package) for package in layer.packages)
    # A live BuildKit cache mount already persists uv's cache; ``--no-cache`` is
    # only correct when there is nowhere to cache (BuildKit disabled, or the
    # active user has no statically known home — a create_home=False account owns
    # no writable home, and an unknown numeric UID cannot own a mount).
    cache_target = _uv_cache_target(ctx)
    cache_mount = "" if cache_target is None else _cache_mount(cache_target, ctx)
    cache_args = [] if cache_mount else ["--no-cache"]
    # UV_LINK_MODE persists via ENV for subsequent layers (standard pattern).
    return [
        f"# uv_pip_install({pkgs_repr})",
        "ENV UV_LINK_MODE=copy",
        _exec_run(
            [cache_mount],
            [
                "uv",
                "pip",
                "install",
                *cache_args,
                *_python_install_flags(layer, prerelease_flag="--prerelease=allow"),
                *layer.packages,
            ],
        ),
    ]


def _render_uv_sync(
    layer: UvSync,
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[str]:
    """Render ``uv sync`` as one exec-form RUN with its cache and mount flags.

    The uv cache mount is derived from the active user's known home. A caller
    ``CacheMount`` on that same directory replaces the derived mount, so an
    explicit id, sharing mode, or ownership wins without a duplicate target. The
    derived mount is prepended while caller mounts keep their own indices, which
    is what lets a staged bind mount keep resolving its staged source path.

    ``no_cache=True`` skips implicit cache derivation so the shared
    ``cache_args`` branch emits exactly one ``--no-cache``. A caller
    ``CacheMount`` on the active user's uv cache directory would then be dead
    configuration, so it fails closed via the same mount-resolution check in
    both BuildKit and portable rendering.
    """
    resolved_mounts = _resolved_run_mounts(
        layer.mounts,
        ctx,
        pin_digest=pin_digest,
        resolved_digests=resolved_digests,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    cache = _resolve_home_cache_mount(
        _UV_CACHE_REL_PATH,
        ctx,
        resolved_mounts,
        derive=not layer.no_cache,
    )
    if layer.no_cache and cache.caller_override:
        raise SpecValidationError(
            f"uv_sync(no_cache=True) conflicts with the CacheMount on "
            f"{cache.target!r}: --no-cache disables uv's persistent "
            "cache, so the mount would never be used. Remove that mount "
            "or drop no_cache=True."
        )

    cache_dir = cache.mounted_target
    cache_args = (
        ["--link-mode=copy", "--cache-dir", cache_dir] if cache_dir is not None else ["--no-cache"]
    )
    args = ["uv", "sync", *cache_args]
    if layer.frozen:
        args.append("--frozen")
    elif layer.locked:
        args.append("--locked")
    else:
        # Always name editable lockfile mode explicitly so image-level
        # UV_LOCKED / UV_FROZEN environment variables cannot override locked=False.
        args.extend(("--no-locked", "--no-frozen"))
    if layer.no_dev:
        args.append("--no-dev")
    if layer.no_install_project:
        args.append("--no-install-project")
    if layer.no_install_workspace:
        args.append("--no-install-workspace")
    if layer.no_editable:
        args.append("--no-editable")
    if layer.compile_bytecode:
        args.append("--compile-bytecode")
    if layer.active:
        args.append("--active")
    for name in layer.group:
        args.extend(("--group", name))
    for name in layer.only_group:
        args.extend(("--only-group", name))
    for name in layer.no_group:
        args.extend(("--no-group", name))
    for name in layer.extra:
        args.extend(("--extra", name))
    if layer.all_extras:
        args.append("--all-extras")
    for name in layer.package:
        args.extend(("--package", name))
    if layer.all_packages:
        args.append("--all-packages")

    mounts_comment = _run_mounts_comment(
        layer.mounts,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    flags = [flag for _, flag in resolved_mounts if flag]
    if cache.flag:
        flags.insert(0, cache.flag)
    return [f"{_uv_sync_comment(layer)}{mounts_comment}", _exec_run(flags, args)]


def _uv_sync_comment(layer: UvSync) -> str:
    """Format the ``uv_sync`` annotation with only the options that change it."""
    params: list[str] = []
    if layer.frozen:
        params.append("frozen=True")
    elif not layer.locked:
        params.append("locked=False")
    if layer.no_dev:
        params.append("no_dev=True")
    if layer.no_install_project:
        params.append("no_install_project=True")
    if layer.no_install_workspace:
        params.append("no_install_workspace=True")
    if layer.no_editable:
        params.append("no_editable=True")
    if layer.no_cache:
        params.append("no_cache=True")
    if layer.compile_bytecode:
        params.append("compile_bytecode=True")
    if layer.active:
        params.append("active=True")
    if layer.group:
        params.append(f"group={json.dumps(list(layer.group))}")
    if layer.only_group:
        params.append(f"only_group={json.dumps(list(layer.only_group))}")
    if layer.no_group:
        params.append(f"no_group={json.dumps(list(layer.no_group))}")
    if layer.extra:
        params.append(f"extra={json.dumps(list(layer.extra))}")
    if layer.all_extras:
        params.append("all_extras=True")
    if layer.package:
        params.append(f"package={json.dumps(list(layer.package))}")
    if layer.all_packages:
        params.append("all_packages=True")
    return f"# uv_sync({', '.join(params)})"


def _render_pip_install(layer: PipInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(json.dumps(package) for package in layer.packages)
    # ``--no-cache-dir`` would defeat an active BuildKit cache mount, so it is
    # only emitted when no mount persists pip's cache.
    cache_mount = _home_cache_mount(".cache/pip", ctx)
    cache_args = [] if cache_mount else ["--no-cache-dir"]
    return [
        f"# pip_install({pkgs_repr})",
        _exec_run(
            [cache_mount],
            [
                "pip",
                "install",
                *cache_args,
                *_python_install_flags(layer, prerelease_flag="--pre"),
                *layer.packages,
            ],
        ),
    ]


def format_directive_value(
    value: str,
    *,
    expand: bool,
    quote_empty: bool = False,
    always_quote: bool = False,
) -> str:
    """Format an ``ENV``, ``ARG``, or ``LABEL`` value, double-quoting when needed.

    Route values containing whitespace, double or single quotes, backslashes, or
    literal dollar signs (when ``expand=False``) through the double-quoted branch
    (or always quote when ``always_quote=True``). Docker's Dockerfile parser
    treats unquoted ``'`` as a quoting delimiter, so double-quoting preserves
    apostrophes literally without escaping them.
    """
    needs_quote = (
        always_quote
        or (quote_empty and value == "")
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
        formatted = format_directive_value(v, expand=layer.expand)
        lines.append(f"ENV {k}={formatted}")
    return lines


def render_global_arg(arg: Arg) -> str:
    """Render one file-global ``ARG`` prelude line, without a generated annotation.

    The prelude is a declaration shared by the whole Dockerfile rather than a
    layer in a stage, so it never carries the ``# arg(...)`` annotation the
    in-stage layer emits. ``$`` escaping and quoting match an in-stage ``ARG``
    with the same ``default`` and ``expand``.
    """
    if arg.default is None:
        return f"ARG {arg.name}"
    formatted = format_directive_value(arg.default, expand=arg.expand, quote_empty=True)
    return f"ARG {arg.name}={formatted}"


def _render_arg(layer: Arg) -> list[str]:
    if layer.default is None:
        return [f'# arg("{layer.name}")', render_global_arg(layer)]
    comment = f'# arg("{layer.name}", {json.dumps(layer.default)})'
    return [comment, render_global_arg(layer)]


def _render_label(layer: Label) -> list[str]:
    lines = [f"# label({json.dumps(dict(layer.labels))})"]
    for k, v in layer.labels.items():
        formatted = format_directive_value(v, expand=layer.expand, always_quote=True)
        lines.append(f"LABEL {k}={formatted}")
    return lines


def _resolved_run_mounts(
    mounts: Sequence[RunMount],
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[tuple[RunMount, str]]:
    """Pair every mount with its rendered flag, keeping omitted mounts as ``""``.

    A mount can be omitted from the output (a cache mount for an unknown non-root
    user, any BuildKit mount in portable output), so a caller that needs to know
    which mounts are actually active reads this instead of re-deriving the
    ownership and BuildKit rules.
    """
    return [
        (
            mount,
            _run_mount_flag(
                mount,
                ctx,
                pin_digest=pin_digest,
                resolved_digests=resolved_digests,
                canonical_source=canonical_source,
                staged_source=(
                    staged_bind_sources.get(index) if staged_bind_sources is not None else None
                ),
            ),
        )
        for index, mount in enumerate(mounts)
    ]


def _run_mount_flags(
    mounts: Sequence[RunMount],
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[str]:
    """Resolve active ``--mount=...`` flags for a ``RUN`` layer."""
    return [
        flag
        for _, flag in _resolved_run_mounts(
            mounts,
            ctx,
            pin_digest=pin_digest,
            resolved_digests=resolved_digests,
            canonical_source=canonical_source,
            staged_bind_sources=staged_bind_sources,
        )
        if flag
    ]


def _run_mount_prefix(
    mounts: Sequence[RunMount],
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> str:
    """Format active ``--mount=...`` flags as a leading prefix for shell-form ``RUN``."""
    return "".join(
        f"{flag} "
        for flag in _run_mount_flags(
            mounts,
            ctx,
            pin_digest=pin_digest,
            resolved_digests=resolved_digests,
            canonical_source=canonical_source,
            staged_bind_sources=staged_bind_sources,
        )
    )


def _mount_comment(
    mount: RunMount, *, canonical_source: bool, staged_source: str | None = None
) -> str:
    """Format one mount as a constructor-style annotation for a layer comment.

    Only the fields that distinguish the mount are shown, in a stable, readable
    order; defaults are omitted except the cache sharing mode, which the
    rendered flag always states. The annotation stays compact, deterministic,
    and readable next to the directive. A host bind renders the staged context
    path when building, otherwise its canonical source when the caller asked
    for host-independent output, otherwise the path the caller wrote, plus its
    ``ignore`` patterns because they change what the command sees. Stage mounts
    name their stage rather than repr the ``StageSpec``, and no host
    ``context_dir`` or secret value can reach the comment.
    """
    match mount:
        case CacheMount():
            params = [
                f"target={json.dumps(mount.target)}",
                f"sharing={json.dumps(mount.sharing)}",
            ]
            if mount.id is not None:
                params.append(f"id={json.dumps(mount.id)}")
            if mount.uid is not None:
                params.append(f"uid={mount.uid}")
            if mount.gid is not None:
                params.append(f"gid={mount.gid}")
            if mount.mode is not None:
                params.append(f"mode={json.dumps(mount.mode)}")
            return f"CacheMount({', '.join(params)})"
        case SecretMount():
            params = [f"id={json.dumps(mount.id)}"]
            if mount.target is not None:
                params.append(f"target={json.dumps(mount.target)}")
            if mount.required:
                params.append("required=True")
            if mount.mode is not None:
                params.append(f"mode={json.dumps(mount.mode)}")
            if mount.uid is not None:
                params.append(f"uid={mount.uid}")
            if mount.gid is not None:
                params.append(f"gid={mount.gid}")
            return f"SecretMount({', '.join(params)})"
        case BindMount():
            params = [f"target={json.dumps(mount.target)}"]
            if mount.from_stage is not None:
                params.append(f"from_stage={json.dumps(mount.from_stage.name)}")
            elif mount.from_image is not None:
                params.append(f"from_image={json.dumps(mount.from_image)}")
            source = _bind_mount_source(
                mount, canonical_source=canonical_source, staged_source=staged_source
            )
            if source is not None:
                params.append(f"source={json.dumps(source)}")
            if mount.ignore:
                params.append(f"ignore={json.dumps(list(mount.ignore))}")
            if mount.rw:
                params.append("rw=True")
            return f"BindMount({', '.join(params)})"
        case _:
            assert_never(mount)


def _run_mounts_comment(
    mounts: Sequence[RunMount],
    *,
    canonical_source: bool,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> str:
    """Format the `` mounts=[...]`` suffix for a ``RUN`` layer comment.

    An empty mount tuple adds no suffix, which leaves every existing comment and
    canonical hash for an unmounted ``RUN`` byte-for-byte unchanged. A staged
    bind source replaces the host path so a build Dockerfile never names the
    caller's filesystem.
    """
    if not mounts:
        return ""
    summaries = ", ".join(
        _mount_comment(
            mount,
            canonical_source=canonical_source,
            staged_source=(
                staged_bind_sources.get(index) if staged_bind_sources is not None else None
            ),
        )
        for index, mount in enumerate(mounts)
    )
    return f" mounts=[{summaries}]"


def _render_run_commands(
    layer: RunCommands,
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[str]:
    cmds_repr = ", ".join(json.dumps(cmd) for cmd in layer.commands)
    chained = " && ".join(layer.commands)
    prefix = _run_mount_prefix(
        layer.mounts,
        ctx,
        pin_digest=pin_digest,
        resolved_digests=resolved_digests,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    mounts_comment = _run_mounts_comment(
        layer.mounts,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    return [f"# run_commands({cmds_repr}){mounts_comment}", f"RUN {prefix}{chained}"]


def _heredoc_delimiter(script: str) -> str:
    """Choose a heredoc delimiter no script line can terminate the heredoc with.

    BuildKit ends a heredoc on a line matching the delimiter, so a body that
    carries ``EOF`` would truncate the script and hand the remaining lines to
    the builder as Dockerfile instructions. The set of used lines is built in a
    single pass; the suffixed search only runs for colliding scripts.
    """
    used = {line.strip() for line in script.split("\n")}
    delimiter = "EOF"
    suffix = 1
    while delimiter in used:
        delimiter = f"EOF_{suffix}"
        suffix += 1
    return delimiter


def _heredoc(script: str, interpreter: str) -> str:
    """Render the quoted heredoc that carries ``script``.

    The delimiter is quoted so the builder leaves ``$VAR`` inside the body
    literal, and it is chosen so no script line can close the heredoc early.
    """
    delimiter = _heredoc_delimiter(script)
    return f"<<'{delimiter}'{interpreter}\n{script}{delimiter}"


def _render_run_script(
    layer: RunScript,
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[str]:
    """Render a multiline script as a BuildKit heredoc or its portable equivalent.

    BuildKit appends the heredoc body to the instruction: with no interpreter it
    becomes the final argument of the active ``SHELL`` argv (``/bin/sh -c`` by
    default), and with an explicit ``shell=`` the body reaches that process on
    stdin. The classic builder has no heredoc syntax, so portable rendering hands
    the same text to the active shell through exec form: either the script
    itself as the ``-c`` argument, or the heredoc expression plus interpreter,
    which keeps both backends on the interpreter the caller named.
    """
    if layer.shell is None:
        comment = "# run_script()"
        interpreter = ""
    else:
        comment = f"# run_script(shell={json.dumps(list(layer.shell))})"
        interpreter = f" {shlex.join(layer.shell)}"
    comment += _run_mounts_comment(
        layer.mounts,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    if ctx.buildkit:
        mount_prefix = _run_mount_prefix(
            layer.mounts,
            ctx,
            pin_digest=pin_digest,
            resolved_digests=resolved_digests,
            canonical_source=canonical_source,
            staged_bind_sources=staged_bind_sources,
        )
        return [comment, f"RUN {mount_prefix}{_heredoc(layer.script, interpreter)}"]
    mount_flags = _run_mount_flags(
        layer.mounts,
        ctx,
        pin_digest=pin_digest,
        resolved_digests=resolved_digests,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    active_shell = [*(ctx.shell or ("/bin/sh", "-c"))]
    if layer.shell is None:
        return [comment, _exec_run(mount_flags, [*active_shell, layer.script])]
    return [comment, _exec_run(mount_flags, [*active_shell, _heredoc(layer.script, interpreter)])]


def _render_workdir(layer: Workdir) -> list[str]:
    return [f'# workdir("{layer.path}")', f"WORKDIR {layer.path}"]


def resolve_chown_uid_gid(layer: Chown, ctx: RenderContext) -> tuple[int, int]:
    """Resolve the uid/gid a ``chown`` layer applies, honouring the active user."""
    if layer.uid is not None and layer.gid is not None:
        return (
            validate_int(layer.uid, field="chown uid", min_value=0, max_value=MAX_UID_GID),
            validate_int(layer.gid, field="chown gid", min_value=0, max_value=MAX_UID_GID),
        )
    if not ctx.has_selected_user:
        if ctx.known_users or ctx.known_uids:
            reuse_hint = (
                ' An account created with on_conflict="reuse" must use its numeric uid:gid.'
                if ctx.reuse_aliases
                else ""
            )
            raise SpecValidationError(
                f'chown("{layer.path}"): root is still active because the preceding .user() '
                "call used switch=False. Call .switch_user(<name or numeric uid:gid>) to "
                "activate the account before .chown(), or pass uid= and gid= explicitly."
                f"{reuse_hint}"
            )
        raise SpecValidationError(
            f'chown("{layer.path}"): no preceding .user() or .switch_user() layer. '
            f"Add .user() or .switch_user() before .chown(), or pass uid= and gid= "
            f"explicitly."
        )
    if ctx.uid is None or ctx.gid is None:
        if ctx.uid is None and ctx.gid is None:
            unknown = "uid and gid"
        elif ctx.uid is None:
            unknown = "uid"
        else:
            unknown = "gid"
        raise SpecValidationError(
            f'chown("{layer.path}"): the active user {ctx.user_directive!r} has no '
            f"statically known numeric {unknown}. Pass uid= and gid= to .chown(), "
            f"or switch with a numeric uid:gid."
        )
    return (
        validate_int(
            ctx.uid, field="chown uid (from active user)", min_value=0, max_value=MAX_UID_GID
        ),
        validate_int(
            ctx.gid, field="chown gid (from active user)", min_value=0, max_value=MAX_UID_GID
        ),
    )


def _render_chown(layer: Chown, ctx: RenderContext) -> list[str]:
    """Render chown with USER root sandwich when non-root user is active."""
    uid, gid = resolve_chown_uid_gid(layer, ctx)
    path = layer.path
    source = " from active user" if layer.uid is None and layer.gid is None else ""
    lines: list[str] = [f'# chown("{path}") — resolved to uid={uid}, gid={gid}{source}']

    if not ctx.is_root:
        lines.append("USER root")
        lines.append(_posix_run(f"mkdir -p {path} && chown -R {uid}:{gid} {path}", ctx))
        lines.append(f"USER {ctx.user_directive}")
    else:
        lines.append(_posix_run(f"mkdir -p {path} && chown -R {uid}:{gid} {path}", ctx))
    return lines


def _render_switch_user(layer: SwitchUser) -> list[str]:
    return [f'# switch_user("{layer.user}")', f"USER {layer.user}"]


def _user_comment(layer: User) -> str:
    comment = f'# user(uid={layer.uid}, gid={layer.gid}, name="{layer.name}"'
    if not layer.create_home:
        comment += ", create_home=False"
    if layer.home is not None:
        comment += f", home={json.dumps(layer.home)}"
    if layer.shell is not None:
        comment += f", shell={json.dumps(layer.shell)}"
    if layer.switch is False:
        comment += ", switch=False"
    elif layer.switch == "name":
        comment += ', switch="name"'
    if layer.system:
        comment += ", system=True"
    if layer.on_conflict != "error":
        comment += f", on_conflict={json.dumps(layer.on_conflict)}"
    return comment + ")"


def _reuse_emits_env_home(layer: User, ctx: RenderContext) -> bool:
    """A direct reuse emits ``ENV HOME`` only when no ``ENV HOME`` is active."""
    return layer.on_conflict == "reuse" and layer.switch is not False and not ctx.env_home_set


def _render_user(layer: User, ctx: RenderContext) -> list[str]:
    """Render user creation using distro-specific commands from DistroProfile.

    A non-system account keeps the legacy templates byte-for-byte. A system
    account renders the profile's pure creation commands wrapped in pure-POSIX
    existence checks, and fails closed when the profile cannot express them.
    ``on_conflict="reuse"`` renders the fail-closed collision preflight instead
    of the unconditional creation templates.
    """
    distro = "alpine" if layer.alpine else (ctx.distro or ctx.inferred_distro)
    profile = get_profile(distro)
    if layer.on_conflict == "reuse":
        return _render_reuse_user(layer, ctx, profile, distro)
    if layer.system:
        return _render_system_user(layer, ctx, profile, distro)
    return _render_legacy_user(layer, ctx, profile, distro)


def _render_legacy_user(
    layer: User, ctx: RenderContext, profile: DistroProfile, distro: str | None
) -> list[str]:
    """Render a conventional account through the legacy distro templates."""
    name = layer.name
    uid = layer.uid
    gid = layer.gid
    group_cmd = profile.group_add.format(gid=gid, name=name)

    if layer.create_home and layer.home is None and layer.shell is None:
        user_cmd = profile.user_add.format(uid=uid, gid=gid, name=name)
    else:
        template = (
            profile.user_add_create_home if layer.create_home else profile.user_add_no_create_home
        )
        if template is None:
            raise SpecValidationError(
                f"distro {distro or 'debian'!r} does not support custom user options "
                "(create_home, home, shell); define user_add_create_home and "
                "user_add_no_create_home on its DistroProfile"
            )
        home = layer.effective_home
        home_parent = posixpath.dirname(normalize_abs_path(home))
        shell_arg = f" -s {layer.shell}" if layer.shell is not None else ""
        user_cmd = template.format(
            user_exists=build_user_exists_check(
                name=name,
                uid=uid,
                gid=gid,
                home=home,
                shell=layer.shell,
                create_home=layer.create_home,
            ),
            uid=uid,
            gid=gid,
            name=name,
            home=home,
            home_parent=home_parent,
            shell_arg=shell_arg,
        )
    lines = [_user_comment(layer), _posix_run(f"{group_cmd} && {user_cmd}", ctx)]
    if (directive := layer.user_directive) is not None:
        lines.append(f"USER {directive}")
    return lines


def _render_system_user(
    layer: User, ctx: RenderContext, profile: DistroProfile, distro: str | None
) -> list[str]:
    """Render a system account from the profile's pure creation commands."""
    commands: UserCreationCommands = resolve_user_creation_commands(
        profile,
        distro=distro or "debian",
        create_home=layer.create_home,
        system=True,
    )
    name = layer.name
    uid = layer.uid
    gid = layer.gid
    home = layer.effective_home
    home_parent = posixpath.dirname(normalize_abs_path(home))
    shell_arg = f" -s {layer.shell}" if layer.shell is not None else ""
    system_arg = commands.system_arg

    group_cmd = (
        f"if ! {build_group_exists_check(name=name, gid=gid)}; then "
        f"{commands.group_add.format(system_arg=system_arg, gid=gid, name=name)}; fi"
    )
    create_cmd = commands.user_add.format(
        system_arg=system_arg,
        uid=uid,
        gid=gid,
        name=name,
        group_name=name,
        home=home,
        shell_arg=shell_arg,
    )
    user_exists = build_user_exists_check(
        name=name,
        uid=uid,
        gid=gid,
        home=home,
        shell=layer.shell,
        create_home=layer.create_home,
    )
    if layer.create_home:
        user_cmd = (
            f"if ! {user_exists}; then mkdir -p {home_parent} && {create_cmd} "
            f"&& [ -d {home} ] && chown {uid}:{gid} {home}; fi"
        )
    else:
        user_cmd = f"if ! {user_exists}; then {create_cmd}; fi"
    lines = [_user_comment(layer), _posix_run(f"{group_cmd} && {user_cmd}", ctx)]
    if (directive := layer.user_directive) is not None:
        lines.append(f"USER {directive}")
    return lines


def _render_reuse_user(
    layer: User, ctx: RenderContext, profile: DistroProfile, distro: str | None
) -> list[str]:
    """Render an existing-account reuse through the pure-POSIX collision preflight."""
    setup = build_reuse_user_setup(
        profile,
        distro=distro or "debian",
        name=layer.name,
        uid=layer.uid,
        gid=layer.gid,
        home=layer.effective_home,
        shell=layer.shell,
        create_home=layer.create_home,
        system=layer.system,
    )
    lines = [_user_comment(layer), _posix_run(setup, ctx)]
    if (directive := layer.user_directive) is not None:
        lines.append(f"USER {directive}")
        if _reuse_emits_env_home(layer, ctx):
            home = format_directive_value(layer.effective_home, expand=False)
            lines.append(f"ENV HOME={home}")
    return lines


def _render_entrypoint(layer: Entrypoint) -> list[str]:
    if layer.commands is None:
        return ["# entrypoint(None)"]
    # json.dumps each element so a newline in a command can't break out of the
    # comment into a live directive (the ENTRYPOINT line itself is exec-form).
    cmds_repr = ", ".join(json.dumps(c) for c in layer.commands)
    return [f"# entrypoint([{cmds_repr}])", f"ENTRYPOINT {json.dumps(list(layer.commands))}"]


def _render_expose(layer: Expose) -> list[str]:
    ports_repr = ", ".join(str(p) for p in layer.ports)
    return [f"# expose({ports_repr})", f"EXPOSE {' '.join(str(p) for p in layer.ports)}"]


def _render_cmd(layer: Cmd) -> list[str]:
    if layer.commands is None:
        return ["# cmd(None)"]
    cmds_repr = ", ".join(json.dumps(c) for c in layer.commands)
    return [f"# cmd([{cmds_repr}])", f"CMD {json.dumps(list(layer.commands))}"]


def _render_volume(layer: Volume) -> list[str]:
    paths_repr = ", ".join(json.dumps(p) for p in layer.paths)
    return [f"# volume({paths_repr})", f"VOLUME {json.dumps(list(layer.paths))}"]


def _render_stopsignal(layer: Stopsignal) -> list[str]:
    return [f"# stopsignal({json.dumps(layer.signal)})", f"STOPSIGNAL {layer.signal}"]


def _render_shell(layer: Shell) -> list[str]:
    commands = json.dumps(list(layer.commands))
    return [f"# shell({commands})", f"SHELL {commands}"]


def _render_healthcheck(layer: Healthcheck) -> list[str]:
    if layer.cmd is None:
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
            flags.append(f"{flag_name}={val}")
            comment_opts.append(f'{kw_name}="{val}"')

    if layer.retries is not None:
        flags.append(f"--retries={layer.retries}")
        comment_opts.append(f"retries={layer.retries}")

    if isinstance(layer.cmd, tuple):
        cmds_repr = ", ".join(json.dumps(c) for c in layer.cmd)
        cmd_repr = f"[{cmds_repr}]"
        cmd_part = f"CMD {json.dumps(list(layer.cmd))}"
    else:
        cmd_repr = json.dumps(layer.cmd)
        cmd_part = f"CMD {layer.cmd}"

    comment_args = ", ".join([cmd_repr, *comment_opts])
    directive = f"HEALTHCHECK {' '.join(flags)} {cmd_part}" if flags else f"HEALTHCHECK {cmd_part}"
    return [f"# healthcheck({comment_args})", directive]


def _format_copy_parts(
    src: str | tuple[str, ...],
    dest: str,
    chown: str | None,
    chmod: str | None,
    *,
    parents: bool = False,
    expand: bool = False,
) -> tuple[str, str, str]:
    """Format already-validated COPY sources, flags, and comment args.

    Emits flags in canonical order: ``--parents``, ``--chown``, ``--chmod``.
    ``expand`` only annotates the generated comment; the source tokens stay
    verbatim because BuildKit applies variable expansion to them itself.
    """
    raw_srcs = (src,) if isinstance(src, str) else src
    srcs_str = " ".join(raw_srcs)
    src_repr = f'"{raw_srcs[0]}"' if isinstance(src, str) else json.dumps(list(raw_srcs))
    flags = "--parents " if parents else ""
    comment_opts = ", parents=True" if parents else ""
    if chown is not None:
        flags += f"--chown={chown} "
        comment_opts += f', chown="{chown}"'
    if chmod is not None:
        flags += f"--chmod={chmod} "
        comment_opts += f', chmod="{chmod}"'
    if expand:
        comment_opts += ", expand=True"
    return srcs_str, flags, f'{src_repr}, "{dest}"{comment_opts}'


def _copy_src_tokens(layer: Copy, *, canonical: bool = False) -> tuple[str, ...]:
    """Return the source tokens a ``COPY`` directive carries for ``layer``.

    Auto-hashed sources name real files, so glob metacharacters in them are
    literal and get escaped for Docker; an explicit-``content_hash=`` source is a
    pattern and stays verbatim so glob semantics survive. ``canonical`` selects
    the host-path-independent spelling used for hashing instead of the path the
    caller wrote.
    """
    src = layer.canonical_src if canonical else layer.src
    tokens = (src,) if isinstance(src, str) else src
    if not layer.auto_hashed:
        return tokens
    return tuple(escape_copy_literal(token) for token in tokens)


def _render_copy(
    layer: Copy,
    *,
    canonical_copy_sources: bool = False,
    staged_sources: Sequence[str] | None = None,
) -> list[str]:
    """Render a ``COPY`` layer, optionally by canonical or staged source identity."""
    source = layer.canonical_src if canonical_copy_sources else layer.src
    _, copy_flags, comment_args = _format_copy_parts(
        source, layer.dest, layer.chown, layer.chmod, parents=layer.parents
    )
    if staged_sources is not None:
        if len(staged_sources) != len(layer.src_paths):
            raise ValueError(
                f"Expected {len(layer.src_paths)} staged sources for COPY, got {len(staged_sources)}"
            )
        # Staged names are real files inside the build context, so any glob
        # metacharacter in them is literal and must be escaped for Docker.
        sources = " ".join(escape_copy_literal(token) for token in staged_sources)
    else:
        sources = " ".join(_copy_src_tokens(layer, canonical=canonical_copy_sources))
    return [
        f"# copy({comment_args})",
        f"COPY {copy_flags}{sources} {layer.dest}",
    ]


def _render_copy_from_stage(layer: CopyFromStage) -> list[str]:
    srcs_str, copy_flags, comment_args = _format_copy_parts(
        layer.src, layer.dest, layer.chown, layer.chmod, expand=layer.expand
    )
    return [
        f'# copy_from_stage("{layer.stage_name}", {comment_args})',
        f"COPY --from={layer.stage_name} {copy_flags}{srcs_str} {layer.dest}",
    ]


def _render_copy_from_image(
    spec: ImageSpec,
    layer: CopyFromImage,
    *,
    resolved_digests: Mapping[str, str] | None = None,
) -> list[str]:
    image = layer.image
    from_ref = _pinned_image_ref(
        image,
        pin_digest=spec.pin_digest,
        resolved_digests=resolved_digests,
        field="copy_from_image image",
    )
    srcs_str, copy_flags, comment_args = _format_copy_parts(
        layer.src, layer.dest, layer.chown, layer.chmod, expand=layer.expand
    )
    return [
        f'# copy_from_image("{image}", {comment_args})',
        f"COPY --from={from_ref} {copy_flags}{srcs_str} {layer.dest}",
    ]


def _render_nvm_install(layer: NvmInstall, ctx: RenderContext) -> list[str]:
    version = layer.version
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
    nvm_cmd = (
        f'mkdir -p "{nvm_dir}" "{bin_dir}" && export NVM_DIR="{nvm_dir}" '
        f"&& curl -o- {_nvm_install_script()} | bash "
        f'&& . "$NVM_DIR/nvm.sh" '
        f"&& nvm install {version} "
        f"&& nvm alias default {version} "
        f"&& npm config set prefix {npm_prefix} "
        f'&& NODE_DIR="$(dirname "$(command -v node)")" '
        f'&& ln -sf "$NODE_DIR/node" "{bin_dir}/node" '
        f'&& ln -sf "$NODE_DIR/npm" "{bin_dir}/npm" '
        f'&& ln -sf "$NODE_DIR/npx" "{bin_dir}/npx"'
    )
    return [
        f'# nvm_install("{version}")',
        _exec_run([], ["/bin/bash", "-o", "pipefail", "-c", nvm_cmd]),
        f"ENV NVM_DIR={nvm_dir}",
        *path_env,
    ]


def _render_npm_install(layer: NpmInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    return [
        f"# npm_install({pkgs_repr})",
        _exec_run(
            [_home_cache_mount(_NPM_CACHE_REL_PATH, ctx)],
            ["npm", "install", "-g", *layer.packages],
        ),
    ]


def _global_package_spec(name: str, version: str | None) -> str:
    """Pin a bootstrapped package manager to ``name@version`` when a pin is given."""
    return name if version is None else f"{name}@{version}"


def _pnpm_global_bin_dir_args(pnpm_bin: str, version: str | None) -> list[str]:
    """Name pnpm's global bin directory when the manager release is pinned.

    pnpm releases before 11 install global binaries into ``PNPM_HOME`` itself and
    later ones into ``PNPM_HOME/bin``, so a pin can select either layout. Naming
    the directory the emitted ``PATH`` already carries keeps one documented
    location for every pinned release. The override is scoped to the ``add``
    command, so the rest of the image keeps pnpm's own defaults.
    """
    if version is None:
        return []
    return [f"--config.global-bin-dir={pnpm_bin}"]


def _render_pnpm_install(layer: PnpmInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    # pnpm refuses `add -g` unless PNPM_HOME is set and its bin dir is on
    # PATH. Root uses /opt/pnpm so a later non-root .user() can traverse it;
    # non-root installs under its own writable home directory.
    pnpm_home = "/opt/pnpm" if ctx.is_root else f"{ctx.home}/.local/share/pnpm"
    pnpm_bin = f"{pnpm_home}/bin"
    store_target = _home_cache_target(_PNPM_STORE_REL_PATH, ctx)
    cache_mount = _home_cache_mount(_PNPM_STORE_REL_PATH, ctx)
    # Name the store directory explicitly when BuildKit mounts it, because
    # PNPM_HOME=/opt/pnpm would otherwise move the store out of the mount and
    # into the image layer. Disable the global virtual store alongside it so
    # pnpm >= 11 keeps global package files inside PNPM_HOME rather than
    # symlinking them into the BuildKit cache mount (which unmounts after RUN).
    store_args = (
        ["--store-dir", store_target, "--config.enable-global-virtual-store=false"]
        if cache_mount and store_target is not None
        else []
    )
    # BuildKit creates missing parent directories of a cache mount as root,
    # leaving non-root PNPM_HOME unwritable by the active user unless the
    # directory tree already exists before the mounted RUN executes.
    prepare_dirs = (
        [_exec_run([], ["mkdir", "-p", pnpm_bin])] if not ctx.is_root and cache_mount else []
    )
    # Split: install pnpm itself, then add packages with the pnpm store cache.
    return [
        f"# pnpm_install({pkgs_repr})",
        *_pnpm_bootstrap_lines(pnpm_home, layer.pnpm_version, ctx=ctx),
        *prepare_dirs,
        _exec_run(
            [cache_mount],
            [
                "pnpm",
                "add",
                "-g",
                *_pnpm_global_bin_dir_args(pnpm_bin, layer.pnpm_version),
                *store_args,
                *layer.packages,
            ],
        ),
    ]


# Derive the pnpm release from an image-local ``package.json`` and install it.
#
# Runs as one shell-free ``node -e`` command so the manifest path and the install
# prefix reach the script as literal argv entries. The script reads the manifest
# the image carries, rejects anything but an exact ``pnpm@<semver>`` release
# before touching npm, then installs that release and checks the binary reports
# the same version. The install derives its npm command and flags directly from
# ``_NPM_GLOBAL_INSTALL_ARGS``, so both release sources render the same quiet
# bootstrap. Corepack's ``+sha256``/``+sha512`` integrity suffix is
# syntax-checked and stripped: npm resolves by version and enforces the
# packument integrity itself. The two environment overrides stop npm's package
# manager version management and pnpm's own mismatch check from rejecting the
# release this script just installed. Validation diagnostics never echo the
# packageManager value because an invalid URL can carry registry credentials.
_PNPM_PACKAGE_JSON_SCRIPT: Final[str] = " ".join(
    (
        "const fs = require('fs');",
        "const path = require('path');",
        "const { execFileSync } = require('child_process');",
        "const pkgPath = process.argv[1];",
        "const prefix = process.argv[2] || '';",
        "const fail = (message) => { console.error('pnpm_setup: ' + pkgPath + ': ' + message);"
        " process.exit(1); };",
        "let raw;",
        "try { raw = fs.readFileSync(pkgPath, 'utf8'); }"
        " catch (err) { fail('cannot read package.json: ' + err.message); }",
        "if (raw.charCodeAt(0) === 0xfeff) { raw = raw.slice(1); }",
        "let manifest;",
        "try { manifest = JSON.parse(raw); } catch (err) { fail('invalid JSON: ' + err.message); }",
        "if (manifest === null || typeof manifest !== 'object' || Array.isArray(manifest))"
        " { fail('expected a JSON object'); }",
        "const packageManager = manifest.packageManager;",
        "if (typeof packageManager !== 'string')"
        " { fail('expected a string packageManager field'); }",
        r"const match = /^pnpm@((?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
        r"(?:-(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
        r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?"
        r")(?:\+sha256\.[0-9a-f]{64}|\+sha512\.[0-9a-f]{128})?$/.exec(packageManager);",
        "if (!match || match[0] !== packageManager)"
        " { fail('unsupported packageManager; expected an exact pnpm@<semver> release'); }",
        "const version = match[1];",
        f"execFileSync({json.dumps(_NPM_GLOBAL_INSTALL_ARGS[0])},"
        f" [...{json.dumps(list(_NPM_GLOBAL_INSTALL_ARGS[1:]))},"
        " ...(prefix ? ['--prefix', prefix] : []), 'pnpm@' + version], { stdio: 'inherit' });",
        "const launcher = prefix ? path.join(prefix, 'bin', 'pnpm') : 'pnpm';",
        "const installed = execFileSync(launcher, ['--version'], { encoding: 'utf8',"
        " env: { ...process.env, npm_config_manage_package_manager_versions: 'false',"
        " pnpm_config_pm_on_fail: 'ignore' } }).trim();",
        "if (installed !== version)"
        " { fail(launcher + ' reports ' + JSON.stringify(installed) + ', expected ' + version); }",
    )
)


def _pnpm_bootstrap_lines(
    pnpm_home: str,
    version: str | None,
    *,
    ctx: RenderContext,
    install_prefix: str | None = None,
    extra_path_dirs: Sequence[str] = (),
    package_json: str | None = None,
) -> list[str]:
    """Render the npm bootstrap and environment that make pnpm usable.

    ``install_prefix`` names where npm places pnpm and its launcher, which is what
    lets a non-root user install outside the image's root-owned global prefix.
    ``extra_path_dirs`` follow pnpm's own ``bin`` directory on ``PATH``, for
    ``PNPM_HOME`` itself (where pnpm releases before 11 place global binaries)
    and the ``{home}/.local/bin`` an explicit ``--prefix`` install writes the
    launcher to. BuildKit mounts the active user's npm cache on the bootstrap
    ``RUN`` when that home and ownership are statically known, keeping npm's
    ``_cacache`` out of the image layer.

    ``version`` pins the release to install. ``package_json`` instead derives it
    inside the build from a manifest already in the image; the two are mutually
    exclusive, which :class:`PnpmSetup` enforces at construction.
    """
    if package_json is None:
        args = [*_NPM_GLOBAL_INSTALL_ARGS]
        if install_prefix is not None:
            args.extend(("--prefix", install_prefix))
        args.append(_global_package_spec("pnpm", version))
    else:
        args = ["node", "-e", _PNPM_PACKAGE_JSON_SCRIPT, "--", package_json]
        if install_prefix is not None:
            args.append(install_prefix)
    path_entries = [f"{pnpm_home}/bin", *extra_path_dirs, "$PATH"]
    return [
        _exec_run([_home_cache_mount(_NPM_CACHE_REL_PATH, ctx)], args),
        f"ENV PNPM_HOME={pnpm_home}",
        f"ENV PATH={':'.join(path_entries)}",
    ]


def _render_pnpm_setup(layer: PnpmSetup, ctx: RenderContext) -> list[str]:
    comment = _pnpm_setup_comment(layer)
    if ctx.is_root:
        return [
            comment,
            *_pnpm_bootstrap_lines(
                "/opt/pnpm",
                layer.pnpm_version,
                ctx=ctx,
                extra_path_dirs=("/opt/pnpm",),
                package_json=layer.package_json,
            ),
        ]
    # A non-root user cannot write the image's root-owned npm global prefix, so
    # install under its own home. ``ctx.home`` fails closed when that home cannot
    # be resolved at render time.
    home = ctx.home.rstrip("/")
    pnpm_home = f"{home}/.local/share/pnpm"
    return [
        comment,
        *_pnpm_bootstrap_lines(
            pnpm_home,
            layer.pnpm_version,
            ctx=ctx,
            install_prefix=f"{home}/.local",
            extra_path_dirs=(pnpm_home, f"{home}/.local/bin"),
            package_json=layer.package_json,
        ),
    ]


def _pnpm_setup_comment(layer: PnpmSetup) -> str:
    """Format the ``pnpm_setup`` annotation with its selected release source."""
    if layer.package_json is not None:
        return f"# pnpm_setup(package_json={json.dumps(layer.package_json)})"
    version_arg = "" if layer.pnpm_version is None else json.dumps(layer.pnpm_version)
    return f"# pnpm_setup({version_arg})"


def _render_pnpm_install_lockfile(
    layer: PnpmInstallLockfile,
    ctx: RenderContext,
    *,
    pin_digest: bool,
    resolved_digests: Mapping[str, str] | None,
    canonical_source: bool = False,
    staged_bind_sources: Mapping[int, str] | None = None,
) -> list[str]:
    """Render ``pnpm install`` as one exec-form RUN with its store cache mounts.

    Without ``store_dir`` the store directory is derived from the active user's
    known home. A caller mount on the same directory replaces the derived
    mount without a duplicate target; a caller ``CacheMount`` keeps its explicit
    id, sharing mode, and ownership. The command names the store with
    ``--store-dir`` whenever a mount covers it: a preceding ``ENV PNPM_HOME``
    (``/opt/pnpm`` as root)
    would otherwise move the store back into the image layer.

    An explicit ``store_dir`` is mounted and named regardless of home discovery,
    so a later ``pnpm --store-dir=...`` layer and the installed
    ``node_modules/.modules.yaml`` agree even in portable mode or under an
    unknown user, where only the argument remains.

    pnpm's registry metadata cache (``$XDG_CACHE_HOME/pnpm`` when the layer sets
    XDG_CACHE_HOME, otherwise ``$HOME/.cache/pnpm``) is mounted beside the store
    so metadata lookups do not leak into the image layer. A caller mount already
    occupying that target, or a store mounted on it, suppresses the derived
    metadata mount so no target renders twice.

    Whenever the store is mounted, ``--config.enable-global-virtual-store=false``
    follows ``--store-dir`` so a workspace ``enableGlobalVirtualStore: true``
    setting on pnpm >= 11 cannot leave ``node_modules`` symlinks pointing into a
    BuildKit mount that disappears after ``RUN``.
    """
    resolved_mounts = _resolved_run_mounts(
        layer.mounts,
        ctx,
        pin_digest=pin_digest,
        resolved_digests=resolved_digests,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )

    args = ["pnpm", "install"]
    # Always name the lockfile mode: CI=true makes pnpm default to frozen, so the
    # explicit negative flag is the only way to keep the install editable.
    args.append("--frozen-lockfile" if layer.frozen_lockfile else "--no-frozen-lockfile")
    if layer.prod:
        args.append("--prod")
    if layer.offline:
        args.append("--offline")
    if layer.ignore_scripts:
        args.append("--ignore-scripts")

    if layer.store_dir is None:
        store = _resolve_home_cache_mount(_PNPM_STORE_REL_PATH, ctx, resolved_mounts)
    else:
        store = _resolve_cache_mount(
            layer.store_dir, ctx, resolved_mounts, derived_target=layer.store_dir
        )

    # A caller bind or secret on the store target owns that mount just as it does
    # on the metadata target. It still covers pnpm's store for argument purposes,
    # but it is not a cache mount and must not trigger cache-parent preparation.
    store_occupied = store.target is not None and _has_non_cache_mount_on(
        resolved_mounts, store.target
    )
    if store_occupied:
        store = store._replace(flag="", mounted=False)
    covered_store_target = store.target if store.mounted or store_occupied else None

    if layer.store_dir is None:
        if covered_store_target is not None:
            args.extend(("--store-dir", covered_store_target))
    else:
        args.extend(("--store-dir", layer.store_dir))

    metadata = _resolve_pnpm_metadata_cache_mount(
        ctx, resolved_mounts, covered_target=covered_store_target
    )

    if covered_store_target is not None:
        # Disable pnpm's global virtual store while the store lives in a
        # BuildKit mount, so pnpm >= 11 keeps package files inside
        # node_modules instead of symlinking into a mount that unmounts after RUN.
        args.append("--config.enable-global-virtual-store=false")

    # BuildKit creates missing parent directories of a cache mount as root, so a
    # non-root install needs each mounted cache's parent before the RUN. Both
    # mounts share one deduplicated guard, in store-then-metadata order. Caller-owned
    # mounts use the known home so create_home=False never asks the user to create
    # the absent home.
    parent_dirs = list(
        dict.fromkeys(
            parent
            for parent in (
                _cache_parent_dir(
                    store.mounted_target,
                    ctx,
                    home_derived=layer.store_dir is None and not store.caller_override,
                ),
                _cache_parent_dir(
                    metadata.mounted_target,
                    ctx,
                    home_derived=(not ctx.env_xdg_cache_home_set and not metadata.caller_override),
                ),
            )
            if parent is not None
        )
    )
    prepare_dirs = [_exec_run([], ["mkdir", "-p", *parent_dirs])] if parent_dirs else []

    mounts_comment = _run_mounts_comment(
        layer.mounts,
        canonical_source=canonical_source,
        staged_bind_sources=staged_bind_sources,
    )
    derived_flags = [flag for flag in (store.flag, metadata.flag) if flag]
    flags = [*derived_flags, *(flag for _, flag in resolved_mounts if flag)]
    return [
        f"{_pnpm_install_lockfile_comment(layer)}{mounts_comment}",
        *prepare_dirs,
        _exec_run(flags, args),
    ]


def _cache_parent_dir(
    mounted_target: str | None,
    ctx: RenderContext,
    *,
    home_derived: bool,
) -> str | None:
    """Return ``mounted_target``'s parent when a non-root user should ``mkdir -p`` it.

    BuildKit creates a cache mount's missing parent directories as root, so a
    non-root install writing under its own home hits EACCES on the root-owned
    parent. Only a parent strictly inside the active user's home gets the
    ``mkdir``. A path outside it relies on the mount's ownership, or on the
    caller preparing it when no mount is rendered; an unknown or ``/``-rooted
    home gives no safe parent to create, and a sibling such as
    ``/home/app-other`` must not match ``/home/app``. ``home_derived`` selects the
    effective home for a mount the layer derived and the known home for a path a
    caller named, matching how that mount was resolved.
    """
    if mounted_target is None or ctx.is_root:
        return None
    raw_home = ctx.effective_home if home_derived else ctx.known_home
    if raw_home is None:
        return None
    home = normalize_abs_path(raw_home)
    parent = posixpath.dirname(mounted_target)
    if home == "/" or not parent.startswith(f"{home}/"):
        return None
    return parent


def _pnpm_install_lockfile_comment(layer: PnpmInstallLockfile) -> str:
    """Format the ``pnpm_install_lockfile`` annotation with its non-default options."""
    params: list[str] = []
    if not layer.frozen_lockfile:
        params.append("frozen_lockfile=False")
    if layer.prod:
        params.append("prod=True")
    if layer.offline:
        params.append("offline=True")
    if layer.ignore_scripts:
        params.append("ignore_scripts=True")
    if layer.store_dir is not None:
        params.append(f"store_dir={json.dumps(layer.store_dir)}")
    return f"# pnpm_install_lockfile({', '.join(params)})"


def _render_brew_install(layer: BrewInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    brew_prefix = "/home/linuxbrew/.linuxbrew"
    brew_cmd = (
        "if ! command -v brew &>/dev/null; then "
        '/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"; '
        f"echo 'eval \"$({brew_prefix}/bin/brew shellenv)\"' >> {ctx.home}/.bashrc; "
        "fi"
    )
    return [
        f"# brew_install({pkgs_repr})",
        _exec_run([], ["/bin/bash", "-o", "pipefail", "-c", brew_cmd]),
        f"ENV PATH={brew_prefix}/bin:$PATH",
        _exec_run([], ["brew", "install", *layer.packages]),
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
        f"ENV CARGO_HOME={cargo_home}",
        f"ENV RUSTUP_HOME={rustup_home}",
        _exec_run(
            [],
            [
                "/bin/bash",
                "-o",
                "pipefail",
                "-c",
                "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
            ],
        ),
        f"ENV PATH={cargo_home}/bin:$PATH",
    ]


def _render_cargo_install(layer: CargoInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    registry = ctx.cargo_registry()
    git = ctx.cargo_git()
    return [
        f"# cargo_install({pkgs_repr})",
        _exec_run(
            [_cache_mount(registry, ctx), _cache_mount(git, ctx)],
            ["cargo", "install", *layer.packages],
        ),
    ]


def _render_uvx_install(layer: UvxInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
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
    cache_target = _uv_cache_target(ctx)
    cache_mount = "" if cache_target is None else _cache_mount(cache_target, ctx)
    cache_args = [] if cache_mount else ["--no-cache"]
    for pkg in layer.packages:
        lines.append(_exec_run([cache_mount], ["uv", "tool", "install", *cache_args, pkg]))
    return lines


def _render_aur_install(layer: AurInstall) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    return [
        f"# aur_install({pkgs_repr})",
        _exec_run([], ["yay", "-S", "--noconfirm", *layer.packages]),
    ]


def _render_yarn_install(layer: YarnInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    # yarn isn't bundled with nvm-installed node (only official Docker node
    # images ship it via corepack), so yarn_install() must not assume it's
    # already on PATH — bootstrap it via npm first, same pattern as pnpm.
    return [
        f"# yarn_install({pkgs_repr})",
        _exec_run(
            [_home_cache_mount(_NPM_CACHE_REL_PATH, ctx)],
            ["npm", "install", "-g", _global_package_spec("yarn", layer.yarn_version)],
        ),
        _exec_run(
            [_home_cache_mount(".cache/yarn", ctx)],
            ["yarn", "global", "add", *layer.packages],
        ),
    ]


def _render_gem_install(layer: GemInstall) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    return [
        f"# gem_install({pkgs_repr})",
        _exec_run([], ["gem", "install", *layer.packages]),
    ]


def _render_go_install(layer: GoInstall, ctx: RenderContext) -> list[str]:
    pkgs_repr = ", ".join(f'"{p}"' for p in layer.packages)
    return [
        f"# go_install({pkgs_repr})",
        _exec_run(
            [_home_cache_mount(".cache/go-build", ctx)],
            ["go", "install", *layer.packages],
        ),
    ]
