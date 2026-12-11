"""Distro profiles — data-driven distro-specific command configuration.

Instead of branching in renderer functions, each distro declares its
user-creation commands and portable curl installer. Adding a new distro is a
data entry, not code changes across renderers.
"""

from __future__ import annotations

import posixpath
import re
from dataclasses import dataclass
from typing import Final, Literal, NamedTuple

from containerspec.validation import SpecValidationError, normalize_abs_path


@dataclass(frozen=True)
class DistroProfile:
    """Distro-specific command templates for rendering."""

    group_add: str
    user_add: str
    # ``None`` means the distro ships no supported curl installer; portable
    # rendering must not emit a package-manager command for it.
    ensure_curl: str | None
    # Non-default ``User`` options (no home, custom home, custom shell) render
    # through these two templates with an exact ``/etc/passwd`` existence check
    # supplied as ``{user_exists}``. ``None`` means the distro profile cannot
    # express those options, so rendering fails closed instead of guessing.
    user_add_create_home: str | None = None
    user_add_no_create_home: str | None = None
    # Pure single-command templates the system-account and uid/gid-reuse paths
    # compose with their own existence checks and home side effects.
    # ``{system_arg}`` is the profile's ``system_flag`` with a leading space when
    # the account is a system account. ``None`` means the profile cannot express
    # those account shapes, so rendering fails closed.
    group_add_cmd: str | None = None
    user_add_create_home_cmd: str | None = None
    user_add_no_create_home_cmd: str | None = None
    system_flag: str | None = None


class UserCreationCommands(NamedTuple):
    """Validated pure creation commands for one account shape."""

    group_add: str
    user_add: str
    # Leading-space system flag (``" -r"``/``" -S"``), or ``""`` for a regular account.
    system_arg: str


def resolve_user_creation_commands(
    profile: DistroProfile, *, distro: str, create_home: bool, system: bool
) -> UserCreationCommands:
    """Return the commands that create one account, failing closed when absent.

    The renderer composes these single commands with its own pure-POSIX existence
    checks, home side effects, and collision preflight. A custom profile that only
    defines the legacy templates cannot express the account shape, so name the
    distro and every missing field instead of rendering a broken shell command.
    """
    group_add = profile.group_add_cmd
    user_add_field = "user_add_create_home_cmd" if create_home else "user_add_no_create_home_cmd"
    user_add = (
        profile.user_add_create_home_cmd if create_home else profile.user_add_no_create_home_cmd
    )
    system_flag = profile.system_flag
    missing = [
        field_name
        for field_name, value in (("group_add_cmd", group_add), (user_add_field, user_add))
        if value is None
    ]
    if system and system_flag is None:
        missing.append("system_flag")
    if group_add is None or user_add is None or missing:
        capability = "system accounts" if system else "reusing an existing uid/gid"
        raise SpecValidationError(
            f"distro {distro!r} does not support {capability}: its DistroProfile is "
            f"missing {', '.join(missing)}"
        )
    return UserCreationCommands(
        group_add=group_add,
        user_add=user_add,
        system_arg=f" {system_flag}" if system and system_flag is not None else "",
    )


# Pure-POSIX, zero-pipe, zero-regex idempotency checks (safe under
# `SHELL ["/bin/bash", "-o", "pipefail", "-c"]` and BusyBox ash). Exact
# name+id matches skip creation; conflicts or write failures fail loudly with
# the underlying tool's stderr and exit code preserved.
_GROUP_EXISTS_CHECK = (
    '(while IFS=: read -r n _ g _ || [ -n "$n" ]; do '
    '[ "$n" = "{name}" ] && [ "$g" = "{gid}" ] && exit 0; '
    "done < /etc/group; exit 1)"
)

# Retained byte-for-byte for all-default .user(); custom options use build_user_exists_check.
_USER_EXISTS_CHECK = (
    '{{ [ "$(id -u {name} 2>/dev/null)" = "{uid}" ] '
    '&& [ "$(id -g {name} 2>/dev/null)" = "{gid}" ] '
    "&& [ -d /home/{name} ]; }}"
)
_SHADOW_GROUP_ADD = f"if ! {_GROUP_EXISTS_CHECK}; then groupadd -g {{gid}} {{name}}; fi"
_SHADOW_USER_ADD = f"if ! {_USER_EXISTS_CHECK}; then useradd -u {{uid}} -g {{gid}} -m -d /home/{{name}} {{name}}; fi"
_BUSYBOX_GROUP_ADD = f"if ! {_GROUP_EXISTS_CHECK}; then addgroup -g {{gid}} {{name}}; fi"
_BUSYBOX_USER_ADD = f"if ! {_USER_EXISTS_CHECK}; then adduser -u {{uid}} -G {{name}} -D -h /home/{{name}} {{name}}; fi"
_SHADOW_USER_ADD_CREATE_HOME = (
    "if ! {user_exists}; then "
    "mkdir -p {home_parent} "
    "&& useradd -u {uid} -g {gid} -m -d {home}{shell_arg} {name} "
    "&& [ -d {home} ] && chown {uid}:{gid} {home}; fi"
)
_SHADOW_USER_ADD_NO_CREATE_HOME = (
    "if ! {user_exists}; then useradd -u {uid} -g {gid} -M -d {home}{shell_arg} {name}; fi"
)
_BUSYBOX_USER_ADD_CREATE_HOME = (
    "if ! {user_exists}; then "
    "mkdir -p {home_parent} "
    "&& adduser -u {uid} -G {name} -D -h {home}{shell_arg} {name} "
    "&& [ -d {home} ] && chown {uid}:{gid} {home}; fi"
)
_BUSYBOX_USER_ADD_NO_CREATE_HOME = (
    "if ! {user_exists}; then adduser -u {uid} -G {name} -D -H -h {home}{shell_arg} {name}; fi"
)

_SHADOW_GROUP_ADD_CMD = "groupadd{system_arg} -g {gid} {name}"
_SHADOW_USER_ADD_CREATE_HOME_CMD = (
    "useradd{system_arg} -u {uid} -g {gid} -m -d {home}{shell_arg} {name}"
)
_SHADOW_USER_ADD_NO_CREATE_HOME_CMD = (
    "useradd{system_arg} -u {uid} -g {gid} -M -d {home}{shell_arg} {name}"
)
_BUSYBOX_GROUP_ADD_CMD = "addgroup{system_arg} -g {gid} {name}"
_BUSYBOX_USER_ADD_CREATE_HOME_CMD = (
    "adduser{system_arg} -u {uid} -G {group_name} -D -h {home}{shell_arg} {name}"
)
_BUSYBOX_USER_ADD_NO_CREATE_HOME_CMD = (
    "adduser{system_arg} -u {uid} -G {group_name} -D -H -h {home}{shell_arg} {name}"
)
_SHADOW_SYSTEM_FLAG = "-r"
_BUSYBOX_SYSTEM_FLAG = "-S"


def build_group_exists_check(*, name: str, gid: int) -> str:
    """Build an exact ``/etc/group`` existence check for a group account.

    Pure POSIX: a ``while read`` loop over the colon-delimited group fields, so it
    runs unchanged under ``bash -o pipefail`` and BusyBox ``ash`` without spawning
    ``getent`` or ``grep`` subprocesses, pipelines, or regexes.
    """
    return _GROUP_EXISTS_CHECK.format(name=name, gid=gid)


def build_user_exists_check(
    *,
    name: str,
    uid: int,
    gid: int,
    home: str,
    shell: str | None,
    create_home: bool,
) -> str:
    """Build an exact ``/etc/passwd`` existence check for a custom user account.

    Pure POSIX: a ``while read`` loop over the colon-delimited passwd fields, so it
    runs unchanged under ``bash -o pipefail`` and BusyBox ``ash`` without spawning
    ``id`` subprocesses, pipelines, or regexes. Every recorded field is compared
    (name, uid, gid, home, plus shell and the home directory when the account was
    created with them), so a re-run matches exactly what creation produced instead
    of treating a same-named but differently configured account as present.
    """
    comparisons = [
        f'[ "$n" = "{name}" ]',
        f'[ "$u" = "{uid}" ]',
        f'[ "$g" = "{gid}" ]',
        f'[ "$h" = "{home}" ]',
    ]
    if shell is not None:
        comparisons.append(f'[ "$s" = "{shell}" ]')
    if create_home:
        comparisons.append(f'[ -d "{home}" ]')
    match = " && ".join(comparisons)
    return (
        '(while IFS=: read -r n _ u g _ h s || [ -n "$n" ]; do '
        f"{match} && exit 0; "
        "done < /etc/passwd; exit 1)"
    )


def build_reuse_user_setup(
    profile: DistroProfile,
    *,
    distro: str,
    name: str,
    uid: int,
    gid: int,
    home: str,
    shell: str | None,
    create_home: bool,
    system: bool,
) -> str:
    """Build the pure-POSIX script that reuses or creates the account at ``uid:gid``.

    Both namespaces are scanned completely before the group is created, so a
    conflict in ``/etc/passwd`` fails closed without leaving a freshly created
    group behind. Group resolution captures an existing group that owns ``gid``
    (in ``cs_g``, so BusyBox ``adduser -G`` targets the real name), while a group
    or user carrying the requested ``name`` with a different id is a hard
    conflict. A user that already owns ``uid`` must also own ``gid`` and, when the
    caller requested one, the same shell; otherwise the account is reused as-is
    (``system=True`` only affects creation, never conversion).

    The script uses only POSIX ``sh`` builtins and ``[ ]`` tests: no pipelines,
    no ``|| true``, no ``getent``/``awk``/``sed``/``usermod``, and loops that
    handle a final line without a trailing newline, so it behaves identically
    under ``dash``, ``bash -o pipefail``, and BusyBox ``ash``.
    """
    commands = resolve_user_creation_commands(
        profile, distro=distro, create_home=create_home, system=system
    )
    normalized_home = normalize_abs_path(home)
    shell_arg = f" -s {shell}" if shell is not None else ""
    group_add = commands.group_add.format(system_arg=commands.system_arg, gid=gid, name=name)
    user_add = commands.user_add.format(
        system_arg=commands.system_arg,
        uid=uid,
        gid=gid,
        name=name,
        group_name='"$cs_g"',
        home=normalized_home,
        shell_arg=shell_arg,
    )

    shell_conflict = ""
    if shell is not None:
        shell_conflict = (
            f'if [ "$s" != "{shell}" ]; then '
            f'echo "containerspec: user $n already owns uid {uid} with shell $s, '
            f'but this spec requires shell {shell}" >&2; exit 1; fi; '
        )
    group_scan = (
        'while IFS=: read -r n _ g _ || [ -n "$n" ]; do '
        f'if [ "$n" = "{name}" ] && [ "$g" != "{gid}" ]; then '
        f'echo "containerspec: group $n already exists with gid $g, but this spec '
        f'requires gid {gid}" >&2; exit 1; fi; '
        f'if [ "$g" = "{gid}" ]; then cs_g="$n"; fi; '
        "done < /etc/group"
    )
    user_scan = (
        'while IFS=: read -r n _ u g _ h s || [ -n "$n" ]; do '
        f'if [ "$n" = "{name}" ] && [ "$u" != "{uid}" ]; then '
        f'echo "containerspec: user $n already exists with uid $u, but this spec '
        f'requires uid {uid}" >&2; exit 1; fi; '
        f'if [ "$u" = "{uid}" ]; then '
        f'if [ "$g" != "{gid}" ]; then '
        f'echo "containerspec: user $n already owns uid {uid} with gid $g, but this '
        f'spec requires gid {gid}" >&2; exit 1; fi; '
        f"{shell_conflict}"
        'cs_u="$n"; fi; '
        "done < /etc/passwd"
    )
    group_resolution = f'if [ -z "$cs_g" ]; then {group_add} && cs_g="{name}"; fi'
    if create_home:
        home_parent = posixpath.dirname(normalized_home)
        user_resolution = (
            f'if [ -z "$cs_u" ]; then mkdir -p {home_parent} && {user_add} '
            f"&& [ -d {normalized_home} ] && chown {uid}:{gid} {normalized_home}; "
            f"else mkdir -p {normalized_home} && chown {uid}:{gid} {normalized_home}; fi"
        )
    else:
        user_resolution = f'if [ -z "$cs_u" ]; then {user_add}; fi'
    return (
        f'cs_g=""; cs_u=""; {group_scan} && {user_scan} && {group_resolution} && {user_resolution}'
    )


# Closed set of built-in distro names. It types the public ``distro=`` boundaries
# so a misspelling fails static analysis, while runtime validation keeps reading
# ``DISTRO_PROFILES`` so a profile registered at runtime is still accepted.
type DistroName = Literal[
    "debian",
    "alpine",
    "rhel",
    "fedora",
    "arch",
    "opensuse",
    "busybox",
]
DISTRO_PROFILES: dict[str, DistroProfile] = {
    "debian": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl=(
            "apt-get update && DEBIAN_FRONTEND=noninteractive "
            "apt-get install -y --no-install-recommends curl ca-certificates && "
            "rm -rf /var/lib/apt/lists/*"
        ),
        user_add_create_home=_SHADOW_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_SHADOW_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_SHADOW_GROUP_ADD_CMD,
        user_add_create_home_cmd=_SHADOW_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_SHADOW_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_SHADOW_SYSTEM_FLAG,
    ),
    "alpine": DistroProfile(
        group_add=_BUSYBOX_GROUP_ADD,
        user_add=_BUSYBOX_USER_ADD,
        ensure_curl="apk add --no-cache curl ca-certificates",
        user_add_create_home=_BUSYBOX_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_BUSYBOX_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_BUSYBOX_GROUP_ADD_CMD,
        user_add_create_home_cmd=_BUSYBOX_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_BUSYBOX_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_BUSYBOX_SYSTEM_FLAG,
    ),
    "rhel": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
        user_add_create_home=_SHADOW_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_SHADOW_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_SHADOW_GROUP_ADD_CMD,
        user_add_create_home_cmd=_SHADOW_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_SHADOW_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_SHADOW_SYSTEM_FLAG,
    ),
    "fedora": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
        user_add_create_home=_SHADOW_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_SHADOW_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_SHADOW_GROUP_ADD_CMD,
        user_add_create_home_cmd=_SHADOW_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_SHADOW_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_SHADOW_SYSTEM_FLAG,
    ),
    "arch": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="pacman -Syu --needed --noconfirm curl ca-certificates && pacman -Scc --noconfirm",
        user_add_create_home=_SHADOW_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_SHADOW_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_SHADOW_GROUP_ADD_CMD,
        user_add_create_home_cmd=_SHADOW_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_SHADOW_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_SHADOW_SYSTEM_FLAG,
    ),
    "opensuse": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="zypper install -y curl ca-certificates && zypper clean -a",
        user_add_create_home=_SHADOW_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_SHADOW_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_SHADOW_GROUP_ADD_CMD,
        user_add_create_home_cmd=_SHADOW_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_SHADOW_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_SHADOW_SYSTEM_FLAG,
    ),
    "busybox": DistroProfile(
        group_add=_BUSYBOX_GROUP_ADD,
        user_add=_BUSYBOX_USER_ADD,
        ensure_curl=None,
        user_add_create_home=_BUSYBOX_USER_ADD_CREATE_HOME,
        user_add_no_create_home=_BUSYBOX_USER_ADD_NO_CREATE_HOME,
        group_add_cmd=_BUSYBOX_GROUP_ADD_CMD,
        user_add_create_home_cmd=_BUSYBOX_USER_ADD_CREATE_HOME_CMD,
        user_add_no_create_home_cmd=_BUSYBOX_USER_ADD_NO_CREATE_HOME_CMD,
        system_flag=_BUSYBOX_SYSTEM_FLAG,
    ),
}


def validate_distro(distro: object) -> None:
    """Validate an optional distro name against ``DISTRO_PROFILES``."""
    if distro is None:
        return
    if not isinstance(distro, str):
        raise SpecValidationError(f"distro must be a str, got {type(distro).__name__}: {distro!r}")
    if distro not in DISTRO_PROFILES:
        valid = ", ".join(repr(name) for name in DISTRO_PROFILES)
        raise SpecValidationError(f"distro must be one of {valid} — got {distro!r}")


def get_profile(distro: str | None) -> DistroProfile:
    """Return the distro profile for ``distro``, defaulting ``None`` to ``"debian"``."""
    if distro is None:
        return DISTRO_PROFILES["debian"]
    validate_distro(distro)
    return DISTRO_PROFILES[distro]


_TAG_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_ALPINE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"alpine\d*")
_DEBIAN_TAG_RE: Final[re.Pattern[str]] = re.compile(r"(?:ubuntu|debian)\d*")
_FEDORA_TAG_RE: Final[re.Pattern[str]] = re.compile(r"fedora\d*")
_RHEL_TAG_RE: Final[re.Pattern[str]] = re.compile(r"(?:ubi|rhel|centos|rocky|alma)\d*")
_SUSE_TAG_RE: Final[re.Pattern[str]] = re.compile(r"(?:opensuse|leap|suse)\d*")
_UBI_REPO_RE: Final[re.Pattern[str]] = re.compile(r"ubi(?:\d+)?(?:-.*)?")

_DEBIAN_TAG_TOKENS: Final[frozenset[str]] = frozenset(
    {"bookworm", "bullseye", "trixie", "buster", "sid", "noble", "jammy", "focal"}
)
_SUSE_TAG_TOKENS: Final[frozenset[str]] = frozenset({"tumbleweed"})
_DEBIAN_REPO_NAMES: Final[frozenset[str]] = frozenset(
    {"debian", "ubuntu", "python", "node", "ruby", "golang", "rust", "nginx"}
)
_RHEL_REPO_NAMES: Final[frozenset[str]] = frozenset(
    {"centos", "rockylinux", "almalinux", "oraclelinux"}
)
_ARCH_REPO_NAMES: Final[frozenset[str]] = frozenset({"archlinux", "arch"})
_SUSE_REPO_NAMES: Final[frozenset[str]] = frozenset({"opensuse", "leap", "tumbleweed"})


def infer_distro_from_base(base: str) -> DistroName | None:
    """Infer a known distro family from a container base image reference.

    Inspects whole tag tokens before the repository basename so variants like
    ``python:3.12-alpine`` or ``nvidia/cuda:12.4-runtime-ubuntu24.04`` resolve
    accurately without misclassifying substring matches such as
    ``rockylinux:9-inside`` or ``myorg/app:cubic``. Returns ``None`` for
    unrecognized custom images.
    """
    ref = base.split("@", 1)[0].strip().lower()
    if not ref:
        return None

    last_slash = ref.rfind("/")
    last_colon = ref.rfind(":")
    if last_colon > last_slash:
        repo = ref[:last_colon]
        tag = ref[last_colon + 1 :]
    else:
        repo = ref
        tag = ""

    if tag:
        tokens = [token for token in _TAG_TOKEN_SPLIT_RE.split(tag) if token]
        if any(_ALPINE_TAG_RE.fullmatch(token) for token in tokens):
            return "alpine"
        if any(token in _DEBIAN_TAG_TOKENS or _DEBIAN_TAG_RE.fullmatch(token) for token in tokens):
            return "debian"
        if any(_FEDORA_TAG_RE.fullmatch(token) for token in tokens):
            return "fedora"
        if any(_RHEL_TAG_RE.fullmatch(token) for token in tokens):
            return "rhel"
        if any(token in _SUSE_TAG_TOKENS or _SUSE_TAG_RE.fullmatch(token) for token in tokens):
            return "opensuse"

    repo_name = repo.rsplit("/", 1)[-1]
    if repo_name == "alpine":
        return "alpine"
    if repo_name == "busybox":
        return "busybox"
    if repo_name in _DEBIAN_REPO_NAMES:
        return "debian"
    if repo_name == "fedora":
        return "fedora"
    if repo_name in _RHEL_REPO_NAMES or _UBI_REPO_RE.fullmatch(repo_name):
        return "rhel"
    if repo_name in _ARCH_REPO_NAMES:
        return "arch"
    if repo_name in _SUSE_REPO_NAMES:
        return "opensuse"
    return None
