"""Distro profiles — data-driven distro-specific command configuration.

Instead of branching in renderer functions, each distro declares its
user-creation commands and portable curl installer. Adding a new distro is a
data entry, not code changes across renderers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final


@dataclass(frozen=True)
class DistroProfile:
    """Distro-specific command templates for rendering."""

    group_add: str
    user_add: str
    # ``None`` means the distro ships no supported curl installer; portable
    # rendering must not emit a package-manager command for it.
    ensure_curl: str | None


# Pure-POSIX, zero-pipe, zero-regex idempotency checks (safe under
# `SHELL ["/bin/bash", "-o", "pipefail", "-c"]` and BusyBox ash). Exact
# name+id matches skip creation; conflicts or write failures fail loudly with
# the underlying tool's stderr and exit code preserved.
_GROUP_EXISTS_CHECK = (
    '(while IFS=: read -r n _ g _ || [ -n "$n" ]; do '
    '[ "$n" = "{name}" ] && [ "$g" = "{gid}" ] && exit 0; '
    "done < /etc/group; exit 1)"
)
_USER_EXISTS_CHECK = (
    '{{ [ "$(id -u {name} 2>/dev/null)" = "{uid}" ] '
    '&& [ "$(id -g {name} 2>/dev/null)" = "{gid}" ] '
    "&& [ -d /home/{name} ]; }}"
)
_SHADOW_GROUP_ADD = f"if ! {_GROUP_EXISTS_CHECK}; then groupadd -g {{gid}} {{name}}; fi"
_SHADOW_USER_ADD = f"if ! {_USER_EXISTS_CHECK}; then useradd -u {{uid}} -g {{gid}} -m -d /home/{{name}} {{name}}; fi"
_BUSYBOX_GROUP_ADD = f"if ! {_GROUP_EXISTS_CHECK}; then addgroup -g {{gid}} {{name}}; fi"
_BUSYBOX_USER_ADD = f"if ! {_USER_EXISTS_CHECK}; then adduser -u {{uid}} -G {{name}} -D -h /home/{{name}} {{name}}; fi"


DISTRO_PROFILES: dict[str, DistroProfile] = {
    "debian": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl=(
            "DEBIAN_FRONTEND=noninteractive apt-get update && "
            "apt-get install -y --no-install-recommends curl ca-certificates && "
            "rm -rf /var/lib/apt/lists/*"
        ),
    ),
    "alpine": DistroProfile(
        group_add=_BUSYBOX_GROUP_ADD,
        user_add=_BUSYBOX_USER_ADD,
        ensure_curl="apk add --no-cache curl ca-certificates",
    ),
    "rhel": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
    ),
    "fedora": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
    ),
    "arch": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="pacman -S --noconfirm --needed curl ca-certificates && pacman -Scc --noconfirm",
    ),
    "opensuse": DistroProfile(
        group_add=_SHADOW_GROUP_ADD,
        user_add=_SHADOW_USER_ADD,
        ensure_curl="zypper install -y curl ca-certificates && zypper clean -a",
    ),
    "busybox": DistroProfile(
        group_add=_BUSYBOX_GROUP_ADD,
        user_add=_BUSYBOX_USER_ADD,
        ensure_curl=None,
    ),
}


def validate_distro(distro: object) -> None:
    """Validate an optional distro name against ``DISTRO_PROFILES``."""
    if distro is None:
        return
    if not isinstance(distro, str):
        raise ValueError(f"distro must be a str, got {type(distro).__name__}: {distro!r}")
    if distro not in DISTRO_PROFILES:
        valid = ", ".join(repr(name) for name in DISTRO_PROFILES)
        raise ValueError(f"distro must be one of {valid} — got {distro!r}")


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


def infer_distro_from_base(base: str) -> str | None:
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
