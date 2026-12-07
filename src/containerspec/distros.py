"""Distro profiles — data-driven distro-specific command configuration.

Instead of branching in renderer functions, each distro declares its
user-creation commands, package-update commands, and non-interactive env.
Adding a new distro is a data entry, not code changes across renderers.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DistroProfile:
    """Distro-specific command templates for rendering."""

    group_add: str
    user_add: str
    package_update: str
    noninteractive_prefix: str
    # ``None`` means the distro ships no supported curl installer; portable
    # rendering must not emit a package-manager command for it.
    ensure_curl: str | None


DISTRO_PROFILES: dict[str, DistroProfile] = {
    "debian": DistroProfile(
        group_add="groupadd -g {gid} {name} 2>/dev/null || true",
        user_add="useradd -u {uid} -g {gid} -m -d /home/{name} {name} 2>/dev/null || true",
        package_update=(
            "DEBIAN_FRONTEND=noninteractive apt-get update && "
            "apt-get dist-upgrade -y --no-install-recommends && "
            "apt-get clean && rm -rf /var/lib/apt/lists/*"
        ),
        noninteractive_prefix="DEBIAN_FRONTEND=noninteractive",
        ensure_curl=(
            "DEBIAN_FRONTEND=noninteractive apt-get update && "
            "apt-get install -y --no-install-recommends curl ca-certificates && "
            "rm -rf /var/lib/apt/lists/*"
        ),
    ),
    "alpine": DistroProfile(
        group_add="addgroup -g {gid} {name} 2>/dev/null || true",
        user_add="adduser -u {uid} -G {name} -D -h /home/{name} {name} 2>/dev/null || true",
        package_update="apk update && apk upgrade --no-cache",
        noninteractive_prefix="",
        ensure_curl="apk add --no-cache curl ca-certificates",
    ),
    "rhel": DistroProfile(
        group_add="groupadd -g {gid} {name} 2>/dev/null || true",
        user_add="useradd -u {uid} -g {gid} -m -d /home/{name} {name} 2>/dev/null || true",
        package_update="dnf upgrade -y && dnf clean all",
        noninteractive_prefix="",
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
    ),
    "fedora": DistroProfile(
        group_add="groupadd -g {gid} {name} 2>/dev/null || true",
        user_add="useradd -u {uid} -g {gid} -m -d /home/{name} {name} 2>/dev/null || true",
        package_update="dnf upgrade -y && dnf clean all",
        noninteractive_prefix="",
        ensure_curl="dnf install -y curl ca-certificates && dnf clean all",
    ),
    "arch": DistroProfile(
        group_add="groupadd -g {gid} {name} 2>/dev/null || true",
        user_add="useradd -u {uid} -g {gid} -m -d /home/{name} {name} 2>/dev/null || true",
        package_update="pacman -Syu --noconfirm",
        noninteractive_prefix="",
        ensure_curl="pacman -S --noconfirm --needed curl ca-certificates && pacman -Scc --noconfirm",
    ),
    "opensuse": DistroProfile(
        group_add="groupadd -g {gid} {name} 2>/dev/null || true",
        user_add="useradd -u {uid} -g {gid} -m -d /home/{name} {name} 2>/dev/null || true",
        package_update="zypper update -y",
        noninteractive_prefix="",
        ensure_curl="zypper install -y curl ca-certificates && zypper clean -a",
    ),
    "busybox": DistroProfile(
        group_add="addgroup -g {gid} {name} 2>/dev/null || true",
        user_add="adduser -u {uid} -G {name} -D -h /home/{name} {name} 2>/dev/null || true",
        package_update="apk update && apk upgrade --no-cache",
        noninteractive_prefix="",
        ensure_curl=None,
    ),
}


def validate_distro(distro: str | None) -> str | None:
    """Validate an optional distro name against ``DISTRO_PROFILES``."""
    if distro is None:
        return None
    if distro not in DISTRO_PROFILES:
        valid = ", ".join(repr(name) for name in DISTRO_PROFILES)
        raise ValueError(f"distro must be one of {valid} — got {distro!r}")
    return distro


def get_profile(distro: str | None) -> DistroProfile:
    """Get the distro profile, falling back to debian (the most common base)."""
    if distro and distro in DISTRO_PROFILES:
        return DISTRO_PROFILES[distro]
    return DISTRO_PROFILES["debian"]


def distro_from_pm(pm: str | None) -> str | None:
    """Infer distro from package manager used."""
    pm_to_distro = {
        "apt": "debian",
        "apk": "alpine",
        "dnf": "rhel",
        "pacman": "arch",
        "zypper": "opensuse",
    }
    return pm_to_distro.get(pm) if pm else None


_DEBIAN_TAG_TOKENS = (
    "bookworm",
    "bullseye",
    "trixie",
    "buster",
    "sid",
    "noble",
    "jammy",
    "focal",
    "ubuntu",
    "debian",
)
_RHEL_TAG_TOKENS = ("ubi", "rhel", "centos", "rocky", "alma")
_SUSE_TAG_TOKENS = ("opensuse", "leap", "tumbleweed", "suse")
_DEBIAN_REPO_NAMES = frozenset(
    {"debian", "ubuntu", "python", "node", "ruby", "golang", "rust", "nginx"}
)
_RHEL_REPO_NAMES = frozenset({"centos", "rockylinux", "almalinux", "oraclelinux"})
_ARCH_REPO_NAMES = frozenset({"archlinux", "arch"})
_SUSE_REPO_NAMES = frozenset({"opensuse", "leap", "tumbleweed"})


def infer_distro_from_base(base: str) -> str | None:
    """Infer a known distro family from a container base image reference.

    Inspects the tag before the repository basename so variants like
    ``python:3.12-alpine`` or ``nvidia/cuda:12.4-runtime-ubuntu24.04`` resolve
    accurately. Returns ``None`` for unrecognized custom images.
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
        if "alpine" in tag:
            return "alpine"
        if any(token in tag for token in _DEBIAN_TAG_TOKENS):
            return "debian"
        if "fedora" in tag:
            return "fedora"
        if any(token in tag for token in _RHEL_TAG_TOKENS):
            return "rhel"
        if any(token in tag for token in _SUSE_TAG_TOKENS):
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
    if repo_name in _RHEL_REPO_NAMES or repo_name.startswith("ubi"):
        return "rhel"
    if repo_name in _ARCH_REPO_NAMES:
        return "arch"
    if repo_name in _SUSE_REPO_NAMES:
        return "opensuse"
    return None
