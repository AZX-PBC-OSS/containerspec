"""Verify containerspec distribution artifacts for local builds and releases.

``make build-check`` builds a wheel and an sdist in a temporary directory and
verifies them with ``--build``; the release workflow verifies the archives it is
about to publish with ``--dist-dir dist``. Both modes run the same checks, so
local and release artifacts are held to the same contract.

The script uses only the standard library so it runs with
``uv run --no-project python scripts/verify_dist.py``.
"""

from __future__ import annotations

import argparse
import email.parser
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
SMOKE_CHECK: Final = REPO_ROOT / "scripts" / "build_check_smoke.py"
PACKAGE_DATA_MEMBERS: Final = ("containerspec/py.typed", "containerspec/uv_pins.json")
BUILD_EXTRA: Final = "build"
DOCKER_DISTRIBUTION: Final = "docker"

_COMMAND_TIMEOUT_SECONDS: Final = 600
_METADATA_SUFFIX: Final = ".dist-info/METADATA"
_DOCKER_BUILD_MARKER: Final = re.compile(
    rf"""extra\s*==\s*(?:"{re.escape(BUILD_EXTRA)}"|'{re.escape(BUILD_EXTRA)}')"""
)
_REQUIREMENT_NAME: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_NAME_SEPARATORS: Final = re.compile(r"[-_.]+")

CommandRunner = Callable[[Sequence[str], Path], None]


class VerificationError(RuntimeError):
    """A distribution artifact did not satisfy the release contract."""


@dataclass(frozen=True)
class Artifacts:
    """The single wheel and sdist that make up one distribution directory."""

    wheel: Path
    sdist: Path


def main(argv: Sequence[str] | None = None) -> int:
    """Run the requested verification mode."""
    dist_dir = parse_args(argv)
    uv = require_uv()
    if dist_dir is None:
        build_and_verify(uv=uv, run=run_command)
    else:
        verify_distribution(dist_dir, uv=uv, run=run_command)
    return 0


def parse_args(argv: Sequence[str] | None) -> Path | None:
    """Return the existing dist directory to verify, or ``None`` to build one."""
    parser = argparse.ArgumentParser(
        description="Verify the containerspec wheel and sdist that will be released.",
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--build",
        action="store_true",
        help="build the sdist and wheel into a temporary directory, then verify them",
    )
    modes.add_argument(
        "--dist-dir",
        type=Path,
        metavar="PATH",
        help="verify the archives already present in an existing directory",
    )
    options = parser.parse_args(argv)
    if options.build:
        return None
    dist_dir: Path = options.dist_dir
    return dist_dir


def require_uv() -> str:
    """Return the ``uv`` executable path, failing closed when it is not installed."""
    uv = shutil.which("uv")
    if uv is None:
        raise VerificationError(
            "uv executable not found on PATH; install uv to verify distribution artifacts"
        )
    return uv


def build_and_verify(*, uv: str, run: CommandRunner) -> None:
    """Build the distribution into a temporary directory and verify the result."""
    with tempfile.TemporaryDirectory(prefix="containerspec-dist-") as raw_dist_dir:
        dist_dir = Path(raw_dist_dir)
        print(f"building sdist and wheel in {dist_dir}", flush=True)
        run([uv, "build", "--out-dir", str(dist_dir)], REPO_ROOT)
        verify_distribution(dist_dir, uv=uv, run=run)


def verify_distribution(dist_dir: Path, *, uv: str, run: CommandRunner) -> None:
    """Run every artifact check against the distribution in ``dist_dir``."""
    artifacts = locate_artifacts(dist_dir)
    print(f"verifying {artifacts.wheel.name} and {artifacts.sdist.name}", flush=True)
    verify_archive_contents(artifacts)
    verify_wheel_metadata(artifacts.wheel)
    with tempfile.TemporaryDirectory(prefix="containerspec-verify-") as raw_workspace:
        workspace = Path(raw_workspace)
        install_and_smoke_check(artifacts.wheel, uv=uv, run=run, workspace=workspace)
        install_and_smoke_check(artifacts.sdist, uv=uv, run=run, workspace=workspace)
    print(
        f"OK: {artifacts.wheel.name} and {artifacts.sdist.name} verified and smoke-tested",
        flush=True,
    )


def locate_artifacts(dist_dir: Path) -> Artifacts:
    """Return the single wheel and sdist in ``dist_dir``, rejecting any other count.

    ``dist_dir`` may be relative to the caller's working directory; the returned
    paths are absolute so they stay valid when handed to subprocesses that run
    from a different working directory.
    """
    dist_dir = dist_dir.resolve()
    if not dist_dir.is_dir():
        raise VerificationError(f"distribution directory does not exist: {dist_dir}")
    wheels = sorted(dist_dir.glob("*.whl"))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    require_single_archive(wheels, kind="wheel", dist_dir=dist_dir)
    require_single_archive(sdists, kind="sdist", dist_dir=dist_dir)
    return Artifacts(wheel=wheels[0], sdist=sdists[0])


def require_single_archive(archives: Sequence[Path], *, kind: str, dist_dir: Path) -> None:
    """Fail unless exactly one archive of ``kind`` is present."""
    if len(archives) != 1:
        found = ", ".join(archive.name for archive in archives) or "none"
        raise VerificationError(
            f"expected exactly one {kind} archive in {dist_dir}, found {len(archives)}: {found}"
        )


def verify_archive_contents(artifacts: Artifacts) -> None:
    """Require the type marker and uv pins data in both the wheel and the sdist."""
    wheel_members = set(_wheel_member_names(artifacts.wheel))
    for member in PACKAGE_DATA_MEMBERS:
        if member not in wheel_members:
            raise VerificationError(f"{artifacts.wheel} does not contain {member}")
    sdist_members = _sdist_member_names(artifacts.sdist)
    for member in PACKAGE_DATA_MEMBERS:
        if not any(_is_member_path(name, member) for name in sdist_members):
            raise VerificationError(f"{artifacts.sdist} does not contain {member}")


def verify_wheel_metadata(wheel: Path) -> None:
    """Require the wheel to declare a build-gated ``docker`` dependency and nothing wider."""
    member_names = _wheel_member_names(wheel)
    metadata_names = [
        name for name in member_names if name.count("/") == 1 and name.endswith(_METADATA_SUFFIX)
    ]
    if len(metadata_names) != 1:
        raise VerificationError(
            f"{wheel} must contain exactly one *{_METADATA_SUFFIX}, "
            f"found {len(metadata_names)}: {', '.join(metadata_names) or 'none'}"
        )
    with zipfile.ZipFile(wheel) as archive:
        metadata_text = archive.read(metadata_names[0]).decode("utf-8")
    message = email.parser.Parser().parsestr(metadata_text)
    headers: list[object] = list(message.get_all("Requires-Dist") or [])
    gated_docker_requirements = 0
    for header in headers:
        if not isinstance(header, str):
            continue
        requirement, _, marker = header.partition(";")
        name_match = _REQUIREMENT_NAME.match(requirement.strip())
        if name_match is None or _normalize_name(name_match.group(0)) != DOCKER_DISTRIBUTION:
            continue
        if not _DOCKER_BUILD_MARKER.fullmatch(marker.strip()):
            raise VerificationError(
                f"{wheel} requires docker outside the {BUILD_EXTRA!r} extra: {header.strip()}"
            )
        gated_docker_requirements += 1
    if gated_docker_requirements == 0:
        raise VerificationError(
            f"{wheel} declares no docker requirement gated by the {BUILD_EXTRA!r} extra"
        )


def install_and_smoke_check(
    artifact: Path, *, uv: str, run: CommandRunner, workspace: Path
) -> None:
    """Install ``artifact`` into an isolated venv and run the smoke check from an empty cwd."""
    with tempfile.TemporaryDirectory(dir=workspace, prefix="artifact-") as raw_root:
        root = Path(raw_root)
        venv_dir = root / "venv"
        run([uv, "venv", str(venv_dir)], root)
        python = _venv_python(venv_dir)
        run([uv, "pip", "install", "--python", str(python), str(artifact)], root)
        working_dir = root / "cwd"
        working_dir.mkdir()
        run([str(python), str(SMOKE_CHECK)], working_dir)


def run_command(command: Sequence[str], cwd: Path) -> None:
    """Run an external command, raising a verification error when it fails."""
    printable = " ".join(command)
    try:
        completed = subprocess.run(  # noqa: S603 - argv is fixed and resolved here, never a shell string
            command,
            cwd=cwd,
            check=False,
            timeout=_COMMAND_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as error:
        raise VerificationError(
            f"command timed out after {_COMMAND_TIMEOUT_SECONDS}s: {printable}"
        ) from error
    if completed.returncode != 0:
        raise VerificationError(f"command exited with status {completed.returncode}: {printable}")


def _wheel_member_names(wheel: Path) -> list[str]:
    with zipfile.ZipFile(wheel) as archive:
        return archive.namelist()


def _sdist_member_names(sdist: Path) -> list[str]:
    with tarfile.open(sdist, mode="r:gz") as archive:
        return archive.getnames()


def _is_member_path(name: str, expected: str) -> bool:
    """Accept ``expected`` at the archive root or below a top-level sdist directory."""
    return name == expected or name.endswith(f"/{expected}")


def _venv_python(venv_dir: Path) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _normalize_name(name: str) -> str:
    """Normalize a distribution name the way PEP 503 does."""
    return _NAME_SEPARATORS.sub("-", name).lower()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except VerificationError as error:
        raise SystemExit(f"verification failed: {error}") from error
