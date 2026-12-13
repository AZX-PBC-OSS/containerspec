"""Behavioural tests for ``scripts/verify_dist.py``."""

from __future__ import annotations

import importlib.util
import io
import os
import re
import subprocess
import sys
import tarfile
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "verify_dist.py"
_REPO_ROOT = _SCRIPT_PATH.parents[1]
_WHEEL_NAME = "containerspec-0.8.0-py3-none-any.whl"
_SDIST_NAME = "containerspec-0.8.0.tar.gz"
_DIST_INFO = "containerspec-0.8.0.dist-info"
_SDIST_ROOT = "containerspec-0.8.0"
_PACKAGE_DATA = ("containerspec/py.typed", "containerspec/uv_pins.json")
_GATED_DOCKER = ('docker>=7.2.0; extra == "build"',)


@pytest.fixture(scope="module")
def verify_dist() -> ModuleType:
    """Load the verification script once for the whole module."""
    module_name = "_verify_dist_script"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class RecordedCall:
    """One external command the verifier asked to run."""

    command: tuple[str, ...]
    cwd: Path
    cwd_entries: tuple[str, ...]


class RecordingRunner:
    """Record every external command without running it."""

    def __init__(self) -> None:
        self.calls: list[RecordedCall] = []

    def __call__(self, command: Sequence[str], cwd: Path) -> None:
        entries = tuple(sorted(entry.name for entry in cwd.iterdir()))
        self.calls.append(RecordedCall(tuple(command), cwd, entries))


class BuildingRunner(RecordingRunner):
    """Record commands and produce a realistic wheel and sdist for ``uv build``."""

    def __init__(self, *, wheel_members: Sequence[str] = _PACKAGE_DATA) -> None:
        super().__init__()
        self._wheel_members = wheel_members

    def __call__(self, command: Sequence[str], cwd: Path) -> None:
        super().__call__(command, cwd)
        if len(command) > 1 and command[1] == "build":
            out_dir = Path(command[command.index("--out-dir") + 1])
            write_wheel(out_dir / _WHEEL_NAME, members=self._wheel_members)
            write_sdist(out_dir / _SDIST_NAME)


def write_wheel(
    path: Path,
    *,
    requires: Sequence[str] = _GATED_DOCKER,
    members: Sequence[str] = _PACKAGE_DATA,
) -> Path:
    """Write a synthetic wheel whose ``METADATA`` carries ``requires``."""
    metadata = "\n".join(
        [
            "Metadata-Version: 2.4",
            "Name: containerspec",
            "Version: 0.8.0",
            *(f"Requires-Dist: {requirement}" for requirement in requires),
            "",
            "",
        ]
    )
    with zipfile.ZipFile(path, "w") as archive:
        for member in members:
            archive.writestr(member, b"")
        archive.writestr(f"{_DIST_INFO}/METADATA", metadata)
    return path


def write_sdist(path: Path, *, members: Sequence[str] = _PACKAGE_DATA) -> Path:
    """Write a synthetic sdist rooted at the usual ``name-version`` directory."""
    with tarfile.open(path, "w:gz") as archive:
        archive.addfile(_member_info(f"{_SDIST_ROOT}/PKG-INFO"), io.BytesIO())
        for member in members:
            archive.addfile(_member_info(f"{_SDIST_ROOT}/src/{member}"), io.BytesIO())
    return path


def _member_info(name: str) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.size = 0
    return info


def write_dist(
    dist_dir: Path,
    *,
    requires: Sequence[str] = _GATED_DOCKER,
    wheel_members: Sequence[str] = _PACKAGE_DATA,
    sdist_members: Sequence[str] = _PACKAGE_DATA,
    wheels: int = 1,
    sdists: int = 1,
) -> None:
    """Write the requested number of synthetic archives into ``dist_dir``."""
    for index in range(wheels):
        suffix = "" if wheels == 1 else f"-{index}"
        write_wheel(
            dist_dir / f"containerspec-0.8.0{suffix}-py3-none-any.whl",
            requires=requires,
            members=wheel_members,
        )
    for index in range(sdists):
        suffix = "" if sdists == 1 else f"-{index}"
        write_sdist(dist_dir / f"containerspec-0.8.0{suffix}.tar.gz", members=sdist_members)


@pytest.fixture
def dist_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "dist"
    directory.mkdir()
    return directory


def snapshot(dist_dir: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in dist_dir.iterdir()}


@pytest.mark.parametrize(
    "requires",
    [
        ('docker>=7.2.0; extra == "build"',),
        ("docker>=7.2.0; extra == 'build'",),
        ('Docker>=7.2.0; extra == "build"',),
    ],
)
def test_dist_directory_verification_accepts_a_build_gated_docker_requirement(
    verify_dist: ModuleType, dist_dir: Path, requires: Sequence[str]
) -> None:
    write_dist(dist_dir, requires=requires)
    before = snapshot(dist_dir)
    runner = RecordingRunner()

    verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert snapshot(dist_dir) == before
    assert not any(call.command[1:2] == ("build",) for call in runner.calls)
    installs = [call.command[-1] for call in runner.calls if "install" in call.command]
    assert installs == [str(dist_dir / _WHEEL_NAME), str(dist_dir / _SDIST_NAME)]
    smoke_calls = [
        call for call in runner.calls if call.command[-1:] == (str(verify_dist.SMOKE_CHECK),)
    ]
    assert len(smoke_calls) == 2
    for call in smoke_calls:
        assert call.cwd != dist_dir
        assert call.cwd_entries == ()


def test_relative_dist_directory_installs_paths_valid_from_each_subprocess_cwd(
    verify_dist: ModuleType, dist_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The release command's ``--dist-dir dist`` must survive the install cwd switch."""
    write_dist(dist_dir)
    runner = RecordingRunner()
    monkeypatch.chdir(dist_dir.parent)

    verify_dist.verify_distribution(Path("dist"), uv="uv", run=runner)

    install_calls = [call for call in runner.calls if call.command[1:3] == ("pip", "install")]
    installed = [Path(call.command[-1]).name for call in install_calls]
    assert installed == [_WHEEL_NAME, _SDIST_NAME]
    for call in install_calls:
        assert (call.cwd / call.command[-1]).is_file()


def test_wheel_and_sdist_smoke_checks_use_separate_virtual_environments(
    verify_dist: ModuleType, dist_dir: Path
) -> None:
    write_dist(dist_dir)
    runner = RecordingRunner()

    verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    venv_calls = [call for call in runner.calls if call.command[1:2] == ("venv",)]
    install_calls = [call for call in runner.calls if call.command[1:3] == ("pip", "install")]
    smoke_calls = [
        call for call in runner.calls if call.command[-1:] == (str(verify_dist.SMOKE_CHECK),)
    ]
    assert len(venv_calls) == len(install_calls) == len(smoke_calls) == 2
    venv_roots = [Path(call.command[-1]) for call in venv_calls]
    assert len(set(venv_roots)) == 2
    for venv_call, install_call, smoke_call in zip(
        venv_calls, install_calls, smoke_calls, strict=True
    ):
        venv_root = Path(venv_call.command[-1])
        python = Path(install_call.command[install_call.command.index("--python") + 1])
        assert python.is_relative_to(venv_root)
        assert smoke_call.command[0] == str(python)


def test_verification_rejects_missing_archives(verify_dist: ModuleType, dist_dir: Path) -> None:
    runner = RecordingRunner()

    with pytest.raises(verify_dist.VerificationError, match="expected exactly one wheel"):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize(
    ("wheels", "sdists", "message"),
    [
        (0, 1, "expected exactly one wheel"),
        (2, 1, "expected exactly one wheel"),
        (1, 0, "expected exactly one sdist"),
        (1, 2, "expected exactly one sdist"),
    ],
)
def test_verification_rejects_wrong_archive_counts(
    verify_dist: ModuleType, dist_dir: Path, wheels: int, sdists: int, message: str
) -> None:
    write_dist(dist_dir, wheels=wheels, sdists=sdists)
    runner = RecordingRunner()

    with pytest.raises(verify_dist.VerificationError, match=message):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize("missing", _PACKAGE_DATA)
def test_verification_rejects_wheel_missing_package_data(
    verify_dist: ModuleType, dist_dir: Path, missing: str
) -> None:
    write_dist(dist_dir, wheel_members=tuple(m for m in _PACKAGE_DATA if m != missing))
    runner = RecordingRunner()

    with pytest.raises(
        verify_dist.VerificationError, match=f"does not contain {re.escape(missing)}"
    ):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize("misplaced", _PACKAGE_DATA)
def test_verification_rejects_wheel_package_data_outside_the_package_root(
    verify_dist: ModuleType, dist_dir: Path, misplaced: str
) -> None:
    members = tuple(f"src/{member}" if member == misplaced else member for member in _PACKAGE_DATA)
    write_dist(dist_dir, wheel_members=members)
    runner = RecordingRunner()

    with pytest.raises(
        verify_dist.VerificationError, match=f"does not contain {re.escape(misplaced)}"
    ):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize("missing", _PACKAGE_DATA)
def test_verification_rejects_sdist_missing_package_data(
    verify_dist: ModuleType, dist_dir: Path, missing: str
) -> None:
    write_dist(dist_dir, sdist_members=tuple(m for m in _PACKAGE_DATA if m != missing))
    runner = RecordingRunner()

    with pytest.raises(
        verify_dist.VerificationError, match=f"does not contain {re.escape(missing)}"
    ):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize("requires", [(), ("tors>=0.23.4",)])
def test_verification_rejects_wheel_without_a_gated_docker_requirement(
    verify_dist: ModuleType, dist_dir: Path, requires: Sequence[str]
) -> None:
    write_dist(dist_dir, requires=requires)
    runner = RecordingRunner()

    with pytest.raises(
        verify_dist.VerificationError,
        match="declares no docker requirement gated by the 'build' extra",
    ):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize(
    "requirement",
    [
        "docker>=7.2.0",
        'docker>=7.2.0; extra == "dev"',
        'docker>=7.2.0; python_version >= "3.12"',
    ],
)
def test_verification_rejects_docker_required_outside_the_build_extra(
    verify_dist: ModuleType, dist_dir: Path, requirement: str
) -> None:
    write_dist(dist_dir, requires=(requirement,))
    runner = RecordingRunner()

    with pytest.raises(verify_dist.VerificationError, match="outside the 'build' extra"):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


def test_verification_rejects_docker_available_outside_build_through_an_alternative_marker(
    verify_dist: ModuleType, dist_dir: Path
) -> None:
    write_dist(
        dist_dir,
        requires=('docker>=7.2.0; extra == "build" or python_version == "3.13"',),
    )
    runner = RecordingRunner()

    with pytest.raises(verify_dist.VerificationError, match="outside the 'build' extra"):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


def test_verification_rejects_an_ungated_docker_requirement_alongside_a_gated_one(
    verify_dist: ModuleType, dist_dir: Path
) -> None:
    write_dist(
        dist_dir,
        requires=('docker>=7.2.0; extra == "build"', "docker>=7.2.0"),
    )
    runner = RecordingRunner()

    with pytest.raises(verify_dist.VerificationError, match="outside the 'build' extra"):
        verify_dist.verify_distribution(dist_dir, uv="uv", run=runner)

    assert runner.calls == []


@pytest.mark.parametrize("argv", [[], ["--build", "--dist-dir", "dist"]])
def test_main_requires_exactly_one_mode(verify_dist: ModuleType, argv: list[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        verify_dist.main(argv)

    assert excinfo.value.code == 2


def test_main_fails_closed_when_uv_is_not_on_path(
    verify_dist: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty-path"))

    with pytest.raises(verify_dist.VerificationError, match="uv executable not found"):
        verify_dist.main(["--dist-dir", str(tmp_path)])


@pytest.mark.parametrize(
    ("argv", "expect_build"),
    [
        pytest.param(["--build"], True, id="build-mode"),
        pytest.param(["--dist-dir", "dist"], False, id="dist-dir-mode"),
    ],
)
def test_main_dispatches_both_verification_modes(
    verify_dist: ModuleType,
    dist_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expect_build: bool,
) -> None:
    write_dist(dist_dir)
    monkeypatch.chdir(dist_dir.parent)
    runner = BuildingRunner()
    monkeypatch.setattr(verify_dist, "require_uv", lambda: "uv")
    monkeypatch.setattr(verify_dist, "run_command", runner)

    assert verify_dist.main(argv) == 0

    build_calls = [call for call in runner.calls if call.command[1:2] == ("build",)]
    assert len(build_calls) == (1 if expect_build else 0)
    smoke_calls = [
        call for call in runner.calls if call.command[-1:] == (str(verify_dist.SMOKE_CHECK),)
    ]
    assert len(smoke_calls) == 2
    if not expect_build:
        installs = [
            call.command[-1] for call in runner.calls if call.command[1:3] == ("pip", "install")
        ]
        assert installs == [
            str((dist_dir / _WHEEL_NAME).resolve()),
            str((dist_dir / _SDIST_NAME).resolve()),
        ]


def test_smoke_check_fails_when_docker_is_importable(
    verify_dist: ModuleType, tmp_path: Path
) -> None:
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "docker.py").write_text("", encoding="utf-8")
    empty_cwd = tmp_path / "cwd"
    empty_cwd.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(stub_dir)

    result = subprocess.run(  # noqa: S603  # fixed interpreter and repo smoke script
        [sys.executable, "-S", str(verify_dist.SMOKE_CHECK)],
        cwd=empty_cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode != 0
    assert result.stdout == ""
    assert "'docker' is installed" in result.stderr
    assert "'build' extra" in result.stderr


def test_build_mode_builds_in_a_temporary_directory_and_verifies_it(
    verify_dist: ModuleType,
) -> None:
    runner = BuildingRunner()

    verify_dist.build_and_verify(uv="uv", run=runner)

    build_call = runner.calls[0]
    assert build_call.command[1] == "build"
    assert build_call.cwd == _REPO_ROOT
    out_dir = Path(build_call.command[build_call.command.index("--out-dir") + 1])
    assert out_dir != _REPO_ROOT / "dist"
    assert not out_dir.exists()
    assert len([call for call in runner.calls if call.command[1:2] == ("venv",)]) == 2


def test_build_mode_removes_its_temporary_directory_after_a_failed_verification(
    verify_dist: ModuleType,
) -> None:
    runner = BuildingRunner(wheel_members=("containerspec/py.typed",))

    with pytest.raises(verify_dist.VerificationError, match=re.escape("uv_pins.json")):
        verify_dist.build_and_verify(uv="uv", run=runner)

    build_call = runner.calls[0]
    out_dir = Path(build_call.command[build_call.command.index("--out-dir") + 1])
    assert not out_dir.exists()


def test_build_mode_cleans_temporary_directories_when_a_smoke_check_fails(
    verify_dist: ModuleType, _isolate_tempdir: Path
) -> None:
    runner = BuildingRunner()

    def fail_smoke_check(command: Sequence[str], cwd: Path) -> None:
        runner(command, cwd)
        if tuple(command[-1:]) == (str(verify_dist.SMOKE_CHECK),):
            raise verify_dist.VerificationError("smoke check failed")

    with pytest.raises(verify_dist.VerificationError, match="smoke check failed"):
        verify_dist.build_and_verify(uv="uv", run=fail_smoke_check)

    assert list(_isolate_tempdir.iterdir()) == []


def test_run_command_raises_a_verification_error_for_a_nonzero_exit(
    verify_dist: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(verify_dist.VerificationError, match="status 23"):
        verify_dist.run_command(
            [sys.executable, "-c", "raise SystemExit(23)"],
            tmp_path,
        )


def test_run_command_bounds_external_processes_with_a_timeout(
    verify_dist: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(verify_dist, "_COMMAND_TIMEOUT_SECONDS", 0.1)

    with pytest.raises(verify_dist.VerificationError, match="timed out"):
        verify_dist.run_command(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            tmp_path,
        )
