"""Unit tests for the opt-in E2E availability gates in ``tests/test_integration.py``."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_integration import (
    _BUILDAH_CHECK_TIMEOUT_SECONDS,
    _DOCKER_CHECK_TIMEOUT_SECONDS,
    _ensure_buildah_available,
    _ensure_docker_available,
)


class TestDockerAvailabilityGate:
    """The opt-in gate: unset skips, set fails when Docker cannot serve the suite."""

    def test_skips_without_contacting_docker_when_e2e_flag_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINERSPEC_E2E", raising=False)

        def unexpected_check(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Docker must not be contacted when the E2E suite is not opted in")

        monkeypatch.setattr(subprocess, "run", unexpected_check)
        with pytest.raises(pytest.skip.Exception, match="CONTAINERSPEC_E2E=1"):
            _ensure_docker_available()

    @pytest.mark.parametrize(
        "check_error",
        [
            FileNotFoundError("docker"),
            subprocess.TimeoutExpired(
                cmd=["docker", "info"], timeout=_DOCKER_CHECK_TIMEOUT_SECONDS
            ),
        ],
        ids=["docker-not-installed", "daemon-timeout"],
    )
    def test_fails_when_docker_availability_check_cannot_run(
        self, monkeypatch: pytest.MonkeyPatch, check_error: Exception
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")

        def raise_check_error(*_args: object, **_kwargs: object) -> None:
            raise check_error

        monkeypatch.setattr(subprocess, "run", raise_check_error)
        with pytest.raises(pytest.fail.Exception, match="could not run"):
            _ensure_docker_available()

    def test_fails_when_the_daemon_is_unreachable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")
        unreachable = "Cannot connect to the Docker daemon at unix:///var/run/docker.sock"
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["docker", "info"], returncode=1, stderr=unreachable.encode()
            ),
        )
        with pytest.raises(pytest.fail.Exception, match=unreachable):
            _ensure_docker_available()

    def test_checks_the_daemon_with_a_bounded_timeout(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_E2E", "1")
        commands: list[object] = []
        check_timeouts: list[object] = []

        def record_check(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            commands.append(args[0])
            check_timeouts.append(kwargs.get("timeout"))
            return subprocess.CompletedProcess(args=["docker", "info"], returncode=0, stderr=b"")

        monkeypatch.setattr(subprocess, "run", record_check)
        _ensure_docker_available()

        assert commands == [["docker", "info"]]
        assert check_timeouts == [_DOCKER_CHECK_TIMEOUT_SECONDS]


class TestBuildahAvailabilityGate:
    """The Buildah opt-in gate: unset skips, set fails closed when Buildah is unusable."""

    def test_skips_without_contacting_buildah_when_flag_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINERSPEC_BUILDAH_E2E", raising=False)

        def unexpected_check(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Buildah must not be contacted when CONTAINERSPEC_BUILDAH_E2E is unset")

        monkeypatch.setattr(subprocess, "run", unexpected_check)
        with pytest.raises(pytest.skip.Exception, match="CONTAINERSPEC_BUILDAH_E2E=1"):
            _ensure_buildah_available()

    def test_fails_when_buildah_binary_is_missing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: None)
        with pytest.raises(pytest.fail.Exception, match="not on PATH"):
            _ensure_buildah_available()

    @pytest.mark.parametrize(
        "check_error",
        [
            FileNotFoundError("buildah"),
            subprocess.TimeoutExpired(
                cmd=["buildah", "--version"], timeout=_BUILDAH_CHECK_TIMEOUT_SECONDS
            ),
        ],
        ids=["exec-failed", "version-timeout"],
    )
    def test_fails_when_buildah_version_cannot_run(
        self, monkeypatch: pytest.MonkeyPatch, check_error: Exception
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/buildah")

        def raise_check_error(*_args: object, **_kwargs: object) -> None:
            raise check_error

        monkeypatch.setattr(subprocess, "run", raise_check_error)
        with pytest.raises(pytest.fail.Exception, match="could not run"):
            _ensure_buildah_available()

    def test_fails_when_buildah_version_exits_nonzero(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/buildah")
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["buildah", "--version"], returncode=1, stderr=b"storage error"
            ),
        )
        with pytest.raises(pytest.fail.Exception, match="storage error"):
            _ensure_buildah_available()

    def test_fail_on_skip_exits_nonzero_when_buildah_e2e_flag_is_unset(self) -> None:
        env = os.environ.copy()
        env.pop("CONTAINERSPEC_BUILDAH_E2E", None)
        integration_file = Path(__file__).resolve().with_name("test_integration.py")
        result = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "pytest",
                str(integration_file),
                "-m",
                "buildah_e2e",
                "--fail-on-skip",
                "-q",
                "--no-header",
                # Skip the project's parallel addopts: a nested xdist session inside
                # this one can lose its terminal summary, which is what this test reads.
                "-o",
                "addopts=",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode != 0
        assert "--fail-on-skip" in result.stdout
        assert "skipped" in result.stdout
