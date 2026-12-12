"""Unit tests for the opt-in E2E availability gates in ``tests/test_integration.py``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

import tests.test_integration as test_integration
from tests.test_integration import (
    _BUILDAH_CHECK_TIMEOUT_SECONDS,
    _DOCKER_CHECK_TIMEOUT_SECONDS,
    _E2E_DOCKERFILE_SYNTAX,
    _PIN_DIGEST_ATTEMPTS,
    _PIN_DIGEST_TIMEOUT_SECONDS,
    _ensure_buildah_available,
    _ensure_docker_available,
    _pin_e2e_image,
    _pin_e2e_syntax,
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


class TestE2eDigestPinning:
    """Unit tests for once-per-session E2E image and syntax digest pinning."""

    _VALID_DIGEST = "sha256:" + "a" * 64

    def test_resolves_once_and_caches_per_ref(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[object] = []

        def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
            calls.append((args[0], kwargs.get("timeout")))
            return subprocess.CompletedProcess(
                args=list(args[0]) if isinstance(args[0], list) else [],
                returncode=0,
                stdout=json.dumps(self._VALID_DIGEST).encode(),
                stderr=b"",
            )

        monkeypatch.setattr(subprocess, "run", fake_run)

        first = _pin_e2e_image("alpine:3.20")
        second = _pin_e2e_image("alpine:3.20")

        assert first == f"alpine:3.20@{self._VALID_DIGEST}"
        assert second == first
        assert calls == [
            (
                [
                    "docker",
                    "buildx",
                    "imagetools",
                    "inspect",
                    "alpine:3.20",
                    "--format",
                    "{{json .Manifest.Digest}}",
                ],
                _PIN_DIGEST_TIMEOUT_SECONDS,
            )
        ]

    def test_returns_already_pinned_ref_without_calling_docker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        already_pinned = f"alpine:3.20@{self._VALID_DIGEST}"

        def unexpected_run(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Already-pinned refs must not invoke docker buildx imagetools")

        monkeypatch.setattr(subprocess, "run", unexpected_run)
        assert _pin_e2e_image(already_pinned) == already_pinned

    @pytest.mark.parametrize(
        "transient_failure",
        [
            pytest.param(
                subprocess.CompletedProcess(
                    args=[],
                    returncode=1,
                    stdout=b"",
                    stderr=b"unexpected status from HEAD request: 502 Bad Gateway",
                ),
                id="http-502",
            ),
            pytest.param(
                subprocess.TimeoutExpired(
                    cmd=["docker", "buildx", "imagetools", "inspect"],
                    timeout=_PIN_DIGEST_TIMEOUT_SECONDS,
                ),
                id="timeout",
            ),
        ],
    )
    def test_retries_transient_registry_errors_and_succeeds(
        self,
        monkeypatch: pytest.MonkeyPatch,
        transient_failure: subprocess.CompletedProcess[bytes] | subprocess.TimeoutExpired,
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        sleeps: list[float] = []
        monkeypatch.setattr(time, "sleep", sleeps.append)
        attempts = 0

        def flaky_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
            nonlocal attempts
            attempts += 1
            if attempts < _PIN_DIGEST_ATTEMPTS:
                if isinstance(transient_failure, Exception):
                    raise transient_failure
                return transient_failure
            return subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(self._VALID_DIGEST).encode(),
                stderr=b"",
            )

        monkeypatch.setattr(subprocess, "run", flaky_run)

        assert _pin_e2e_image("node:22-slim") == f"node:22-slim@{self._VALID_DIGEST}"
        assert attempts == _PIN_DIGEST_ATTEMPTS
        assert sleeps == [1, 2]

    def test_fails_immediately_on_non_transient_registry_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        attempts = 0

        def failing_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[bytes]:
            nonlocal attempts
            attempts += 1
            return subprocess.CompletedProcess(
                args=[],
                returncode=1,
                stdout=b"",
                stderr=b"ERROR: docker.io/library/nonexistent:tag: not found",
            )

        monkeypatch.setattr(subprocess, "run", failing_run)
        with pytest.raises(pytest.fail.Exception, match="not found"):
            _pin_e2e_image("nonexistent:tag")
        assert attempts == 1

    @pytest.mark.parametrize(
        "stdout",
        [
            pytest.param(b"not-json", id="invalid-json"),
            pytest.param(b'"sha256:short"', id="short-digest"),
            pytest.param(b"null", id="null-digest"),
        ],
    )
    def test_fails_closed_on_malformed_inspect_output(
        self, monkeypatch: pytest.MonkeyPatch, stdout: bytes
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=[], returncode=0, stdout=stdout, stderr=b""
            ),
        )
        with pytest.raises(pytest.fail.Exception, match="invalid"):
            _pin_e2e_image("alpine:3.20")

    def test_pin_e2e_syntax_pins_default_dockerfile_frontend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=[],
                returncode=0,
                stdout=json.dumps(self._VALID_DIGEST).encode(),
                stderr=b"",
            ),
        )
        assert _pin_e2e_syntax() == f"{_E2E_DOCKERFILE_SYNTAX}@{self._VALID_DIGEST}"
