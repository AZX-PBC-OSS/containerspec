"""Unit tests for the opt-in E2E availability gates in ``tests/test_integration.py``."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

import tests.test_integration as test_integration
from tests.test_integration import (
    _BUILDAH_CHECK_TIMEOUT_SECONDS,
    _DOCKER_CHECK_TIMEOUT_SECONDS,
    _DOCKER_IMAGE_INSPECT_TIMEOUT_SECONDS,
    _E2E_DOCKERFILE_SYNTAX,
    _PIN_DIGEST_ATTEMPTS,
    _PIN_DIGEST_TIMEOUT_SECONDS,
    _ensure_buildah_available,
    _ensure_docker_available,
    _pin_e2e_image,
    _pin_e2e_syntax,
)


def _registry_digest(digest: str) -> subprocess.CompletedProcess[bytes]:
    """A successful ``docker buildx imagetools inspect`` result."""
    return subprocess.CompletedProcess(
        args=[], returncode=0, stdout=json.dumps(digest).encode(), stderr=b""
    )


def _registry_failure(stderr: str) -> subprocess.CompletedProcess[bytes]:
    """A failing ``docker buildx imagetools inspect`` result."""
    return subprocess.CompletedProcess(args=[], returncode=1, stdout=b"", stderr=stderr.encode())


def _fake_docker_cli(
    calls: list[list[str]],
    *,
    repo_digests: list[str] | None = None,
    inspect_error: Exception | None = None,
    registry: Sequence[subprocess.CompletedProcess[bytes] | Exception] = (),
    timeouts: list[object] | None = None,
) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    """Stand in for the two docker CLI calls the digest pinning helpers make.

    ``docker image inspect`` answers from local metadata, while
    ``docker buildx imagetools inspect`` replays ``registry`` in order, so a test
    states exactly what the daemon knows and what the registry returns.
    """
    remaining = list(registry)

    def run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        calls.append(list(args))
        if timeouts is not None:
            timeouts.append(kwargs.get("timeout"))
        if args[1:3] == ["image", "inspect"]:
            if inspect_error is not None:
                raise inspect_error
            if repo_digests is None:
                return subprocess.CompletedProcess(
                    args=args, returncode=1, stdout=b"", stderr=b"no such image"
                )
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout=json.dumps(repo_digests).encode(), stderr=b""
            )
        if not remaining:
            pytest.fail(f"unexpected docker call: {args}")
        outcome = remaining.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return run


def _registry_attempts(calls: Sequence[Sequence[str]]) -> int:
    """Count registry digest lookups in a recorded docker CLI call log."""
    return sum(1 for call in calls if list(call[1:3]) == ["buildx", "imagetools"])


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


class TestIntegrationTempdirIsolation:
    @pytest.mark.parametrize("marker", ["e2e", "buildah_e2e"])
    def test_marked_tests_keep_the_host_temp_root(self, tmp_path: Path, marker: str) -> None:
        host_temp = tmp_path / "host-temp"
        host_temp.mkdir()
        test_file = tmp_path / "test_marked_tempdir.py"
        test_file.write_text(
            f"""\
import os
import tempfile
from pathlib import Path

import pytest


@pytest.mark.{marker}
def test_uses_host_tempdir(_isolate_tempdir: Path) -> None:
    expected = Path(os.environ["TMPDIR"])
    assert _isolate_tempdir == expected
    assert Path(tempfile.gettempdir()) == expected
    for name in ("TMPDIR", "TEMP", "TMP"):
        assert os.environ[name] == str(expected)
    with tempfile.TemporaryDirectory() as temporary:
        assert Path(temporary).parent == expected
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        for name in ("TMPDIR", "TEMP", "TMP"):
            env[name] = str(host_temp)

        # Anchor config and cwd to the repo root so this passes regardless of
        # where the outer pytest session was launched; cwd also puts the root
        # on sys.path for `-p tests.conftest`.
        repo_root = Path(__file__).resolve().parents[1]
        result = subprocess.run(  # noqa: S603  # fixed current interpreter and pytest arguments
            [
                sys.executable,
                "-m",
                "pytest",
                "-c",
                str(repo_root / "pyproject.toml"),
                "-p",
                "tests.conftest",
                str(test_file),
                "-o",
                "addopts=",
                "--strict-markers",
                "-q",
                "--no-header",
            ],
            env=env,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 passed" in result.stdout


class TestE2eDigestPinning:
    """Unit tests for once-per-session E2E image and syntax digest pinning."""

    _VALID_DIGEST = "sha256:" + "a" * 64
    _OTHER_DIGEST = "sha256:" + "b" * 64

    def test_uses_the_digest_the_local_daemon_records_once_per_ref(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        timeouts: list[object] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls, repo_digests=[f"alpine@{self._VALID_DIGEST}"], timeouts=timeouts
            ),
        )

        first = _pin_e2e_image("alpine:3.20")
        second = _pin_e2e_image("alpine:3.20")

        assert first == f"alpine:3.20@{self._VALID_DIGEST}"
        assert second == first
        assert calls == [
            ["docker", "image", "inspect", "alpine:3.20", "--format", "{{json .RepoDigests}}"]
        ]
        assert timeouts == [_DOCKER_IMAGE_INSPECT_TIMEOUT_SECONDS]

    def test_prefers_the_digest_for_the_requested_repository(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                repo_digests=[
                    f"mirror.internal/library/alpine@{self._OTHER_DIGEST}",
                    f"docker.io/library/alpine@{self._VALID_DIGEST}",
                ],
            ),
        )

        assert _pin_e2e_image("alpine:3.20") == f"alpine:3.20@{self._VALID_DIGEST}"

    def test_ignores_repository_digests_recorded_for_another_repository(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                repo_digests=[f"mirror.internal/alpine@{self._OTHER_DIGEST}"],
                registry=[_registry_digest(self._VALID_DIGEST)],
            ),
        )

        assert _pin_e2e_image("alpine:3.20") == f"alpine:3.20@{self._VALID_DIGEST}"

    @pytest.mark.parametrize(
        "inspect_error",
        [
            pytest.param(None, id="image-not-present"),
            pytest.param(
                subprocess.TimeoutExpired(cmd=["docker", "image", "inspect"], timeout=15),
                id="daemon-timeout",
            ),
        ],
    )
    def test_asks_the_registry_when_the_daemon_holds_no_repository_digest(
        self, monkeypatch: pytest.MonkeyPatch, inspect_error: Exception | None
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        timeouts: list[object] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                inspect_error=inspect_error,
                registry=[_registry_digest(self._VALID_DIGEST)],
                timeouts=timeouts,
            ),
        )

        assert _pin_e2e_image("alpine:3.20") == f"alpine:3.20@{self._VALID_DIGEST}"
        assert timeouts == [_DOCKER_IMAGE_INSPECT_TIMEOUT_SECONDS, _PIN_DIGEST_TIMEOUT_SECONDS]
        assert calls == [
            ["docker", "image", "inspect", "alpine:3.20", "--format", "{{json .RepoDigests}}"],
            [
                "docker",
                "buildx",
                "imagetools",
                "inspect",
                "alpine:3.20",
                "--format",
                "{{json .Manifest.Digest}}",
            ],
        ]

    def test_returns_already_pinned_ref_without_calling_docker(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        already_pinned = f"alpine:3.20@{self._VALID_DIGEST}"

        def unexpected_run(*_args: object, **_kwargs: object) -> None:
            pytest.fail("Already-pinned refs must not contact Docker")

        monkeypatch.setattr(subprocess, "run", unexpected_run)
        assert _pin_e2e_image(already_pinned) == already_pinned

    @pytest.mark.parametrize(
        "transient_failure",
        [
            pytest.param(
                _registry_failure("unexpected status from HEAD request: 502 Bad Gateway"),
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
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                registry=[
                    *([transient_failure] * (_PIN_DIGEST_ATTEMPTS - 1)),
                    _registry_digest(self._VALID_DIGEST),
                ],
            ),
        )

        assert _pin_e2e_image("node:22-slim") == f"node:22-slim@{self._VALID_DIGEST}"
        assert _registry_attempts(calls) == _PIN_DIGEST_ATTEMPTS
        assert sleeps == [1, 2]

    def test_fails_fast_on_registry_rate_limit_with_remediation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        sleeps: list[float] = []
        monkeypatch.setattr(time, "sleep", sleeps.append)
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                registry=[
                    _registry_failure(
                        "ERROR: unexpected status from HEAD request to "
                        "https://registry-1.docker.io/v2/library/node/manifests/22-slim: "
                        "429 Too Many Requests"
                    )
                ],
            ),
        )

        with pytest.raises(pytest.fail.Exception, match="rate limited") as exc_info:
            _pin_e2e_image("node:22-slim")
        assert "docker login" in str(exc_info.value)
        assert sleeps == []
        assert _registry_attempts(calls) == 1

    def test_fails_immediately_on_non_transient_registry_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                registry=[_registry_failure("ERROR: docker.io/library/nonexistent:tag: not found")],
            ),
        )

        with pytest.raises(pytest.fail.Exception, match="not found"):
            _pin_e2e_image("nonexistent:tag")
        assert _registry_attempts(calls) == 1

    @pytest.mark.parametrize(
        "stdout",
        [
            pytest.param(b"not-json", id="invalid-json"),
            pytest.param(b'"sha256:short"', id="short-digest"),
            pytest.param(b"null", id="null-digest"),
        ],
    )
    def test_fails_closed_on_malformed_registry_digest_output(
        self, monkeypatch: pytest.MonkeyPatch, stdout: bytes
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(
                calls,
                registry=[
                    subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr=b"")
                ],
            ),
        )

        with pytest.raises(pytest.fail.Exception, match="invalid"):
            _pin_e2e_image("alpine:3.20")

    def test_pin_e2e_syntax_pins_the_default_dockerfile_frontend(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(test_integration, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(calls, registry=[_registry_digest(self._VALID_DIGEST)]),
        )

        assert _pin_e2e_syntax() == f"{_E2E_DOCKERFILE_SYNTAX}@{self._VALID_DIGEST}"
