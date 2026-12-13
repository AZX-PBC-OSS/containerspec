"""Offline tests for the Docker and Buildah E2E gates, digest pinning, and registry lifecycle."""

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

import tests.integration.helpers as e2e_helpers
from tests.integration.helpers import (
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
    _provisioned_registry,
    _temporary_buildx_container_builder,
    _xdist_worker_count,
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

    def test_session_fixture_checks_the_daemon_once_for_multiple_tests(
        self, tmp_path: Path
    ) -> None:
        docker_calls = tmp_path / "docker-calls"
        fake_bin = tmp_path / "bin"
        fake_bin.mkdir()
        fake_docker = fake_bin / "docker"
        fake_docker.write_text(
            '#!/bin/sh\nprintf \'%s\\n\' "$*" >> "$DOCKER_CALL_LOG"\n', encoding="utf-8"
        )
        fake_docker.chmod(0o755)
        test_file = tmp_path / "test_docker_fixture_scope.py"
        test_file.write_text(
            """\
import pytest

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


def test_first_docker_case() -> None:
    pass


def test_second_docker_case() -> None:
    pass
""",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["CONTAINERSPEC_E2E"] = "1"
        env["DOCKER_CALL_LOG"] = str(docker_calls)
        env["PATH"] = f"{fake_bin}{os.pathsep}{env['PATH']}"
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
                "-p",
                "tests.integration.conftest",
                str(test_file),
                "-o",
                "addopts=",
                "--strict-markers",
                "--fail-on-skip",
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
        assert "2 passed" in result.stdout
        calls = docker_calls.read_text(encoding="utf-8").splitlines()
        assert calls == ["info"]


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

    @pytest.mark.parametrize(
        ("worker_input", "expected"),
        [
            pytest.param(None, 1, id="absent"),
            pytest.param({"workercount": 1}, 1, id="single-worker"),
            pytest.param({"workercount": 4}, 4, id="four-workers"),
            pytest.param({"workercount": True}, 1, id="bool-ignored"),
        ],
    )
    def test_xdist_worker_count_reads_config_workerinput(
        self,
        request: pytest.FixtureRequest,
        monkeypatch: pytest.MonkeyPatch,
        worker_input: dict[str, object] | None,
        expected: int,
    ) -> None:
        if worker_input is None:
            monkeypatch.delattr(request.config, "workerinput", raising=False)
        else:
            monkeypatch.setattr(request.config, "workerinput", worker_input, raising=False)
        assert _xdist_worker_count(request.config) == expected

    def test_fails_before_checking_path_when_running_under_parallel_workers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")

        def unexpected_which(_name: str) -> None:
            pytest.fail("shutil.which must not be called when parallel workers are rejected")

        monkeypatch.setattr(shutil, "which", unexpected_which)
        with pytest.raises(pytest.fail.Exception, match="2 xdist workers") as exc_info:
            _ensure_buildah_available(worker_count=2)
        assert "-n 0" in str(exc_info.value)

    def test_skips_under_parallel_workers_when_flag_is_unset(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("CONTAINERSPEC_BUILDAH_E2E", raising=False)
        with pytest.raises(pytest.skip.Exception, match="CONTAINERSPEC_BUILDAH_E2E=1"):
            _ensure_buildah_available(worker_count=4)

    def test_succeeds_for_serial_execution_when_buildah_is_available(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("CONTAINERSPEC_BUILDAH_E2E", "1")
        monkeypatch.setattr(shutil, "which", lambda _name: "/usr/bin/buildah")
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_args, **_kwargs: subprocess.CompletedProcess(
                args=["buildah", "--version"], returncode=0, stdout=b"buildah version 1.35\n"
            ),
        )
        _ensure_buildah_available(worker_count=1)

    def test_parallel_buildah_run_fails_closed_before_checking_path(self) -> None:
        env = os.environ.copy()
        env["CONTAINERSPEC_BUILDAH_E2E"] = "1"
        env["PATH"] = ""
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/integration/test_buildah.py",
                "-k",
                "test_buildah_oci_tarball_builds_and_caches",
                "-q",
                "--no-header",
                "--tb=short",
            ],
            env=env,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

        assert result.returncode != 0
        assert "4 xdist workers" in result.stdout
        assert "-n 0" in result.stdout

    def test_serial_buildah_run_passes_worker_guard_even_with_inherited_xdist_env(self) -> None:
        env = os.environ.copy()
        env["CONTAINERSPEC_BUILDAH_E2E"] = "1"
        env["PATH"] = ""
        env["PYTEST_XDIST_WORKER_COUNT"] = "4"
        repo_root = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "tests/integration/test_buildah.py",
                "-k",
                "test_buildah_oci_tarball_builds_and_caches",
                "-n",
                "0",
                "-q",
                "--no-header",
                "--tb=short",
            ],
            env=env,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

        assert result.returncode != 0
        assert "`buildah` is not on PATH" in result.stdout
        assert "xdist workers" not in result.stdout

    def test_fail_on_skip_exits_nonzero_when_buildah_e2e_flag_is_unset(self) -> None:
        env = os.environ.copy()
        env.pop("CONTAINERSPEC_BUILDAH_E2E", None)
        integration_file = Path(__file__).resolve().with_name("integration") / "test_buildah.py"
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
        host_temp = host_temp.resolve()
        test_file = tmp_path / "test_marked_tempdir.py"
        test_file.write_text(
            f"""\
import os
import tempfile
from pathlib import Path

import pytest


@pytest.mark.{marker}
def test_uses_host_tempdir(_isolate_tempdir: Path) -> None:
    expected = Path({str(host_temp)!r})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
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
        monkeypatch.setattr(e2e_helpers, "_PINNED_E2E_IMAGES", {})
        calls: list[list[str]] = []
        monkeypatch.setattr(
            subprocess,
            "run",
            _fake_docker_cli(calls, registry=[_registry_digest(self._VALID_DIGEST)]),
        )

        assert _pin_e2e_syntax() == f"{_E2E_DOCKERFILE_SYNTAX}@{self._VALID_DIGEST}"


class TestRegistryProvisioningLifecycle:
    """The private registry and its buildx builder are reclaimed on every exit path.

    Docker is doubled at the single ``tests.integration.helpers._docker`` seam, so
    each case describes a daemon that fails one step while still leaving the
    resources it created behind.
    """

    @pytest.fixture(autouse=True)
    def _pin_registry_offline(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep lifecycle double tests offline instead of querying registry digests."""
        monkeypatch.setattr(e2e_helpers, "_pin_e2e_image", lambda ref: ref)

    def test_failed_network_creation_still_releases_the_network(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        commands: list[tuple[str, ...]] = []

        def fail_network_create(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            commands.append(args)
            # The daemon created the network even though the client saw a failure.
            stdout = b"created-server-side\n" if args[:2] == ("network", "ls") else b""
            returncode = 1 if args[:2] == ("network", "create") else 0
            return subprocess.CompletedProcess(
                ["docker", *args], returncode, stdout=stdout, stderr=b"network create failed"
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fail_network_create)

        with (
            pytest.raises(pytest.fail.Exception, match="network create"),
            _provisioned_registry(tmp_path),
        ):
            pass

        network_create = next(args for args in commands if args[:2] == ("network", "create"))
        assert ("network", "rm", network_create[2]) in commands

    def test_failed_registry_container_creation_still_releases_the_container(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        commands: list[tuple[str, ...]] = []

        def fail_container_create(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            commands.append(args)
            # Both resources exist on the daemon even though the client reported each
            # creation as failed, which is the case reclaim has to cover.
            present = args[:2] in {("network", "ls"), ("ps", "--all")}
            returncode = 1 if args and args[0] == "run" else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=b"present\n" if present else b"",
                stderr=b"container create failed",
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fail_container_create)

        with (
            pytest.raises(pytest.fail.Exception, match="docker run"),
            _provisioned_registry(tmp_path),
        ):
            pass

        network_create = next(args for args in commands if args[:2] == ("network", "create"))
        container_create = next(args for args in commands if args and args[0] == "run")
        container_name = container_create[container_create.index("--name") + 1]
        container_removal = ("rm", "--force", container_name)
        network_removal = ("network", "rm", network_create[2])
        assert container_removal in commands
        assert commands.index(container_removal) < commands.index(network_removal)

    def test_unremovable_builder_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self._fail_builder_removal(monkeypatch)

        with (
            pytest.raises(pytest.fail.Exception, match="a build is still running"),
            _temporary_buildx_container_builder(),
        ):
            pass

    def test_unremovable_builder_does_not_replace_a_test_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._fail_builder_removal(monkeypatch)

        with (
            pytest.raises(AssertionError, match="build failed") as excinfo,
            _temporary_buildx_container_builder(),
        ):
            raise AssertionError("build failed")

        assert any(
            "a build is still running" in note for note in getattr(excinfo.value, "__notes__", [])
        )

    def test_unremovable_registry_container_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        commands: list[tuple[str, ...]] = []
        builder_name = ""

        def fail_container_removal(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            commands.append(args)
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            stdout = b""
            if args[:2] in {("network", "ls"), ("ps", "--all")}:
                stdout = b"present\n"
            elif args[0] == "port":
                stdout = b"127.0.0.1:5000/tcp -> 127.0.0.1:49153\n"
            elif args[:2] == ("buildx", "ls"):
                stdout = f"{builder_name}\n".encode()
            returncode = 1 if args[:2] == ("rm", "--force") else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=stdout,
                stderr=b"container is in use" if returncode else b"",
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fail_container_removal)
        # The readiness probe waits on a real registry port; this test covers teardown.
        monkeypatch.setattr(e2e_helpers, "_wait_for_registry", lambda host_port: None)

        with (
            pytest.raises(pytest.fail.Exception, match="container is in use"),
            _provisioned_registry(tmp_path),
        ):
            pass

        container_removal = next(args for args in commands if args[:2] == ("rm", "--force"))
        assert container_removal[2].startswith("containerspec-e2e-registry-")
        # A failed container removal must not stop the network from being reclaimed.
        assert commands[-1] == ("network", "rm", container_removal[2])
        assert not (tmp_path / "buildkitd.toml").exists()

    def test_failed_builder_inventory_is_reported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail_builder_inventory(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            returncode = 1 if args[:2] in {("buildx", "inspect"), ("buildx", "ls")} else 0
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stderr=b"cannot connect to the Docker daemon" if returncode else b"",
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fail_builder_inventory)

        with (
            pytest.raises(pytest.fail.Exception, match="cannot connect to the Docker daemon"),
            _temporary_buildx_container_builder(),
        ):
            pass

    @pytest.mark.parametrize("resource", ["network", "container"])
    def test_failed_registry_inventory_is_reported(
        self, resource: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder_name = ""

        def fail_resource_inventory(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            failed_probe = (resource == "network" and args[:2] == ("network", "ls")) or (
                resource == "container" and args[:2] == ("ps", "--all")
            )
            stdout = b""
            if args[:2] in {("network", "ls"), ("ps", "--all")}:
                stdout = b"present\n"
            elif args[0] == "port":
                stdout = b"127.0.0.1:5000/tcp -> 127.0.0.1:49153\n"
            elif args[:2] == ("buildx", "ls"):
                stdout = f"{builder_name}\n".encode()
            return subprocess.CompletedProcess(
                ["docker", *args],
                1 if failed_probe else 0,
                stdout=stdout,
                stderr=b"cannot connect to the Docker daemon" if failed_probe else b"",
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fail_resource_inventory)
        monkeypatch.setattr(e2e_helpers, "_wait_for_registry", lambda host_port: None)

        with (
            pytest.raises(pytest.fail.Exception, match="cannot connect to the Docker daemon"),
            _provisioned_registry(tmp_path),
        ):
            pass

    def test_builder_removal_timeout_does_not_replace_a_test_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        builder_name = ""

        def timeout_builder_removal(
            *args: str, timeout: int = 60
        ) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            if args[:2] == ("buildx", "rm"):
                raise subprocess.TimeoutExpired(["docker", *args], timeout)
            stdout = f"{builder_name}\n".encode() if args[:2] == ("buildx", "ls") else b""
            return subprocess.CompletedProcess(["docker", *args], 0, stdout=stdout)

        monkeypatch.setattr(e2e_helpers, "_docker", timeout_builder_removal)

        with (
            pytest.raises(AssertionError, match="build failed") as excinfo,
            _temporary_buildx_container_builder(),
        ):
            raise AssertionError("build failed")

        assert any("timed out" in note for note in getattr(excinfo.value, "__notes__", []))

    @staticmethod
    def _fail_builder_removal(monkeypatch: pytest.MonkeyPatch) -> None:
        """Install a ``docker`` double whose builder removal fails while nothing else does."""

        builder_name = ""

        def fake_docker(*args: str, timeout: int = 60) -> subprocess.CompletedProcess[bytes]:
            nonlocal builder_name
            if args[:2] == ("buildx", "create"):
                builder_name = args[args.index("--name") + 1]
            returncode = 1 if args[:2] == ("buildx", "rm") else 0
            stdout = f"{builder_name}\n".encode() if args[:2] == ("buildx", "ls") else b""
            return subprocess.CompletedProcess(
                ["docker", *args],
                returncode,
                stdout=stdout,
                stderr=b"a build is still running" if returncode else b"",
            )

        monkeypatch.setattr(e2e_helpers, "_docker", fake_docker)
