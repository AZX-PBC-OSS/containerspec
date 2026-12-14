from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging
import os
import re
import stat
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, get_type_hints
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from containerspec import (
    BuildahBackend,
    BuildBackend,
    BuildError,
    BuildKitBackend,
    BuildTarget,
    DockerBackend,
    DockerTarget,
    FirecrackerRootfsTarget,
    ImageSpec,
    MissingToolError,
    OciTarget,
    RegistryTarget,
    SpecValidationError,
)
from containerspec._process import bind_output_redaction
from containerspec.backends import (
    _BUILDAH_CLEANUP_TIMEOUT_SECONDS,
    _DOCKER_CLIENT_CLOSE_TIMEOUT_SECONDS,
    close_docker_client,
    ensure_copy_parents_supported,
)
from tests.conftest import FakeBackend, FakeClock, log_records, make_proc


def _ok_proc(*_args: object, **_kwargs: object) -> MagicMock:
    """A subprocess double whose streams succeed with empty output."""
    return make_proc(returncode=0)


def _buildah_step(cmd: Sequence[str]) -> str:
    """Map a BuildahBackend subprocess argv to its lifecycle label."""
    if not cmd:
        return ""
    if cmd[0] == "cp":
        return "buildah.copy"
    if cmd[0] == "buildah" and len(cmd) >= 2:
        if cmd[1] == "push":
            return "buildah.push.oci"
        return f"buildah.{cmd[1]}"
    return cmd[0]


def _flag_values(cmd: Sequence[str], flag: str) -> list[str]:
    """Every value following ``flag`` in ``cmd``, in the order they appear."""
    return [cmd[index + 1] for index, arg in enumerate(cmd[:-1]) if arg == flag]


@pytest.fixture
def rootful_buildah() -> Iterator[None]:
    """Force the rootful export path independently of the host running the tests."""
    with patch.object(
        BuildahBackend, "requires_unshare", new_callable=PropertyMock, return_value=False
    ):
        yield


@pytest.fixture
def rootless_buildah() -> Iterator[None]:
    """Force the rootless export path independently of the host running the tests."""
    with patch.object(
        BuildahBackend, "requires_unshare", new_callable=PropertyMock, return_value=True
    ):
        yield


class TestBuildBackendContract:
    @pytest.mark.parametrize(
        ("backend_type", "expected_tail"),
        [
            pytest.param(BuildBackend, ("metadata_file", "extra_tags"), id="protocol"),
            pytest.param(BuildKitBackend, ("metadata_file", "extra_tags"), id="buildkit"),
            pytest.param(BuildahBackend, ("metadata_file", "extra_tags"), id="buildah"),
            pytest.param(DockerBackend, ("metadata_file", "extra_tags", "client"), id="docker"),
        ],
    )
    def test_extra_tags_keyword_only_position_and_default(
        self,
        backend_type: type[BuildBackend],
        expected_tail: tuple[str, ...],
    ) -> None:
        parameters = inspect.signature(backend_type.solve_and_export).parameters
        extra_tags = parameters["extra_tags"]

        assert tuple(parameters)[-len(expected_tail) :] == expected_tail
        assert extra_tags.kind is inspect.Parameter.KEYWORD_ONLY
        assert extra_tags.default == ()
        assert get_type_hints(backend_type.solve_and_export)["extra_tags"] == Sequence[str]


class TestFakeBackend:
    @pytest.mark.asyncio
    async def test_records_only_non_empty_extra_tags_and_isolates_the_caller_list(self) -> None:
        backend = FakeBackend()
        extra_tags = ["ghcr.io/acme/app:latest"]
        call = {
            "dockerfile": "FROM base\n",
            "tag": "ghcr.io/acme/app:v1",
            "output_type": "image",
            "output_path": None,
            "labels": {},
            "pull": False,
        }

        await backend.solve_and_export(**call, extra_tags=extra_tags)
        extra_tags.append("ghcr.io/acme/app:dev")
        await backend.solve_and_export(**call, extra_tags=[])

        assert backend.calls[0]["extra_tags"] == ("ghcr.io/acme/app:latest",)
        assert "extra_tags" not in backend.calls[1]


class TestBuildKitBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildKitBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @pytest.mark.parametrize("url", ["tcp://127.0.0.1:1234", ""])
    def test_url_raises_not_implemented_error(self, url: str) -> None:
        with pytest.raises(NotImplementedError, match=r"BuildKitBackend\(url=\.\.\.\)"):
            BuildKitBackend(url=url)

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_solve_and_export_calls_buildx(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}"},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        assert cmd[0] == "docker"
        assert "buildx" in cmd
        assert "build" in cmd
        assert "--output" in cmd
        # Dockerfile is passed via -f <tempfile>, never via stdin.
        assert "-f" in cmd
        assert "stdin" not in mock_exec.call_args.kwargs

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rendered_dockerfile_wins_over_cwd_dockerfile(
        self, mock_exec: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stray Dockerfile in the build context must not hijack the build."""
        (tmp_path / "Dockerfile").write_text("FROM decoy:latest\n")
        monkeypatch.chdir(tmp_path)
        built_content: list[str] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            dockerfile_arg = cmd[cmd.index("-f") + 1]
            built_content.append(Path(dockerfile_arg).read_text())
            return _ok_proc()

        mock_exec.side_effect = capture
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM rendered:latest\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        assert built_content == ["FROM rendered:latest\n"]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_direct_solve_and_export_omits_neutral_ignorefile_sidecar(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        observed_sidecar_exists: list[bool] = []
        observed_temp_dirs: list[Path] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            dockerfile_path = Path(cmd[cmd.index("-f") + 1])
            observed_sidecar_exists.append(Path(f"{dockerfile_path}.dockerignore").exists())
            observed_temp_dirs.append(dockerfile_path.parent)
            return _ok_proc()

        mock_exec.side_effect = capture
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(tmp_path),
        )

        assert observed_sidecar_exists == [False]
        assert not observed_temp_dirs[0].exists()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_staged_build_writes_neutral_ignorefile_sidecar(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "app.py").write_text("print('ok')\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("app.py\n", encoding="utf-8")

        observed_sidecars: list[tuple[Path, str]] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            dockerfile_path = Path(cmd[cmd.index("-f") + 1])
            sidecar_path = Path(f"{dockerfile_path}.dockerignore")
            assert sidecar_path.is_file()
            observed_sidecars.append((sidecar_path, sidecar_path.read_text(encoding="utf-8")))
            output_spec = cmd[cmd.index("--output") + 1]
            dest = output_spec.split("dest=", 1)[1]
            Path(dest).write_bytes(b"oci-tar")
            return _ok_proc()

        mock_exec.side_effect = capture
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, context_dir=repo)
            .copy(".", "/app", ignore=())
            .entrypoint([])
        )
        oci_path = tmp_path / "out.tar"
        await spec.build(OciTarget(path=str(oci_path)), backend=BuildKitBackend())

        assert len(observed_sidecars) == 1
        sidecar_path, ignore_text = observed_sidecars[0]
        assert ignore_text.strip() != ""
        assert all(line.startswith("#") for line in ignore_text.splitlines())
        assert not sidecar_path.exists()
        assert not sidecar_path.parent.exists()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_docker_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=docker"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="oci",
            output_path="/tmp/tar.tar",
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=oci,dest=/tmp/tar.tar"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_local_output_type(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="local",
            output_path="/tmp/rootfs",
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        output_idx = cmd.index("--output")
        assert cmd[output_idx + 1] == "type=local,dest=/tmp/rootfs"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_on_nonzero_exit(self, mock_exec: MagicMock) -> None:
        mock_exec.return_value = make_proc(returncode=1, stderr=b"buildx exploded")
        backend = BuildKitBackend()
        with pytest.raises(BuildError, match="buildx failed"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=True,
            )

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_dockerfile_via_temp_file_not_stdin(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        f_idx = cmd.index("-f")
        temp_path = cmd[f_idx + 1]
        # The -f argument is a path to a now-cleaned-up temp Dockerfile.
        assert isinstance(temp_path, str)
        assert "containerspec-" in temp_path
        # No stdin piping — the dockerfile travels via -f.
        assert "stdin" not in mock_exec.call_args.kwargs

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_pull_flag_added(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=True,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--pull" in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_no_pull_flag_when_false(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--pull" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_labels_passed_as_label_flags(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend()
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}", "foo": "bar"},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--label" in cmd
        label_idx = cmd.index("--label")
        assert cmd[label_idx + 1] == "containerspec.image_spec={}"
        assert cmd[label_idx + 3] == "foo=bar"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_builder_flag_when_set(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend(builder="mybuilder")
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        builder_idx = cmd.index("--builder")
        assert cmd[builder_idx + 1] == "mybuilder"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_emits_external_caches_in_order_preserving_duplicates(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc
        backend = BuildKitBackend(
            cache_from=("type=local,src=/tmp/cache", "example.com/app:cache"),
            cache_to=("type=local,dest=/tmp/cache", "type=local,dest=/tmp/cache"),
        )
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert _flag_values(cmd, "--cache-from") == [
            "type=local,src=/tmp/cache",
            "example.com/app:cache",
        ]
        assert _flag_values(cmd, "--cache-to") == [
            "type=local,dest=/tmp/cache",
            "type=local,dest=/tmp/cache",
        ]

    @pytest.mark.parametrize("field", ["cache_from", "cache_to"])
    def test_rejects_non_tuple_cache_fields(self, field: str) -> None:
        with pytest.raises(TypeError, match=field):
            BuildKitBackend(**{field: "type=local,src=/tmp"})  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param("", id="empty"),
            pytest.param(" type=local", id="leading-whitespace"),
            pytest.param("-type=local", id="flag-like"),
            pytest.param("src=/tmp/cache", id="missing-type"),
            pytest.param("type=", id="empty-type"),
            pytest.param("type=local,src=/tmp,src=/var", id="duplicate-key"),
            pytest.param("type=local,broken", id="unkeyed-field"),
            pytest.param("not a ref", id="invalid-shorthand"),
        ],
    )
    @pytest.mark.parametrize("field", ["cache_from", "cache_to"])
    def test_rejects_invalid_cache_specs_at_construction(self, entry: str, field: str) -> None:
        with pytest.raises(SpecValidationError):
            BuildKitBackend(**{field: (entry,)})  # type: ignore[arg-type]  # runtime boundary

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_forwards_build_args_and_platform_as_flags(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            build_args={"ZED": "last", "APP_VERSION": "1.2.3", "EMPTY": ""},
            platform="linux/arm64/v8",
        )
        cmd = list(mock_exec.call_args.args)
        # Build args render sorted by name, always with '=', including empty values.
        assert _flag_values(cmd, "--build-arg") == [
            "APP_VERSION=1.2.3",
            "EMPTY=",
            "ZED=last",
        ]
        assert _flag_values(cmd, "--platform") == ["linux/arm64/v8"]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_forwards_stage_selection_and_cache_controls_as_flags(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            target_stage="runtime",
            no_cache_filter=("builder", "BUILDER", "RUNTIME"),
        )
        cmd = list(mock_exec.call_args.args)
        assert _flag_values(cmd, "--target") == ["runtime"]
        # Case-insensitive duplicates collapse while first-seen order and casing survive.
        assert _flag_values(cmd, "--no-cache-filter") == ["builder", "RUNTIME"]
        assert "--no-cache" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_whole_build_cache_bypass_is_the_no_cache_flag(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            no_cache=True,
        )
        cmd = list(mock_exec.call_args.args)
        assert "--no-cache" in cmd
        assert "--no-cache-filter" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_omits_absent_build_options(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            build_args={},
        )
        cmd = list(mock_exec.call_args.args)
        for flag in (
            "--build-arg",
            "--platform",
            "--cache-from",
            "--cache-to",
            "--target",
            "--no-cache",
            "--no-cache-filter",
        ):
            assert flag not in cmd

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            pytest.param({"build_args": ["A=1"]}, TypeError, id="build-args-not-mapping"),
            pytest.param(
                {"build_args": {"A": "one\ntwo"}}, SpecValidationError, id="build-arg-newline"
            ),
            pytest.param({"platform": "linux"}, SpecValidationError, id="platform-os-only"),
            pytest.param(
                {"target_stage": "bad\nstage"},
                SpecValidationError,
                id="target-stage-injection",
            ),
            pytest.param({"no_cache": 1}, SpecValidationError, id="no-cache-not-bool"),
            pytest.param({"no_cache_filter": "builder"}, TypeError, id="filter-bare-str"),
            pytest.param(
                {"no_cache": True, "no_cache_filter": ["builder"]},
                SpecValidationError,
                id="whole-build-with-filter",
            ),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rejects_invalid_build_options_before_running_the_build(
        self, mock_exec: MagicMock, options: dict[str, Any], error: type[Exception]
    ) -> None:
        with pytest.raises(error):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                **options,
            )
        mock_exec.assert_not_called()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_logs_build_args_and_cache_credentials_redacted(
        self, mock_exec: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_exec.side_effect = _ok_proc
        with caplog.at_level(logging.INFO, logger="containerspec"):
            await BuildKitBackend(
                cache_from=("type=gha,scope=build,token=cache-secret",),
                cache_to=("type=local,dest=/tmp/cache",),
            ).solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                build_args={"NPM_TOKEN": "arg-secret"},
            )

        # The builder receives the real values; the command log must not.
        executed = list(mock_exec.call_args.args)
        assert "NPM_TOKEN=arg-secret" in executed
        assert "type=gha,scope=build,token=cache-secret" in executed
        (record,) = log_records(caplog, "containerspec.buildx.run")
        logged_cmd = getattr(record, "cmd", None)
        assert isinstance(logged_cmd, list)
        assert "arg-secret" not in " ".join(logged_cmd)
        assert "cache-secret" not in " ".join(logged_cmd)
        assert "NPM_TOKEN=<redacted>" in logged_cmd
        assert "type=gha,scope=build,token=<redacted>" in logged_cmd


class TestBuildxOutputEncoding:
    @pytest.mark.parametrize(
        ("output_type", "output_path", "expected"),
        [
            pytest.param("oci", "/tmp/image.tar", "type=oci,dest=/tmp/image.tar", id="oci"),
            pytest.param("local", "rootfs", "type=local,dest=rootfs", id="relative-local"),
            pytest.param("docker", None, "type=docker", id="no-destination"),
        ],
    )
    def test_simple_outputs_are_byte_identical(
        self, output_type: str, output_path: str | None, expected: str
    ) -> None:
        from containerspec.backends import _format_buildx_output

        assert _format_buildx_output(output_type, output_path) == expected

    @pytest.mark.parametrize(
        "output_path",
        [
            pytest.param("/tmp/with,comma/rootfs", id="comma"),
            pytest.param('/tmp/with"quote/rootfs', id="quote"),
            pytest.param('/tmp/with,both"chars', id="comma-and-quote"),
        ],
    )
    def test_csv_quoting_round_trips_special_paths(self, output_path: str) -> None:
        import csv

        from containerspec.backends import _format_buildx_output

        formatted = _format_buildx_output("local", output_path)

        assert list(csv.reader([formatted])) == [["type=local", f"dest={output_path}"]]

    @pytest.mark.parametrize(
        ("output_type", "output_path", "match"),
        [
            pytest.param("", "/tmp/out", "output_type", id="empty-type"),
            pytest.param("oci,dest=/tmp", "/tmp/out", "output_type", id="comma-type"),
            pytest.param('oci"x', "/tmp/out", "output_type", id="quote-type"),
            pytest.param("oci=x", "/tmp/out", "output_type", id="equals-type"),
            pytest.param("oci\nlocal", "/tmp/out", "output_type", id="newline-type"),
            pytest.param("local", "/tmp/a\x00b", "output_path", id="nul-path"),
            pytest.param("local", "/tmp/a\rb", "output_path", id="cr-path"),
            pytest.param("local", "/tmp/a\nb", "output_path", id="lf-path"),
        ],
    )
    def test_rejects_values_buildkit_cannot_parse(
        self, output_type: str, output_path: str, match: str
    ) -> None:
        from containerspec.backends import _format_buildx_output

        with pytest.raises(BuildError, match=match):
            _format_buildx_output(output_type, output_path)

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_buildx_receives_csv_escaped_output_argv(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="local",
            output_path="/tmp/with,comma/rootfs",
            labels={},
            pull=False,
        )
        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == 'type=local,"dest=/tmp/with,comma/rootfs"'


class TestBuildKitAttestations:
    @pytest.mark.parametrize(
        ("output_type", "output_path"),
        [
            pytest.param("image", None, id="image"),
            pytest.param("oci", "/tmp/out.tar", id="oci"),
        ],
    )
    @pytest.mark.parametrize(
        ("backend_factory", "expected_flag"),
        [
            pytest.param(
                lambda: BuildKitBackend(provenance=True),
                "--provenance=true",
                id="provenance-enabled",
            ),
            pytest.param(lambda: BuildKitBackend(sbom=True), "--sbom=true", id="sbom-enabled"),
            pytest.param(
                lambda: BuildKitBackend(sbom="mode=max"),
                "--sbom=mode=max",
                id="sbom-attributes",
            ),
            pytest.param(
                lambda: BuildKitBackend(provenance="mode=min,builder-id=https://builder.example"),
                "--provenance=mode=min,builder-id=https://builder.example",
                id="provenance-attributes",
            ),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_attestation_flags_are_emitted_as_single_tokens(
        self,
        mock_exec: MagicMock,
        backend_factory: Callable[[], BuildKitBackend],
        expected_flag: str,
        output_type: str,
        output_path: str | None,
    ) -> None:
        mock_exec.side_effect = _ok_proc
        await backend_factory().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type=output_type,
            output_path=output_path,
            labels={},
            pull=False,
        )

        cmd = list(mock_exec.call_args.args)
        assert expected_flag in cmd

    @pytest.mark.parametrize(
        ("output_type", "output_path"),
        [
            pytest.param("docker", None, id="docker"),
            pytest.param("local", "/tmp/rootfs", id="local"),
            pytest.param("tar", "/tmp/out.tar", id="tar"),
        ],
    )
    @pytest.mark.parametrize(
        ("backend_factory", "option_name"),
        [
            pytest.param(lambda: BuildKitBackend(provenance=True), "provenance", id="provenance"),
            pytest.param(
                lambda: BuildKitBackend(provenance="mode=max"),
                "provenance",
                id="provenance-attributes",
            ),
            pytest.param(lambda: BuildKitBackend(sbom=True), "sbom", id="sbom"),
            pytest.param(
                lambda: BuildKitBackend(sbom="mode=max"),
                "sbom",
                id="sbom-attributes",
            ),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_enabled_attestations_are_rejected_for_unsupported_output_types(
        self,
        mock_exec: MagicMock,
        backend_factory: Callable[[], BuildKitBackend],
        option_name: str,
        output_type: str,
        output_path: str | None,
    ) -> None:
        with (
            patch(
                "containerspec.backends._temp_dockerfile",
                side_effect=AssertionError("temp Dockerfile must not be written"),
            ) as write_temp,
            pytest.raises(SpecValidationError, match=rf"{option_name}.*{output_type}"),
        ):
            await backend_factory().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type=output_type,
                output_path=output_path,
                labels={},
                pull=False,
            )

        write_temp.assert_not_called()
        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("output_type", "output_path"),
        [
            pytest.param("docker", None, id="docker"),
            pytest.param("local", "/tmp/rootfs", id="local"),
        ],
    )
    @pytest.mark.parametrize(
        ("backend_factory", "expected_flags"),
        [
            pytest.param(
                lambda: BuildKitBackend(provenance=False),
                ("--provenance=false",),
                id="provenance-disabled",
            ),
            pytest.param(
                lambda: BuildKitBackend(sbom=False),
                ("--sbom=false",),
                id="sbom-disabled",
            ),
            pytest.param(
                lambda: BuildKitBackend(provenance=False, sbom=False),
                ("--provenance=false", "--sbom=false"),
                id="both-disabled",
            ),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_disabled_attestations_are_accepted_on_local_and_docker_outputs(
        self,
        mock_exec: MagicMock,
        backend_factory: Callable[[], BuildKitBackend],
        expected_flags: tuple[str, ...],
        output_type: str,
        output_path: str | None,
    ) -> None:
        mock_exec.side_effect = _ok_proc
        await backend_factory().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type=output_type,
            output_path=output_path,
            labels={},
            pull=False,
        )

        cmd = list(mock_exec.call_args.args)
        for expected_flag in expected_flags:
            assert expected_flag in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_unset_attestations_emit_no_flags(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )

        cmd = list(mock_exec.call_args.args)
        assert not any(argument.startswith(("--provenance", "--sbom")) for argument in cmd)

    @pytest.mark.parametrize(
        ("backend_factory", "match"),
        [
            pytest.param(lambda: BuildKitBackend(provenance="true"), "provenance", id="bare-true"),
            pytest.param(lambda: BuildKitBackend(sbom="FALSE"), "sbom", id="bare-false"),
            pytest.param(
                lambda: BuildKitBackend(provenance="mode=max,type=provenance"),
                "provenance",
                id="type-attribute",
            ),
            pytest.param(
                lambda: BuildKitBackend(sbom="disabled=true"),
                "sbom",
                id="disabled-attribute",
            ),
            pytest.param(lambda: BuildKitBackend(sbom="mode="), "sbom", id="empty-attribute-value"),
            pytest.param(
                lambda: BuildKitBackend(provenance="mode=max,mode=min"),
                "provenance",
                id="duplicate-attribute",
            ),
            pytest.param(
                lambda: BuildKitBackend(provenance=1),  # type: ignore[arg-type]
                "provenance",
                id="non-bool-int",
            ),
        ],
    )
    def test_rejects_invalid_attestation_values(
        self, backend_factory: Callable[[], BuildKitBackend], match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            backend_factory()


class TestBuildKitImageExport:
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_names_the_tag_and_omits_the_tag_flag(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc
        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="ghcr.io/acme/app:v1",
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
        )

        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == "type=image,name=ghcr.io/acme/app:v1"
        assert "--tag" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_publishes_extra_tags_in_one_quoted_name_field(
        self, mock_exec: MagicMock
    ) -> None:
        import csv

        mock_exec.side_effect = _ok_proc
        primary = "ghcr.io/acme/app:v1"
        extras = ("ghcr.io/acme/app:latest", "ghcr.io/acme/app:1.2.3")

        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag=primary,
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
            push=True,
            extra_tags=extras,
        )

        cmd = list(mock_exec.call_args.args)
        output = cmd[cmd.index("--output") + 1]
        # Buildx parses the record as CSV, so the whole name field is quoted and
        # stays one field rather than splitting at the embedded commas.
        assert list(csv.reader([output])) == [
            ["type=image", f"name={primary},{extras[0]},{extras[1]}", "push=true"]
        ]
        assert output == (
            'type=image,"name=ghcr.io/acme/app:v1,ghcr.io/acme/app:latest,'
            'ghcr.io/acme/app:1.2.3",push=true'
        )
        assert "--tag" not in cmd

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_collapses_extra_tags_overlapping_the_primary_reference(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc

        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="ghcr.io/acme/app:v1",
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
            push=True,
            extra_tags=("ghcr.io/acme/app:v1", "ghcr.io/acme/app:v1"),
        )

        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == "type=image,name=ghcr.io/acme/app:v1,push=true"

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_deduplicates_extra_tags_in_first_seen_order(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc

        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="ghcr.io/acme/app:v1",
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
            extra_tags=(
                "ghcr.io/acme/app:latest",
                "ghcr.io/acme/app:zeta",
                "ghcr.io/acme/app:latest",
            ),
        )

        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == (
            'type=image,"name=ghcr.io/acme/app:v1,ghcr.io/acme/app:latest,ghcr.io/acme/app:zeta"'
        )

    @pytest.mark.parametrize(
        "extra_tags",
        [
            pytest.param(("ghcr.io/acme/app",), id="untagged"),
            pytest.param(("ghcr.io/acme/app@sha256:" + "a" * 64,), id="digest"),
            pytest.param(("ghcr.io/acme/app:v 1",), id="invalid-tag"),
            pytest.param((123,), id="non-string"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_rejects_a_malformed_extra_tag_before_host_work(
        self, mock_exec: MagicMock, extra_tags: tuple[object, ...]
    ) -> None:
        with (
            patch(
                "containerspec.backends._temp_dockerfile",
                side_effect=AssertionError("temp Dockerfile must not be written"),
            ) as write_temp,
            pytest.raises(SpecValidationError, match="extra_tags entry"),
        ):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
                extra_tags=extra_tags,  # type: ignore[arg-type]  # runtime type boundary
            )

        write_temp.assert_not_called()
        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        "extra_tags",
        [
            pytest.param("ghcr.io/acme/app:v1", id="bare-string"),
            pytest.param({"ghcr.io/acme/app:v1"}, id="set"),
            pytest.param({"ghcr.io/acme/app:v1": "x"}, id="mapping"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_rejects_a_non_sequence_extra_tags_container(
        self, mock_exec: MagicMock, extra_tags: object
    ) -> None:
        with (
            patch(
                "containerspec.backends._temp_dockerfile",
                side_effect=AssertionError("temp Dockerfile must not be written"),
            ) as write_temp,
            pytest.raises(TypeError, match="must be a sequence of tagged image references"),
        ):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
                extra_tags=extra_tags,  # type: ignore[arg-type]  # runtime type boundary
            )

        write_temp.assert_not_called()
        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("output_type", "output_path"),
        [
            pytest.param("docker", None, id="docker"),
            pytest.param("oci", "/tmp/out.tar", id="oci"),
            pytest.param("local", "/tmp/rootfs", id="local"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_non_image_output_rejects_extra_tags_before_host_work(
        self, mock_exec: MagicMock, output_type: str, output_path: str | None
    ) -> None:
        with (
            patch(
                "containerspec.backends._temp_dockerfile",
                side_effect=AssertionError("temp Dockerfile must not be written"),
            ) as write_temp,
            pytest.raises(SpecValidationError, match=r"extra_tags.*output_type='image'"),
        ):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type=output_type,
                output_path=output_path,
                labels={},
                pull=False,
                extra_tags=("ghcr.io/acme/app:v1",),
            )

        write_temp.assert_not_called()
        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("push", "oci_mediatypes", "expected_attributes"),
        [
            pytest.param(False, None, "", id="defaults"),
            pytest.param(True, None, ",push=true", id="push"),
            pytest.param(True, True, ",push=true,oci-mediatypes=true", id="push-oci"),
            pytest.param(True, False, ",push=true,oci-mediatypes=false", id="push-docker-v2"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_emits_only_requested_export_attributes(
        self,
        mock_exec: MagicMock,
        push: bool,
        oci_mediatypes: bool | None,
        expected_attributes: str,
    ) -> None:
        mock_exec.side_effect = _ok_proc
        backend = (
            BuildKitBackend(provenance=False, sbom=False)
            if oci_mediatypes is False
            else BuildKitBackend()
        )

        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="ghcr.io/acme/app:v1",
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
            push=push,
            oci_mediatypes=oci_mediatypes,
        )

        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == (
            f"type=image,name=ghcr.io/acme/app:v1{expected_attributes}"
        )

    @pytest.mark.parametrize(
        "tag",
        [
            pytest.param("ghcr.io/acme/app", id="untagged"),
            pytest.param("ghcr.io/acme/app@sha256:" + "a" * 64, id="digest"),
            pytest.param("ghcr.io/acme/app:v1,other/app:v2", id="multiple-names"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_rejects_a_malformed_reference(
        self, mock_exec: MagicMock, tag: str
    ) -> None:
        with pytest.raises(SpecValidationError, match="tag"):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag=tag,
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
            )

        mock_exec.assert_not_called()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_image_output_rejects_an_output_path(self, mock_exec: MagicMock) -> None:
        with pytest.raises(SpecValidationError, match="output_path"):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path="/tmp/image.tar",
                labels={},
                pull=False,
            )

        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        "backend",
        [
            pytest.param(BuildKitBackend(), id="default-provenance"),
            pytest.param(BuildKitBackend(provenance=True), id="provenance-enabled"),
            pytest.param(BuildKitBackend(sbom=True), id="sbom-enabled"),
            pytest.param(BuildKitBackend(sbom="mode=max"), id="sbom-attributes"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_single_manifest_export_requires_disabled_attestations(
        self, mock_exec: MagicMock, backend: BuildKitBackend
    ) -> None:
        with pytest.raises(SpecValidationError, match=r"provenance=False, sbom=False"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
                oci_mediatypes=False,
            )

        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            pytest.param({"push": True}, "push", id="push"),
            pytest.param({"oci_mediatypes": True}, "oci_mediatypes", id="oci-true"),
            pytest.param({"oci_mediatypes": False}, "oci_mediatypes", id="oci-false"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_non_image_output_rejects_image_export_options(
        self, mock_exec: MagicMock, options: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                **options,
            )

        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            pytest.param({"push": "yes"}, "push", id="string-push"),
            pytest.param({"push": 1}, "push", id="int-push"),
            pytest.param({"oci_mediatypes": "false"}, "oci_mediatypes", id="string-oci"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_runtime_types_are_validated_for_export_options(
        self, mock_exec: MagicMock, options: dict[str, Any], match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
                **options,
            )

        mock_exec.assert_not_called()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_metadata_file_is_emitted_after_validation(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        mock_exec.side_effect = _ok_proc
        metadata_file = str(tmp_path / "metadata.json")

        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="ghcr.io/acme/app:v1",
            output_type="image",
            output_path=None,
            labels={},
            pull=False,
            metadata_file=metadata_file,
        )

        cmd = list(mock_exec.call_args.args)
        assert _flag_values(cmd, "--metadata-file") == [metadata_file]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_metadata_file_is_emitted_for_a_non_image_output(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        mock_exec.side_effect = _ok_proc
        metadata_file = str(tmp_path / "metadata.json")

        await BuildKitBackend().solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            metadata_file=metadata_file,
        )

        cmd = list(mock_exec.call_args.args)
        assert cmd[cmd.index("--output") + 1] == "type=docker"
        assert _flag_values(cmd, "--tag") == ["x:sha-abc"]
        assert _flag_values(cmd, "--metadata-file") == [metadata_file]

    @pytest.mark.parametrize(
        ("metadata_file", "match"),
        [
            pytest.param("-metadata.json", "metadata_file", id="flag-like"),
            pytest.param("metadata/", "metadata_file", id="directory"),
            pytest.param("metadata.json\n", "metadata_file", id="newline"),
            pytest.param(123, "metadata_file", id="non-string"),
        ],
    )
    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_metadata_file_is_validated(
        self, mock_exec: MagicMock, metadata_file: object, match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            await BuildKitBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="ghcr.io/acme/app:v1",
                output_type="image",
                output_path=None,
                labels={},
                pull=False,
                metadata_file=metadata_file,  # type: ignore[arg-type]
            )

        mock_exec.assert_not_called()


class TestImageExportOptionsOnLocalBackends:
    @pytest.mark.parametrize(
        ("backend", "output_type", "output_path"),
        [
            pytest.param(BuildahBackend(), "oci", "/tmp/image.tar", id="buildah"),
            pytest.param(DockerBackend(), "docker", None, id="docker"),
        ],
    )
    @pytest.mark.parametrize(
        ("options", "error", "match"),
        [
            pytest.param({"push": True}, SpecValidationError, "push", id="push"),
            pytest.param(
                {"oci_mediatypes": True}, SpecValidationError, "oci_mediatypes", id="oci-true"
            ),
            pytest.param(
                {"oci_mediatypes": False}, SpecValidationError, "oci_mediatypes", id="oci-false"
            ),
            pytest.param(
                {"metadata_file": "/tmp/metadata.json"},
                SpecValidationError,
                "metadata_file",
                id="metadata",
            ),
            pytest.param(
                {"extra_tags": ("ghcr.io/acme/app:v1",)},
                SpecValidationError,
                "extra_tags",
                id="extra-tags",
            ),
            pytest.param(
                {"extra_tags": ("ghcr.io/acme/app",)},
                SpecValidationError,
                "extra_tags entry",
                id="extra-tags-untagged",
            ),
            pytest.param(
                {"extra_tags": "ghcr.io/acme/app:v1"},
                TypeError,
                "must be a sequence of tagged image references",
                id="extra-tags-bare-string",
            ),
            pytest.param({"push": 1}, SpecValidationError, "push", id="push-not-bool"),
            pytest.param(
                {"oci_mediatypes": "false"},
                SpecValidationError,
                "oci_mediatypes",
                id="oci-not-bool",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_rejects_image_export_options_before_touching_the_host(
        self,
        backend: BuildahBackend | DockerBackend,
        output_type: str,
        output_path: str | None,
        options: dict[str, Any],
        error: type[Exception],
        match: str,
    ) -> None:
        with (
            patch(
                "containerspec.rootfs.check_buildah",
                side_effect=AssertionError("buildah must not be probed"),
            ),
            patch(
                "containerspec.backends.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            patch(
                "containerspec.backends.asyncio.create_subprocess_exec",
                side_effect=AssertionError("no subprocess may run"),
            ),
            pytest.raises(error, match=match),
        ):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type=output_type,
                output_path=output_path,
                labels={},
                pull=False,
                **options,
            )


class TestCopyParentsCapability:
    """The backend capability guard rejects only BuildahBackend, where Copy(parents=True) is not enabled."""

    def test_buildah_rejects_a_parent_preserving_copy(self) -> None:
        with pytest.raises(
            SpecValidationError,
            match=(
                r"Copy\(parents=True\) is not enabled on BuildahBackend.*"
                r"does not probe Buildah CLI versions.*BuildKitBackend or parents=False"
            ),
        ):
            ensure_copy_parents_supported(BuildahBackend(), uses_copy_parents=True)

    def test_buildah_accepts_a_spec_without_parent_preserving_copies(self) -> None:
        ensure_copy_parents_supported(BuildahBackend(), uses_copy_parents=False)

    @pytest.mark.parametrize(
        "backend", [BuildKitBackend(), DockerBackend()], ids=["buildkit", "docker"]
    )
    def test_other_backends_are_left_to_their_own_capability_checks(
        self, backend: BuildKitBackend | DockerBackend
    ) -> None:
        # Docker's portable rendering rejects COPY --parents through
        # require_buildkit_for_layer(); this guard owns only Buildah.
        ensure_copy_parents_supported(backend, uses_copy_parents=True)


class TestTempDockerfile:
    def test_writes_utf8_dockerfile_without_sidecar_by_default_in_private_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _temp_dockerfile

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        content = "# café 日本語\nFROM alpine:3.20\nENV GREETING=héllo\n"
        with _temp_dockerfile(content) as (path, ignorefile):
            dockerfile_path = Path(path)
            temp_dir = dockerfile_path.parent
            assert temp_dir.parent == tmp_path
            assert temp_dir.name.startswith("containerspec-dockerfile-")
            assert stat.S_IMODE(os.lstat(temp_dir).st_mode) == 0o700
            assert dockerfile_path.name == "Dockerfile"
            assert dockerfile_path.read_bytes() == content.encode("utf-8")
            assert ignorefile is None
            assert not (temp_dir / "Dockerfile.dockerignore").exists()

        assert not temp_dir.exists()
        assert list(tmp_path.iterdir()) == []

    def test_writes_neutral_ignorefile_sidecar_when_requested(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _temp_dockerfile

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        with _temp_dockerfile("FROM alpine:3.20\n", neutralize_ignorefile=True) as (
            path,
            ignorefile,
        ):
            dockerfile_path = Path(path)
            temp_dir = dockerfile_path.parent
            assert stat.S_IMODE(os.lstat(temp_dir).st_mode) == 0o700
            assert ignorefile is not None
            ignorefile_path = Path(ignorefile)
            assert ignorefile_path == temp_dir / "Dockerfile.dockerignore"
            assert ignorefile_path.is_file()
            ignore_text = ignorefile_path.read_text(encoding="utf-8")
            assert ignore_text.strip() != ""
            assert all(line.startswith("#") for line in ignore_text.splitlines())

        assert not temp_dir.exists()
        assert list(tmp_path.iterdir()) == []

    def test_removes_temp_dir_on_body_exception(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _temp_dockerfile

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        temp_dir: Path | None = None
        with (
            pytest.raises(RuntimeError, match="build failed"),
            _temp_dockerfile("FROM alpine:3.20\n", neutralize_ignorefile=True) as (
                path,
                _ignorefile,
            ),
        ):
            temp_dir = Path(path).parent
            assert temp_dir.is_dir()
            raise RuntimeError("build failed")

        assert temp_dir is not None
        assert not temp_dir.exists()
        assert list(tmp_path.iterdir()) == []

    def test_removes_temp_dir_when_write_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import tempfile

        from containerspec.backends import _temp_dockerfile

        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        real_write_text = Path.write_text
        calls = 0

        def failing_write_text(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("disk full")
            return real_write_text(self, data, *args, **kwargs)

        with (
            patch.object(Path, "write_text", failing_write_text),
            pytest.raises(OSError, match="disk full"),
            _temp_dockerfile("FROM alpine:3.20\n", neutralize_ignorefile=True),
        ):
            pass

        assert list(tmp_path.iterdir()) == []


_TEMP_BUILDAH_TAG_RE = re.compile(r"^localhost/containerspec-build:[0-9a-f]{12}$")


class TestBuildahBackend:
    def test_supports_buildkit_is_true(self) -> None:
        backend = BuildahBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is True

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_calls_buildah_bud_then_push_and_reclaims_temp_image_for_oci(
        self, mock_exec: MagicMock
    ) -> None:
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={"foo": "bar"},
                pull=True,
            )
        assert mock_exec.await_count == 3
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert bud_cmd[0] == "buildah"
        assert "bud" in bud_cmd
        assert "-f" in bud_cmd
        assert "--ignorefile" not in bud_cmd
        t_idx = bud_cmd.index("-t")
        temp_tag = bud_cmd[t_idx + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        assert "--pull" in bud_cmd
        assert "--label" in bud_cmd
        label_idx = bud_cmd.index("--label")
        assert bud_cmd[label_idx + 1] == "foo=bar"
        assert bud_cmd[-1] == "."

        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd[0] == "buildah"
        assert "push" in push_cmd
        assert "oci-archive:/tmp/tar.tar" in push_cmd
        assert temp_tag in push_cmd

        rmi_cmd = list(mock_exec.call_args_list[2].args)
        assert rmi_cmd == ["buildah", "rmi", "-f", temp_tag]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_push_uses_valid_buildah_argv(self, mock_exec: MagicMock) -> None:
        """buildah push must use `-f oci` (a manifest type) and an oci-archive: dest.

        `-f oci-archive` is invalid (oci-archive is a transport, not a format),
        and the destination needs the `oci-archive:` transport prefix or buildah
        pushes to a registry instead of writing a tarball.
        """
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )
        bud_cmd = list(mock_exec.call_args_list[0].args)
        temp_tag = bud_cmd[bud_cmd.index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        push_cmd = list(mock_exec.call_args_list[1].args)
        assert push_cmd == [
            "buildah",
            "push",
            "-f",
            "oci",
            temp_tag,
            "oci-archive:/tmp/tar.tar",
        ]
        rmi_cmd = list(mock_exec.call_args_list[2].args)
        assert rmi_cmd == ["buildah", "rmi", "-f", temp_tag]

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_oci_output_path_with_colon_raises(self, mock_exec: MagicMock) -> None:
        """A ':' in the OCI output path would be mis-split by the oci-archive transport.

        buildah's oci-archive:path[:reference] parses at the first colon, so a
        colon in the path silently truncates it — reject before invoking buildah,
        ahead of the build itself so the failure is instant.
        """
        mock_exec.side_effect = _ok_proc
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            pytest.raises(BuildError, match="colon"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/build:v2/out.tar",
                labels={},
                pull=False,
            )
        # Pure input validation — must fail before any buildah command runs.
        mock_exec.assert_not_called()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_builds_passed_dockerfile_not_context_dockerfile(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        """Buildah must build the passed dockerfile arg, never sniff the context dir.

        A Dockerfile sitting in context_path must not hijack the build. build()
        forwards the rewritten Dockerfile as the arg; the backend must hand
        buildah exactly that.
        """
        (tmp_path / "Dockerfile").write_text("FROM decoy:latest\n")
        built_content: list[str] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            if "bud" in cmd:
                built_content.append(Path(cmd[cmd.index("-f") + 1]).read_text())
            return _ok_proc()

        mock_exec.side_effect = capture
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM rendered:latest\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                context_path=str(tmp_path),
            )
        assert built_content == ["FROM rendered:latest\n"]
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert bud_cmd[-1] == str(tmp_path)

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_direct_solve_and_export_omits_ignorefile_and_sidecar(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        observed_bud_cmds: list[list[str]] = []
        observed_sidecar_exists: list[bool] = []
        observed_temp_dirs: list[Path] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            if "bud" in cmd:
                observed_bud_cmds.append(list(cmd))
                dockerfile_path = Path(cmd[cmd.index("-f") + 1])
                observed_sidecar_exists.append(Path(f"{dockerfile_path}.dockerignore").exists())
                observed_temp_dirs.append(dockerfile_path.parent)
            return _ok_proc()

        mock_exec.side_effect = capture
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM rendered:latest\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                context_path=str(tmp_path),
            )

        assert len(observed_bud_cmds) == 1
        assert "--ignorefile" not in observed_bud_cmds[0]
        assert observed_sidecar_exists == [False]
        assert not observed_temp_dirs[0].exists()

    @patch("containerspec.backends.asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_staged_build_passes_neutral_ignorefile_sidecar_to_buildah_bud(
        self, mock_exec: MagicMock, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "app.py").write_text("print('ok')\n", encoding="utf-8")
        (repo / ".dockerignore").write_text("app.py\n", encoding="utf-8")
        observed_ignorefile: list[tuple[Path, str]] = []

        def capture(*cmd: str, **kwargs: object) -> MagicMock:
            if "bud" in cmd:
                dockerfile_path = Path(cmd[cmd.index("-f") + 1])
                ignorefile_path = Path(cmd[cmd.index("--ignorefile") + 1])
                assert ignorefile_path == Path(f"{dockerfile_path}.dockerignore")
                observed_ignorefile.append(
                    (ignorefile_path, ignorefile_path.read_text(encoding="utf-8"))
                )
            elif "push" in cmd:
                dest = next(arg for arg in cmd if arg.startswith("oci-archive:"))
                Path(dest.removeprefix("oci-archive:")).write_bytes(b"oci-tar")
            return _ok_proc()

        mock_exec.side_effect = capture
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, context_dir=repo)
            .copy(".", "/app", ignore=())
            .entrypoint([])
        )
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await spec.build(OciTarget(path=str(tmp_path / "out.tar")), backend=BuildahBackend())

        assert len(observed_ignorefile) == 1
        ignorefile_path, ignore_text = observed_ignorefile[0]
        assert ignore_text.strip() != ""
        assert all(line.startswith("#") for line in ignore_text.splitlines())
        assert not ignorefile_path.exists()
        assert not ignorefile_path.parent.exists()

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_for_docker_output(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            with pytest.raises(BuildError, match="output_type='docker'"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="docker",
                    output_path=None,
                    labels={},
                    pull=True,
                )
        # The docker output_type is rejected before any subprocess runs.
        mock_exec.assert_not_called()

    @pytest.mark.parametrize(
        ("output_type", "output_path"),
        [
            pytest.param("tar", "/tmp/out.tar", id="unsupported-output-type"),
            pytest.param("oci", None, id="oci-missing-output-path"),
            pytest.param("oci", "", id="oci-empty-output-path"),
            pytest.param("local", None, id="local-missing-output-path"),
            pytest.param("local", "", id="local-empty-output-path"),
        ],
    )
    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_fails_closed_on_invalid_output_type_or_missing_output_path(
        self,
        mock_exec: MagicMock,
        output_type: str,
        output_path: str | None,
    ) -> None:
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            pytest.raises(BuildError),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type=output_type,
                output_path=output_path,
                labels={},
                pull=False,
            )
        mock_exec.assert_not_called()

    def test_preflight_raises_when_buildah_is_missing(self) -> None:
        with (
            patch("containerspec.rootfs.shutil.which", return_value=None),
            pytest.raises(MissingToolError, match="buildah not found"),
        ):
            BuildahBackend().preflight()

    def test_preflight_passes_when_buildah_is_on_path(self) -> None:
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            BuildahBackend().preflight()

    @pytest.mark.asyncio
    async def test_raises_missing_tool_when_buildah_absent(self) -> None:
        with patch("containerspec.rootfs.shutil.which", return_value=None):
            backend = BuildahBackend()
            with pytest.raises(MissingToolError, match="buildah not found"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=True,
                )

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_raises_builderror_on_nonzero_exit(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = [
            make_proc(returncode=1, stderr=b"buildah blew up"),
            make_proc(returncode=125, stderr=b"Error: image not known"),
        ]
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            backend = BuildahBackend()
            with pytest.raises(BuildError, match=r"buildah\.bud failed"):
                await backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                )

    @pytest.mark.asyncio
    async def test_local_output_type_calls_export_filesystem(self) -> None:
        with (
            patch("asyncio.create_subprocess_exec", side_effect=_ok_proc) as mock_exec,
            patch.object(
                BuildahBackend,
                "_export_filesystem",
                autospec=True,
            ) as mock_export,
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
        ):
            backend = BuildahBackend()
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="local",
                output_path="/tmp/rootfs",
                labels={},
                pull=False,
            )
        assert mock_exec.await_count == 2
        bud_cmd = list(mock_exec.call_args_list[0].args)
        temp_tag = bud_cmd[bud_cmd.index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        mock_export.assert_awaited_once_with(backend, tag=temp_tag, dest="/tmp/rootfs")
        assert list(mock_exec.call_args_list[1].args) == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_export_filesystem_mount_copy_umount_rm_sequence(
        self, rootful_buildah: None
    ) -> None:
        backend = BuildahBackend()
        cmds: list[list[str]] = []

        async def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            cmds.append(list(cmd))
            step = _buildah_step(cmd)
            if step == "buildah.from":
                return make_proc(returncode=0, stdout=b"containerspec-export-ignored\n")
            if step == "buildah.mount":
                return make_proc(returncode=0, stdout=b"/mnt/point\n")
            return make_proc(returncode=0)

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            await backend._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert len(cmds) == 5
        assert cmds[0][:3] == ["buildah", "from", "--name"]
        container_name = cmds[0][3]
        assert container_name.startswith("containerspec-export-")
        assert cmds[0] == ["buildah", "from", "--name", container_name, "x:sha-abc"]
        assert cmds[1] == ["buildah", "mount", container_name]
        assert cmds[2] == ["cp", "-a", "/mnt/point/.", "/tmp/rootfs/"]
        assert cmds[3] == ["buildah", "umount", container_name]
        assert cmds[4] == ["buildah", "rm", container_name]

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_forwards_build_args_and_platform_to_bud(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                build_args={"B": "2", "A": "1"},
                platform="linux/arm/v7",
            )
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert _flag_values(bud_cmd, "--build-arg") == ["A=1", "B=2"]
        assert _flag_values(bud_cmd, "--platform") == ["linux/arm/v7"]

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_forwards_stage_selection_and_no_cache_to_bud(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                target_stage="runtime",
                no_cache=True,
            )
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert _flag_values(bud_cmd, "--target") == ["runtime"]
        assert "--no-cache" in bud_cmd

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rejects_no_cache_filter_before_probing_buildah(
        self, mock_exec: MagicMock
    ) -> None:
        # Buildah's per-stage filter needs ``--layers``, which this backend does not
        # enable, so the option fails closed before output validation, probes, or builds.
        with (
            patch(
                "containerspec.rootfs.check_buildah",
                side_effect=AssertionError("buildah must not be probed"),
            ),
            pytest.raises(SpecValidationError, match="no_cache_filter"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                no_cache_filter=("builder",),
            )
        mock_exec.assert_not_called()

    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_omits_absent_build_options_from_bud(self, mock_exec: MagicMock) -> None:
        mock_exec.side_effect = _ok_proc
        with patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                build_args=None,
                platform=None,
            )
        bud_cmd = list(mock_exec.call_args_list[0].args)
        assert "--build-arg" not in bud_cmd
        assert "--platform" not in bud_cmd
        assert "--target" not in bud_cmd
        assert "--no-cache" not in bud_cmd

    @pytest.mark.parametrize(
        ("options", "error"),
        [
            pytest.param({"build_args": ["A=1"]}, TypeError, id="build-args-not-mapping"),
            pytest.param(
                {"build_args": {"A": "one\r\ntwo"}}, SpecValidationError, id="build-arg-crlf"
            ),
            pytest.param({"platform": "LINUX/amd64"}, SpecValidationError, id="platform-uppercase"),
            pytest.param({"target_stage": "bad stage"}, SpecValidationError, id="stage-space"),
            pytest.param({"no_cache": "yes"}, SpecValidationError, id="no-cache-not-bool"),
            pytest.param({"no_cache_filter": None}, TypeError, id="filter-none"),
        ],
    )
    @patch("asyncio.create_subprocess_exec")
    @pytest.mark.asyncio
    async def test_rejects_invalid_build_options_before_running_buildah(
        self, mock_exec: MagicMock, options: dict[str, Any], error: type[Exception]
    ) -> None:
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            pytest.raises(error),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
                **options,
            )
        mock_exec.assert_not_called()


@pytest.mark.usefixtures("rootful_buildah")
class TestBuildahExportTeardown:
    """``BuildahBackend._export_filesystem`` teardown driven via subprocess doubles."""

    @staticmethod
    def _make_dispatcher(
        *,
        overrides: dict[str, Callable[[tuple[str, ...]], MagicMock]] | None = None,
    ) -> tuple[list[tuple[str, list[str]]], Callable[..., MagicMock]]:
        recorded: list[tuple[str, list[str]]] = []
        custom = overrides or {}

        def _dispatch(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            recorded.append((step, list(cmd)))
            if step in custom:
                return custom[step](cmd)
            if step == "buildah.from":
                return make_proc(returncode=0, stdout=f"{cmd[3]}\n".encode())
            if step == "buildah.mount":
                return make_proc(returncode=0, stdout=b"/mnt/point\n")
            return make_proc(returncode=0)

        return recorded, _dispatch

    @pytest.mark.asyncio
    async def test_failed_export_reports_export_failure_after_unmounting_and_removing(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        recorded, dispatch = self._make_dispatcher(
            overrides={
                "buildah.copy": lambda _cmd: make_proc(returncode=1, stderr=b"cp failed"),
                "buildah.rm": lambda _cmd: make_proc(returncode=125, stderr=b"rm failed"),
            }
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError) as raised,
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        steps = [step for step, _ in recorded]
        assert steps[-3:] == ["buildah.umount", "buildah.rm", "buildah.rmi"]
        assert "buildah.copy" in str(raised.value)
        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rm"

    @pytest.mark.asyncio
    async def test_cancelling_export_unmounts_removes_and_raises_cancelled_error(
        self,
        tmp_path: Path,
        running_proc: tuple[MagicMock, asyncio.Event],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        cp_proc, cp_started = running_proc
        recorded, dispatch = self._make_dispatcher(
            overrides={
                "buildah.copy": lambda _cmd: cp_proc,
                "buildah.rm": lambda _cmd: make_proc(returncode=125, stderr=b"rm failed"),
            }
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
        ):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    output_type="local",
                    output_path=str(dest),
                    labels={},
                    pull=False,
                )
            )
            await asyncio.wait_for(cp_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        cp_proc.terminate.assert_called_once_with()
        from_cmd = next(cmd for step, cmd in recorded if step == "buildah.from")
        container_name = from_cmd[3]
        assert container_name.startswith("containerspec-export-")
        cmds = [cmd for _, cmd in recorded]
        assert ["buildah", "umount", container_name] in cmds
        assert ["buildah", "rm", container_name] in cmds
        assert any(
            cmd[:3] == ["buildah", "rmi", "-f"] and _TEMP_BUILDAH_TAG_RE.fullmatch(cmd[3])
            for cmd in cmds
        )
        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rm"

    @pytest.mark.asyncio
    async def test_happy_path_umount_failure_still_runs_rm_and_raises(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        recorded, dispatch = self._make_dispatcher(
            overrides={
                "buildah.umount": lambda _cmd: make_proc(returncode=1, stderr=b"busy"),
            }
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.umount"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        from_cmd = next(cmd for step, cmd in recorded if step == "buildah.from")
        container_name = from_cmd[3]
        assert ["buildah", "rm", container_name] in [cmd for _, cmd in recorded]
        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.umount"

    @pytest.mark.asyncio
    async def test_happy_path_rm_failure_raises(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.rm": lambda _cmd: make_proc(returncode=125, stderr=b"cannot remove"),
            }
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.rm"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="containerspec-rootfs:sha-abc123def4567890",
                output_type="local",
                output_path=str(dest),
                labels={},
                pull=False,
            )

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rm"

    @pytest.mark.asyncio
    async def test_cleanup_timeout_terminates_hung_umount_still_runs_rm_and_raises(
        self,
        tmp_path: Path,
        running_proc: tuple[MagicMock, asyncio.Event],
        fake_clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        umount_proc, umount_started = running_proc
        recorded, dispatch = self._make_dispatcher(
            overrides={"buildah.umount": lambda _cmd: umount_proc}
        )
        dest = tmp_path / "rootfs"
        dest.mkdir()

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
        ):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="containerspec-rootfs:sha-abc123def4567890",
                    output_type="local",
                    output_path=str(dest),
                    labels={},
                    pull=False,
                )
            )
            await asyncio.wait_for(umount_started.wait(), timeout=5)
            fake_clock.advance(_BUILDAH_CLEANUP_TIMEOUT_SECONDS)
            with pytest.raises(
                BuildError,
                match=rf"buildah\.umount timed out after {_BUILDAH_CLEANUP_TIMEOUT_SECONDS:g}s",
            ):
                await asyncio.wait_for(task, timeout=5)

        umount_proc.terminate.assert_called_once_with()
        from_cmd = next(cmd for step, cmd in recorded if step == "buildah.from")
        container_name = from_cmd[3]
        assert ["buildah", "rm", container_name] in [cmd for _, cmd in recorded]
        (warning,) = [
            r
            for r in log_records(caplog, "containerspec.buildah.cleanup_failed")
            if getattr(r, "label", None) == "buildah.umount"
        ]
        assert "timed out" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_cancellation_during_cleanup_completes_umount_and_rm_then_raises(self) -> None:
        umount_started = asyncio.Event()
        release_umount = asyncio.Event()

        def make_gated_umount(_cmd: tuple[str, ...]) -> MagicMock:
            proc = make_proc(returncode=0)

            async def _wait() -> int:
                umount_started.set()
                await asyncio.wait_for(release_umount.wait(), timeout=5)
                return 0

            proc.wait = AsyncMock(side_effect=_wait)
            return proc

        recorded, dispatch = self._make_dispatcher(overrides={"buildah.umount": make_gated_umount})

        with patch("asyncio.create_subprocess_exec", side_effect=dispatch):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(umount_started.wait(), timeout=5)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()

            release_umount.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [step for step, _ in recorded] == [
            "buildah.from",
            "buildah.mount",
            "buildah.copy",
            "buildah.umount",
            "buildah.rm",
        ]

    @pytest.mark.asyncio
    async def test_cancellation_during_mount_still_attempts_umount_and_rm(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        mount_proc, mount_started = running_proc
        recorded, dispatch = self._make_dispatcher(
            overrides={"buildah.mount": lambda _cmd: mount_proc}
        )

        with patch("asyncio.create_subprocess_exec", side_effect=dispatch):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(mount_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [step for step, _ in recorded] == [
            "buildah.from",
            "buildah.mount",
            "buildah.umount",
            "buildah.rm",
        ]

    @pytest.mark.asyncio
    async def test_cancellation_during_from_skips_umount_and_removes_named_container(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        from_proc, from_started = running_proc
        recorded, dispatch = self._make_dispatcher(
            overrides={"buildah.from": lambda _cmd: from_proc}
        )

        with patch("asyncio.create_subprocess_exec", side_effect=dispatch):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(from_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [step for step, _ in recorded] == ["buildah.from", "buildah.rm"]
        from_cmd = recorded[0][1]
        rm_cmd = recorded[1][1]
        assert from_cmd[:3] == ["buildah", "from", "--name"]
        container_name = from_cmd[3]
        assert container_name.startswith("containerspec-export-")
        assert rm_cmd == ["buildah", "rm", container_name]

    @pytest.mark.asyncio
    async def test_failed_from_with_missing_container_rm_propagates_without_cleanup_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.from": lambda _cmd: make_proc(returncode=125, stderr=b"image not found"),
                "buildah.rm": lambda _cmd: make_proc(
                    returncode=125,
                    stderr=b"error removing container: container not known",
                ),
            }
        )

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.from failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert not log_records(caplog, "containerspec.buildah.cleanup_failed")

    @pytest.mark.asyncio
    async def test_failed_from_with_unexpected_rm_error_logs_warning_and_preserves_primary_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.from": lambda _cmd: make_proc(returncode=125, stderr=b"disk full"),
                "buildah.rm": lambda _cmd: make_proc(
                    returncode=125, stderr=b"permission denied removing storage"
                ),
            }
        )

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.from failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rm"
        assert "permission denied" in getattr(warning, "error", "")

    @pytest.mark.parametrize(
        ("bad_stage", "bad_stdout", "expected_labels"),
        [
            pytest.param("buildah.from", b"", ["buildah.from", "buildah.rm"], id="from-empty"),
            pytest.param(
                "buildah.from",
                b"line1\nline2\n",
                ["buildah.from", "buildah.rm"],
                id="from-multiline",
            ),
            pytest.param(
                "buildah.mount",
                b"   \n",
                ["buildah.from", "buildah.mount", "buildah.umount", "buildah.rm"],
                id="mount-empty",
            ),
            pytest.param(
                "buildah.mount",
                b"/mnt/a\n/mnt/b\n",
                ["buildah.from", "buildah.mount", "buildah.umount", "buildah.rm"],
                id="mount-multiline",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_invalid_single_line_stdout_rejects_and_runs_teardown(
        self, bad_stage: str, bad_stdout: bytes, expected_labels: list[str]
    ) -> None:
        recorded, dispatch = self._make_dispatcher(
            overrides={bad_stage: lambda _cmd: make_proc(returncode=0, stdout=bad_stdout)}
        )

        with (
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match="returned unexpected output"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert [step for step, _ in recorded] == expected_labels

    @pytest.mark.asyncio
    async def test_failed_mount_with_not_mounted_umount_is_quiet_and_preserves_mount_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.mount": lambda _cmd: make_proc(returncode=125, stderr=b"storage error"),
                "buildah.umount": lambda _cmd: make_proc(
                    returncode=125,
                    stderr=b"Error unmounting container: container is not mounted",
                ),
            }
        )

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.mount failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert not log_records(caplog, "containerspec.buildah.cleanup_failed")

    @pytest.mark.asyncio
    async def test_failed_mount_with_unexpected_umount_error_warns_and_preserves_mount_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.mount": lambda _cmd: make_proc(returncode=125, stderr=b"storage error"),
                "buildah.umount": lambda _cmd: make_proc(
                    returncode=125, stderr=b"device or resource busy"
                ),
            }
        )

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.mount failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.umount"
        assert "device or resource busy" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_completed_mount_with_not_mounted_umount_still_warns(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        _, dispatch = self._make_dispatcher(
            overrides={
                "buildah.copy": lambda _cmd: make_proc(returncode=1, stderr=b"io error"),
                "buildah.umount": lambda _cmd: make_proc(
                    returncode=125, stderr=b"Error unmounting container: not mounted"
                ),
            }
        )

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=dispatch),
            pytest.raises(BuildError, match=r"buildah\.copy failed"),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.umount"


class TestBuildahRootlessExport:
    """Rootless Linux export runs in a Buildah user namespace instead of host mounting."""

    @pytest.mark.parametrize(
        ("platform", "euid", "expected"),
        [
            pytest.param("linux", 1000, True, id="rootless-linux"),
            pytest.param("linux", 0, False, id="rootful-linux"),
            pytest.param("darwin", 1000, False, id="non-linux"),
        ],
    )
    def test_requires_unshare_matches_host_privileges(
        self, platform: str, euid: int, expected: bool
    ) -> None:
        with (
            patch("containerspec.backends.sys.platform", platform),
            patch("containerspec.backends.os.geteuid", return_value=euid, create=True),
        ):
            assert BuildahBackend().requires_unshare is expected

    @pytest.mark.asyncio
    async def test_exports_inside_buildah_unshare_and_tears_down_plainly(
        self, rootless_buildah: None
    ) -> None:
        cmds: list[list[str]] = []

        async def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            cmds.append(list(cmd))
            if cmd[1] == "from":
                return make_proc(returncode=0, stdout=b"containerspec-export-ignored\n")
            return make_proc(returncode=0)

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        container_name = cmds[0][3]
        assert container_name.startswith("containerspec-export-")
        assert cmds == [
            ["buildah", "from", "--name", container_name, "x:sha-abc"],
            [
                "buildah",
                "unshare",
                "--mount",
                f"root={container_name}",
                "--",
                "/bin/sh",
                "-c",
                'exec cp -a -- "$root/." "$1/"',
                "--",
                "/tmp/rootfs",
            ],
            ["buildah", "umount", container_name],
            ["buildah", "rm", container_name],
        ]

    @pytest.mark.asyncio
    async def test_not_mounted_teardown_is_benign_after_rootless_export(
        self, rootless_buildah: None, caplog: pytest.LogCaptureFixture
    ) -> None:
        async def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            if cmd[1] == "from":
                return make_proc(returncode=0, stdout=b"containerspec-export-ignored\n")
            if cmd[1] == "umount":
                return make_proc(
                    returncode=125,
                    stderr=b"Error unmounting container: container is not mounted",
                )
            return make_proc(returncode=0)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        ):
            await BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")

        assert not log_records(caplog, "containerspec.buildah.cleanup_failed")

    @pytest.mark.asyncio
    async def test_cancellation_during_rootless_export_unmounts_and_removes(
        self,
        rootless_buildah: None,
        running_proc: tuple[MagicMock, asyncio.Event],
    ) -> None:
        unshare_proc, unshare_started = running_proc
        recorded: list[list[str]] = []

        async def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            recorded.append(list(cmd))
            if cmd[1] == "from":
                return make_proc(returncode=0, stdout=b"containerspec-export-ignored\n")
            if cmd[1] == "unshare":
                return unshare_proc
            return make_proc(returncode=0)

        with patch("asyncio.create_subprocess_exec", side_effect=fake_exec):
            task = asyncio.create_task(
                BuildahBackend()._export_filesystem(tag="x:sha-abc", dest="/tmp/rootfs")
            )
            await asyncio.wait_for(unshare_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        container_name = recorded[0][3]
        assert [cmd[1] for cmd in recorded] == ["from", "unshare", "umount", "rm"]
        assert recorded[2] == ["buildah", "umount", container_name]
        assert recorded[3] == ["buildah", "rm", container_name]


class TestBuildahImageReclamation:
    """Temporary buildah image reclamation across success, failure, timeout, and concurrency."""

    @pytest.mark.parametrize(
        "missing_stderr",
        [
            "Error: image not known",
            "Error removing image: image is not known",
            "Error: no such image",
        ],
        ids=["image-not-known", "image-is-not-known", "no-such-image"],
    )
    @pytest.mark.asyncio
    async def test_failed_bud_with_missing_image_rmi_is_quiet_and_preserves_bud_error(
        self, missing_stderr: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        cmds_seen: list[tuple[str, list[str]]] = []

        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            cmds_seen.append((step, list(cmd)))
            if step == "buildah.bud":
                return make_proc(returncode=1, stderr=b"RUN false failed")
            if step == "buildah.rmi":
                return make_proc(returncode=125, stderr=missing_stderr.encode())
            return make_proc(returncode=0)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            pytest.raises(BuildError, match=r"buildah\.bud failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        assert [step for step, _ in cmds_seen] == ["buildah.bud", "buildah.rmi"]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert cmds_seen[1][1] == ["buildah", "rmi", "-f", temp_tag]
        assert not log_records(caplog, "containerspec.buildah.cleanup_failed")

    @pytest.mark.asyncio
    async def test_failed_bud_with_unexpected_rmi_error_warns_and_preserves_bud_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            if step == "buildah.bud":
                return make_proc(returncode=1, stderr=b"RUN false failed")
            if step == "buildah.rmi":
                return make_proc(returncode=125, stderr=b"permission denied removing image store")
            return make_proc(returncode=0)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            pytest.raises(BuildError, match=r"buildah\.bud failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rmi"
        assert "permission denied" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_push_failure_reclaims_temporary_image(self) -> None:
        cmds_seen: list[tuple[str, list[str]]] = []

        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            cmds_seen.append((step, list(cmd)))
            if step == "buildah.push.oci":
                return make_proc(returncode=1, stderr=b"disk full")
            return make_proc(returncode=0)

        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            pytest.raises(BuildError, match=r"buildah\.push\.oci failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        assert [step for step, _ in cmds_seen] == [
            "buildah.bud",
            "buildah.push.oci",
            "buildah.rmi",
        ]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert cmds_seen[2][1] == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_cancellation_during_bud_reclaims_temporary_image_and_raises_cancelled(
        self, running_proc: tuple[MagicMock, asyncio.Event]
    ) -> None:
        bud_proc, bud_started = running_proc
        cmds_seen: list[tuple[str, list[str]]] = []

        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            cmds_seen.append((step, list(cmd)))
            if step == "buildah.bud":
                return bud_proc
            return make_proc(returncode=0)

        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        ):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                )
            )
            await asyncio.wait_for(bud_started.wait(), timeout=5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)

        assert [step for step, _ in cmds_seen] == ["buildah.bud", "buildah.rmi"]
        temp_tag = cmds_seen[0][1][cmds_seen[0][1].index("-t") + 1]
        assert _TEMP_BUILDAH_TAG_RE.fullmatch(temp_tag)
        assert cmds_seen[1][1] == ["buildah", "rmi", "-f", temp_tag]

    @pytest.mark.asyncio
    async def test_happy_path_rmi_failure_raises_build_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            if _buildah_step(cmd) == "buildah.rmi":
                return make_proc(returncode=125, stderr=b"image is in use by a container")
            return make_proc(returncode=0)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
            pytest.raises(BuildError, match=r"buildah\.rmi failed"),
        ):
            await BuildahBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=False,
            )

        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rmi"

    @pytest.mark.asyncio
    async def test_happy_path_rmi_timeout_raises_build_error(
        self,
        running_proc: tuple[MagicMock, asyncio.Event],
        fake_clock: FakeClock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        rmi_proc, rmi_started = running_proc

        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            if _buildah_step(cmd) == "buildah.rmi":
                return rmi_proc
            return make_proc(returncode=0)

        with (
            caplog.at_level(logging.WARNING, logger="containerspec"),
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        ):
            task = asyncio.create_task(
                BuildahBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="oci",
                    output_path="/tmp/tar.tar",
                    labels={},
                    pull=False,
                )
            )
            await asyncio.wait_for(rmi_started.wait(), timeout=5)
            fake_clock.advance(_BUILDAH_CLEANUP_TIMEOUT_SECONDS)
            with pytest.raises(
                BuildError,
                match=rf"buildah\.rmi timed out after {_BUILDAH_CLEANUP_TIMEOUT_SECONDS:g}s",
            ):
                await asyncio.wait_for(task, timeout=5)

        rmi_proc.terminate.assert_called_once_with()
        (warning,) = log_records(caplog, "containerspec.buildah.cleanup_failed")
        assert getattr(warning, "label", None) == "buildah.rmi"
        assert "timed out" in getattr(warning, "error", "")

    @pytest.mark.asyncio
    async def test_concurrent_builds_use_distinct_temporary_tags(self) -> None:
        bud_tags: list[str] = []
        rmi_tags: list[str] = []
        both_building = asyncio.Event()

        def fake_exec(*cmd: str, **_kwargs: object) -> MagicMock:
            step = _buildah_step(cmd)
            if step == "buildah.bud":
                bud_tags.append(cmd[cmd.index("-t") + 1])
                if len(bud_tags) == 2:
                    both_building.set()
                proc = make_proc(returncode=0)

                async def _wait() -> int:
                    await asyncio.wait_for(both_building.wait(), timeout=5)
                    return 0

                proc.wait = AsyncMock(side_effect=_wait)
                return proc
            if step == "buildah.rmi":
                rmi_tags.append(cmd[3])
            return make_proc(returncode=0)

        backend = BuildahBackend()
        with (
            patch("containerspec.rootfs.shutil.which", return_value="/usr/bin/buildah"),
            patch("asyncio.create_subprocess_exec", side_effect=fake_exec),
        ):
            await asyncio.gather(
                backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="same:sha-1234",
                    output_type="oci",
                    output_path="/tmp/a.tar",
                    labels={},
                    pull=False,
                ),
                backend.solve_and_export(
                    dockerfile="FROM base\n",
                    tag="same:sha-1234",
                    output_type="oci",
                    output_path="/tmp/b.tar",
                    labels={},
                    pull=False,
                ),
            )

        assert len(bud_tags) == 2
        assert len(set(bud_tags)) == 2
        assert all(_TEMP_BUILDAH_TAG_RE.fullmatch(t) for t in bud_tags)
        assert sorted(rmi_tags) == sorted(bud_tags)


class TestDockerBackend:
    def test_supports_buildkit_is_false(self) -> None:
        backend = DockerBackend()
        assert isinstance(backend, BuildBackend)
        assert backend.supports_buildkit is False

    @pytest.mark.asyncio
    async def test_build_calls_images_build(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        backend = DockerBackend(client=client)
        await backend.solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={"containerspec.image_spec": "{}"},
            pull=True,
        )
        client.images.build.assert_called_once()
        kwargs = client.images.build.call_args.kwargs
        assert kwargs["tag"] == "x:sha-abc"
        assert kwargs["pull"] is True
        assert kwargs["rm"] is True
        assert kwargs["labels"] == {"containerspec.image_spec": "{}"}
        assert "buildargs" not in kwargs
        assert "platform" not in kwargs
        assert "target" not in kwargs
        assert "nocache" not in kwargs

    @pytest.mark.asyncio
    async def test_forwards_buildargs_and_platform_to_images_build(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        await DockerBackend(client=client).solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            build_args={"B": "2", "A": "1"},
            platform="linux/arm64",
        )
        kwargs = client.images.build.call_args.kwargs
        # docker-py records the build args as an explicit mapping, unlike the CLI flags.
        assert kwargs["buildargs"] == {"A": "1", "B": "2"}
        assert kwargs["platform"] == "linux/arm64"

    @pytest.mark.asyncio
    async def test_forwards_target_and_nocache_to_images_build(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        await DockerBackend(client=client).solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            target_stage="runtime",
            no_cache=True,
        )
        kwargs = client.images.build.call_args.kwargs
        assert kwargs["target"] == "runtime"
        assert kwargs["nocache"] is True

    @pytest.mark.asyncio
    async def test_rejects_no_cache_filter_before_opening_a_client(self) -> None:
        with (
            patch(
                "containerspec.backends.open_docker_client",
                side_effect=AssertionError("a Docker client must not be opened"),
            ),
            pytest.raises(SpecValidationError, match="no_cache_filter"),
        ):
            await DockerBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                no_cache_filter=("builder",),
            )

    @pytest.mark.asyncio
    async def test_rejects_invalid_build_options_before_daemon_contact(self) -> None:
        client = MagicMock()
        backend = DockerBackend(client=client)
        with pytest.raises(SpecValidationError, match="platform"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                platform="linux",
            )
        client.images.build.assert_not_called()

    @pytest.mark.asyncio
    async def test_staged_context_uses_context_dockerfile(self, tmp_path: Path) -> None:
        """With a staged context, the daemon must build the context's own Dockerfile.

        docker-py resolves ``dockerfile=`` inside the context tarball, so an
        absolute host path there is never found.
        """
        (tmp_path / "Dockerfile").write_text("FROM base\nCOPY ctx_ab12cd34_app.py /app.py\n")
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        backend = DockerBackend(client=client)
        await backend.solve_and_export(
            dockerfile="FROM base\nCOPY ./app.py /app.py\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(tmp_path),
        )
        kwargs = client.images.build.call_args.kwargs
        assert kwargs["path"] == str(tmp_path)
        assert kwargs["dockerfile"] == "Dockerfile"

    @pytest.mark.asyncio
    async def test_raises_builderror_for_non_docker_output(self) -> None:
        client = MagicMock()
        backend = DockerBackend(client=client)
        with pytest.raises(BuildError, match="output_type='oci'"):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="oci",
                output_path="/tmp/tar.tar",
                labels={},
                pull=True,
            )
        client.images.build.assert_not_called()

    def test_is_frozen_dataclass(self) -> None:
        backend = DockerBackend()
        with pytest.raises(dataclasses.FrozenInstanceError):
            backend.client = MagicMock()  # type: ignore[misc]

    @pytest.mark.asyncio
    async def test_creates_and_closes_ephemeral_client_off_the_event_loop(self) -> None:
        loop_thread = threading.get_ident()
        factory_threads: list[int] = []
        fake_client = MagicMock()
        fake_client.images.build.return_value = (MagicMock(), [])
        fake_docker = MagicMock()

        def from_env() -> MagicMock:
            factory_threads.append(threading.get_ident())
            return fake_client

        fake_docker.from_env.side_effect = from_env
        backend = DockerBackend(client=None)
        with patch.dict(sys.modules, {"docker": fake_docker}):
            await backend.solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=True,
            )
        assert factory_threads
        assert factory_threads[0] != loop_thread
        assert backend.client is None
        fake_client.images.build.assert_called_once()
        fake_client.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_cancellation_defers_ephemeral_client_close_until_the_build_worker_exits(
        self,
    ) -> None:
        build_started = threading.Event()
        release_build = threading.Event()
        build_finished = threading.Event()
        client_closed = threading.Event()
        client_state_during_build: list[bool] = []
        fake_client = MagicMock()
        fake_client.closed = False

        def close() -> None:
            fake_client.closed = True
            client_closed.set()

        def build(**_kwargs: object) -> tuple[MagicMock, list[object]]:
            build_started.set()
            try:
                assert release_build.wait(timeout=5)
                client_state_during_build.append(fake_client.closed)
                return MagicMock(), []
            finally:
                build_finished.set()

        fake_client.close.side_effect = close
        fake_client.images.build.side_effect = build
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = fake_client
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(
                DockerBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="docker",
                    output_path=None,
                    labels={},
                    pull=True,
                )
            )
            assert await asyncio.to_thread(build_started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            release_build.set()
            assert await asyncio.to_thread(build_finished.wait, 5)
            assert await asyncio.to_thread(client_closed.wait, 5)

        fake_client.close.assert_called_once_with()
        assert client_state_during_build == [False]

    @pytest.mark.asyncio
    async def test_cancellation_reports_a_build_failure_from_the_same_turn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        build_started = threading.Event()
        release_build = threading.Event()
        fake_client = MagicMock()
        loop = asyncio.get_running_loop()
        reported = asyncio.Event()

        class _WarningObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    reported.set()

        def build(**_kwargs: object) -> None:
            build_started.set()
            assert release_build.wait(timeout=5)
            # Deliver cancellation and the worker failure in one event-loop turn.
            loop.call_soon_threadsafe(task.cancel)
            raise RuntimeError("build worker failed")

        fake_client.images.build.side_effect = build
        task = asyncio.create_task(
            DockerBackend(client=fake_client).solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )
        )
        observer = _WarningObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                assert await asyncio.to_thread(build_started.wait, 5)
                release_build.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                await asyncio.wait_for(reported.wait(), timeout=5)
        finally:
            cs_logger.removeHandler(observer)

        (record,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(record, "error", None) == "build worker failed"
        fake_client.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_closes_ephemeral_client_on_build_failure(self) -> None:
        fake_client = MagicMock()
        fake_client.images.build.side_effect = RuntimeError("daemon disconnected")
        fake_docker = MagicMock()
        fake_docker.from_env.return_value = fake_client

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(RuntimeError, match="daemon disconnected"),
        ):
            await DockerBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )
        fake_client.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_does_not_close_caller_supplied_client(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        await DockerBackend(client=client).solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
        )
        client.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_uses_forwarded_client_without_opening_a_second_connection(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        fake_docker = MagicMock()

        with patch.dict(sys.modules, {"docker": fake_docker}):
            await DockerBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                client=client,
            )

        fake_docker.from_env.assert_not_called()
        client.images.build.assert_called_once()
        client.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_accepts_the_same_client_forwarded_and_held(self) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])

        await DockerBackend(client=client).solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            client=client,
        )

        client.images.build.assert_called_once()
        client.close.assert_not_called()

    @pytest.mark.asyncio
    async def test_rejects_conflicting_clients_before_building(self) -> None:
        held_client = MagicMock()
        forwarded_client = MagicMock()
        fake_docker = MagicMock()

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            pytest.raises(ValueError, match="Conflicting Docker clients"),
        ):
            await DockerBackend(client=held_client).solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
                client=forwarded_client,
            )

        fake_docker.from_env.assert_not_called()
        held_client.images.build.assert_not_called()
        forwarded_client.images.build.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_staged_context_uses_fileobj(self, tmp_path: Path) -> None:
        client = MagicMock()
        client.images.build.return_value = (MagicMock(), [])
        empty_context = tmp_path / "empty-context"
        empty_context.mkdir()

        await DockerBackend(client=client).solve_and_export(
            dockerfile="FROM base\n",
            tag="x:sha-abc",
            output_type="docker",
            output_path=None,
            labels={},
            pull=False,
            context_path=str(empty_context),
        )

        kwargs = client.images.build.call_args.kwargs
        assert "path" not in kwargs
        assert kwargs["fileobj"].read() == b"FROM base\n"

    @pytest.mark.asyncio
    async def test_client_acquisition_failure_propagates_without_an_abandoned_worker_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """An ordinary acquisition error reaches the caller once, not as a background failure."""
        failure = RuntimeError("docker config failed")
        fake_docker = MagicMock()
        fake_docker.from_env.side_effect = failure

        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(RuntimeError, match="docker config failed") as exc_info,
        ):
            await DockerBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        assert exc_info.value is failure
        assert not log_records(caplog, "containerspec.build.abandoned_worker_failed")

    @pytest.mark.asyncio
    async def test_cancellation_during_client_acquisition_closes_late_client_once(self) -> None:
        started = threading.Event()
        release = threading.Event()
        closed = threading.Event()
        late_client = MagicMock()
        late_client.close.side_effect = closed.set
        fake_docker = MagicMock()

        def from_env() -> MagicMock:
            started.set()
            assert release.wait(timeout=5)
            return late_client

        fake_docker.from_env.side_effect = from_env
        with patch.dict(sys.modules, {"docker": fake_docker}):
            task = asyncio.create_task(
                DockerBackend().solve_and_export(
                    dockerfile="FROM base\n",
                    tag="x:sha-abc",
                    output_type="docker",
                    output_path=None,
                    labels={},
                    pull=False,
                )
            )
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            release.set()
            assert await asyncio.to_thread(closed.wait, 5)

        late_client.close.assert_called_once_with()
        late_client.images.build.assert_not_called()

    @pytest.mark.asyncio
    async def test_cancellation_reports_a_late_client_acquisition_failure(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        started = threading.Event()
        release = threading.Event()
        reported = asyncio.Event()
        secret = "docker-config-secret"
        fake_docker = MagicMock()

        def from_env() -> None:
            started.set()
            assert release.wait(timeout=5)
            raise RuntimeError(f"could not read Docker config: {secret}")

        class _WarningObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    reported.set()

        fake_docker.from_env.side_effect = from_env
        observer = _WarningObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with (
                patch.dict(sys.modules, {"docker": fake_docker}),
                bind_output_redaction({secret: "<redacted>"}),
                caplog.at_level(logging.WARNING, logger="containerspec"),
            ):
                task = asyncio.create_task(
                    DockerBackend().solve_and_export(
                        dockerfile="FROM base\n",
                        tag="x:sha-abc",
                        output_type="docker",
                        output_path=None,
                        labels={},
                        pull=False,
                    )
                )
                assert await asyncio.to_thread(started.wait, 5)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)
                release.set()
                await asyncio.wait_for(reported.wait(), timeout=5)
        finally:
            cs_logger.removeHandler(observer)

        (record,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(record, "operation", None) == "docker.from_env"
        assert getattr(record, "error", None) == "could not read Docker config: <redacted>"

    @pytest.mark.asyncio
    async def test_cancellation_reports_an_acquisition_failure_from_the_same_turn(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        started = threading.Event()
        release = threading.Event()
        fake_docker = MagicMock()
        workers: list[asyncio.Task[Any]] = []
        real_create_task = asyncio.create_task

        def capture_worker(coro: Any) -> asyncio.Task[Any]:
            worker = real_create_task(coro)
            workers.append(worker)
            return worker

        def from_env() -> None:
            started.set()
            assert release.wait(timeout=5)
            raise RuntimeError("docker config failed")

        fake_docker.from_env.side_effect = from_env
        task = asyncio.create_task(
            DockerBackend().solve_and_export(
                dockerfile="FROM base\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )
        )
        with (
            patch.dict(sys.modules, {"docker": fake_docker}),
            patch("containerspec.backends.asyncio.create_task", side_effect=capture_worker),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            assert await asyncio.to_thread(started.wait, 5)
            (worker,) = workers
            # Complete acquisition and cancellation together, with the worker
            # already done when the caller observes CancelledError.
            worker.add_done_callback(lambda _: task.cancel())
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
            await asyncio.sleep(0)

        (record,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(record, "operation", None) == "docker.from_env"
        assert getattr(record, "error", None) == "docker config failed"

    @pytest.mark.asyncio
    async def test_translates_docker_build_error_with_generator_build_log(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        def log_gen() -> Iterator[Any]:
            yield {"stream": "Step 1/2 : FROM alpine:3.20\n"}
            yield {"stream": "retrying...\n"}
            yield {"stream": "retrying...\n"}
            yield {
                "error": "The command '/bin/sh -c false' returned a non-zero code: 2",
                "errorDetail": {
                    "code": 2,
                    "message": "The command '/bin/sh -c false' returned a non-zero code: 2",
                },
            }

        docker_exc = DockerBuildError(
            "The command '/bin/sh -c false' returned a non-zero code: 2",
            log_gen(),
        )
        client = MagicMock()
        client.images.build.side_effect = docker_exc
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine:3.20\nRUN false\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.__cause__ is docker_exc
        assert err.cmd is None
        assert err.returncode == 2
        assert err.reason == (
            "docker build failed: The command '/bin/sh -c false' returned a non-zero code: 2"
        )
        assert err.stderr is not None
        assert err.stderr.splitlines() == [
            "Step 1/2 : FROM alpine:3.20",
            "retrying...",
            "retrying...",
            "The command '/bin/sh -c false' returned a non-zero code: 2",
        ]

    @pytest.mark.asyncio
    async def test_docker_build_error_preserves_distinct_error_detail_and_ignores_bool_code(
        self,
    ) -> None:
        from docker.errors import BuildError as DockerBuildError

        def log_gen() -> Iterator[Any]:
            yield {"stream": "Step 1/1 : RUN oops\n"}
            yield {
                "error": "outer error",
                "errorDetail": {"code": True, "message": "distinct detail message"},
            }

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("outer error", log_gen())
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine:3.20\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.returncode is None
        assert err.stderr == "Step 1/1 : RUN oops\nouter error\ndistinct detail message"

    @pytest.mark.asyncio
    async def test_docker_build_error_empty_log_falls_back_to_reason(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("manifest unknown", (x for x in ()))
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM missing:latest\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.returncode is None
        assert err.stderr == "manifest unknown"
        assert err.reason == "docker build failed: manifest unknown"

    @pytest.mark.asyncio
    async def test_docker_build_error_broken_log_iterator_does_not_mask_failure(self) -> None:
        from docker.errors import BuildError as DockerBuildError

        def broken_after_one() -> Iterator[Any]:
            yield {"stream": "Step 1/2 : FROM alpine\n"}
            raise OSError("socket reset")

        client = MagicMock()
        client.images.build.side_effect = DockerBuildError("build failed", broken_after_one())
        backend = DockerBackend(client=client)

        with pytest.raises(BuildError) as exc_info:
            await backend.solve_and_export(
                dockerfile="FROM alpine\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )

        err = exc_info.value
        assert err.stderr is not None
        assert "Step 1/2 : FROM alpine" in err.stderr
        assert "socket reset" in err.stderr

        def broken_immediately() -> Iterator[Any]:
            raise RuntimeError("broken stream")
            yield {}

        client.images.build.side_effect = DockerBuildError("primary reason", broken_immediately())
        with pytest.raises(BuildError) as exc_info2:
            await backend.solve_and_export(
                dockerfile="FROM alpine\n",
                tag="x:sha-abc",
                output_type="docker",
                output_path=None,
                labels={},
                pull=False,
            )
        assert exc_info2.value.stderr == "primary reason"

    def test_format_docker_build_log_preserves_tail_and_terminal_returncode(self) -> None:
        from containerspec.backends import _format_docker_build_log

        def huge_gen() -> Iterator[dict[str, object]]:
            for i in range(1000):
                yield {"stream": f"line-{i:04d}-{'x' * 50}\n"}
            yield {
                "error": "FINAL_BUILD_FAILURE",
                "errorDetail": {"code": 42, "message": "FINAL_BUILD_FAILURE"},
            }

        text, rc = _format_docker_build_log(huge_gen(), max_chars=80)
        assert rc == 42
        assert text is not None
        assert len(text) <= 80
        assert text.startswith("... (build log truncated)\n")
        assert "FINAL_BUILD_FAILURE" in text
        assert "line-0000" not in text

    def test_format_docker_build_log_zero_max_chars_still_captures_returncode(self) -> None:
        from containerspec.backends import _format_docker_build_log

        text, rc = _format_docker_build_log(
            [{"stream": "Step 1/1\n"}, {"errorDetail": {"code": 9, "message": "boom"}}],
            max_chars=0,
        )
        assert text is None
        assert rc == 9

    def test_format_docker_build_log_redacts_output_and_iterator_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        secret = "docker-log-secret-7788"

        def broken_secret_gen() -> Iterator[dict[str, object]]:
            yield {"stream": f"echoed {secret}\n"}
            raise OSError(f"stream reset after {secret}")

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            bind_output_redaction({secret: "<redacted>"}),
        ):
            text, rc = _format_docker_build_log(broken_secret_gen())

        assert rc is None
        assert text is not None
        assert secret not in text
        assert "echoed <redacted>" in text
        assert "stream reset after <redacted>" in text
        (err_log,) = [
            r for r in caplog.records if r.message == "containerspec.docker.build_log_error"
        ]
        assert secret not in str(getattr(err_log, "error", ""))

    def test_format_docker_build_log_redacts_iterator_error_exactly_once(self) -> None:
        from containerspec._process import bind_output_redaction
        from containerspec.backends import _format_docker_build_log

        rules = {
            "ENV PASSWORD=redacted": "ENV PASSWORD=<redacted>",
            "redacted": "<redacted>",
        }

        def broken_gen() -> Iterator[dict[str, object]]:
            yield {"stream": "build step\n"}
            raise OSError("stream failed with ENV PASSWORD=redacted")

        with bind_output_redaction(rules):
            text, rc = _format_docker_build_log(broken_gen())

        assert rc is None
        assert text == (
            "build step\n(build log interrupted: stream failed with ENV PASSWORD=<redacted>)"
        )


def _completed_proc(returncode: int = 0) -> subprocess.CompletedProcess[bytes]:
    return subprocess.CompletedProcess(
        args=["docker", "buildx", "version"],
        returncode=returncode,
    )


def _run_raising(exc: BaseException) -> Callable[..., subprocess.CompletedProcess[bytes]]:
    def _raise(*args: object, **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        raise exc

    return _raise


class TestCloseDockerClient:
    @pytest.mark.asyncio
    async def test_close_timeout_is_an_error_without_a_primary_failure(
        self, fake_clock: FakeClock
    ) -> None:
        close_started = threading.Event()
        release_close = threading.Event()
        close_finished = threading.Event()
        client = MagicMock()

        def close() -> None:
            close_started.set()
            try:
                assert release_close.wait(timeout=5)
            finally:
                close_finished.set()

        client.close.side_effect = close
        task = asyncio.create_task(close_docker_client(client, primary_failed=False))
        try:
            assert await asyncio.to_thread(close_started.wait, 5)
            fake_clock.advance(_DOCKER_CLIENT_CLOSE_TIMEOUT_SECONDS)
            with pytest.raises(TimeoutError, match="docker client close timed out after 30s"):
                await asyncio.wait_for(task, timeout=5)
        finally:
            release_close.set()
            if close_started.is_set():
                assert await asyncio.to_thread(close_finished.wait, 5)

    @pytest.mark.asyncio
    async def test_cancellation_finishes_close_then_propagates(self) -> None:
        close_started = threading.Event()
        release_close = threading.Event()
        close_finished = threading.Event()
        client = MagicMock()

        def close() -> None:
            close_started.set()
            try:
                assert release_close.wait(timeout=5)
            finally:
                close_finished.set()

        client.close.side_effect = close
        task = asyncio.create_task(close_docker_client(client, primary_failed=False))
        assert await asyncio.to_thread(close_started.wait, 5)

        task.cancel()
        release_close.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        assert close_finished.is_set()
        client.close.assert_called_once_with()

    @pytest.mark.asyncio
    async def test_raises_close_failure_after_a_successful_build(self) -> None:
        client = MagicMock()
        client.close.side_effect = RuntimeError("close failed")

        with pytest.raises(RuntimeError, match="close failed"):
            await close_docker_client(client, primary_failed=False)

    @pytest.mark.asyncio
    async def test_suppresses_close_failure_while_a_primary_error_propagates(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        client = MagicMock()
        client.close.side_effect = RuntimeError("close failed")

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            await close_docker_client(client, primary_failed=True)

        (record,) = log_records(caplog, "containerspec.docker.client_close_failed")
        assert getattr(record, "error", None) == "close failed"

    @pytest.mark.asyncio
    async def test_close_diagnostics_are_redacted(self, caplog: pytest.LogCaptureFixture) -> None:
        client = MagicMock()
        client.close.side_effect = RuntimeError("failed for token hunter2")

        with (
            bind_output_redaction({"hunter2": "<redacted>"}),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            await close_docker_client(client, primary_failed=True)

        (record,) = log_records(caplog, "containerspec.docker.client_close_failed")
        assert "hunter2" not in str(getattr(record, "error", ""))
        assert "<redacted>" in str(getattr(record, "error", ""))


class TestAutoDetect:
    def test_target_annotation_resolves_at_runtime(self) -> None:
        from containerspec.backends import auto_detect_backend

        # Keep runtime introspection resolvable without importing targets;
        # Any is the runtime stand-in for the statically narrowed protocol.
        assert get_type_hints(auto_detect_backend)["target"] == Any | None

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_docker_target_uses_buildkit_when_buildx_available(
        self, mock_which: MagicMock, mock_run: MagicMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=DockerTarget(name="x"))
        assert isinstance(backend, BuildKitBackend)
        mock_run.assert_called_once_with(
            ["docker", "buildx", "version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30.0,
            check=False,
        )
        assert not log_records(caplog, "containerspec.backend.buildx_unavailable")

    @pytest.mark.parametrize(
        ("docker_path", "buildx_check", "reason"),
        [
            (None, lambda *args, **kwargs: _completed_proc(0), "docker_not_on_path"),
            ("/usr/bin/docker", lambda *args, **kwargs: _completed_proc(1), "nonzero_exit"),
        ],
        ids=["docker-missing", "buildx-nonzero-exit"],
    )
    def test_buildx_fallback_warns_with_a_reason(
        self,
        docker_path: str | None,
        buildx_check: Callable[..., subprocess.CompletedProcess[bytes]],
        reason: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec.backends import auto_detect_backend

        with (
            patch("containerspec.backends.shutil.which", return_value=docker_path),
            patch("containerspec.backends.subprocess.run", side_effect=buildx_check),
            caplog.at_level(logging.WARNING, logger="containerspec"),
        ):
            backend = auto_detect_backend(target=DockerTarget(name="x"))

        assert isinstance(backend, DockerBackend)
        (record,) = log_records(caplog, "containerspec.backend.buildx_unavailable")
        assert getattr(record, "reason", None) == reason
        assert getattr(record, "fallback_backend", None) == "DockerBackend"
        assert getattr(record, "target", None) == "DockerTarget"

    @pytest.mark.parametrize(
        ("exc", "expected_match"),
        [
            (
                subprocess.TimeoutExpired(cmd=["docker", "buildx", "version"], timeout=30.0),
                "timed out after 30s",
            ),
            (OSError("exec failed"), "failed"),
        ],
        ids=["buildx-timeout", "exec-oserror"],
    )
    @pytest.mark.parametrize(
        "target",
        [DockerTarget(name="x"), FirecrackerRootfsTarget(path="/tmp/rootfs.ext4")],
        ids=["docker-target", "rootfs-target"],
    )
    def test_buildx_liveness_or_exec_failure_raises_build_error(
        self,
        exc: Exception,
        expected_match: str,
        target: BuildTarget,
    ) -> None:
        from containerspec.backends import auto_detect_backend

        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        with (
            patch("containerspec.backends.shutil.which", side_effect=which),
            patch("containerspec.backends.subprocess.run", side_effect=_run_raising(exc)),
            pytest.raises(BuildError, match=expected_match) as exc_info,
        ):
            auto_detect_backend(target=target)

        err = exc_info.value
        assert err.__cause__ is exc
        assert err.cmd == ["docker", "buildx", "version"]
        assert "backend=DockerBackend()" in str(err)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_reuses_the_supplied_docker_client_for_the_fallback(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        """A detected fallback must build over the caller's daemon connection."""
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(1)
        from containerspec.backends import auto_detect_backend

        existing = MagicMock()
        backend = auto_detect_backend(target=DockerTarget(name="x"), client=existing)

        assert isinstance(backend, DockerBackend)
        assert backend.client is existing

    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_uses_buildah_when_available(self, mock_which: MagicMock) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/buildah" if cmd == "buildah" else None

        mock_which.side_effect = which
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, BuildahBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_buildkit(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        mock_which.side_effect = which
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, BuildKitBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_dockerbackend_when_buildx_unavailable(
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        def which(cmd: str) -> str | None:
            return "/usr/bin/docker" if cmd == "docker" else None

        mock_which.side_effect = which
        mock_run.return_value = _completed_proc(1)
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)
        (record,) = log_records(caplog, "containerspec.backend.buildx_unavailable")
        assert getattr(record, "reason", None) == "nonzero_exit"
        assert getattr(record, "fallback_backend", None) == "none"
        assert getattr(record, "target", None) == "FirecrackerRootfsTarget"

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_rootfs_target_falls_back_to_dockerbackend(
        self,
        mock_which: MagicMock,
        mock_run: MagicMock,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        mock_which.return_value = None
        from containerspec.backends import auto_detect_backend

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            backend = auto_detect_backend(target=FirecrackerRootfsTarget(path="/tmp/rootfs.ext4"))
        assert isinstance(backend, DockerBackend)
        mock_run.assert_not_called()
        (record,) = log_records(caplog, "containerspec.backend.buildx_unavailable")
        assert getattr(record, "reason", None) == "docker_not_on_path"
        assert getattr(record, "fallback_backend", None) == "none"
        assert getattr(record, "target", None) == "FirecrackerRootfsTarget"

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_no_target_defaults_to_docker_flow(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend()
        assert isinstance(backend, BuildKitBackend)

    @patch("containerspec.backends.subprocess.run")
    @patch("containerspec.backends.shutil.which")
    def test_registry_target_uses_buildkit_when_buildx_is_available(
        self, mock_which: MagicMock, mock_run: MagicMock
    ) -> None:
        mock_which.return_value = "/usr/bin/docker"
        mock_run.return_value = _completed_proc(0)
        from containerspec.backends import auto_detect_backend

        backend = auto_detect_backend(target=RegistryTarget(name="registry.example.com/app"))

        assert isinstance(backend, BuildKitBackend)
        mock_which.assert_called_once_with("docker")
        mock_run.assert_called_once_with(
            ["docker", "buildx", "version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=30.0,
            check=False,
        )

    def test_registry_target_buildx_timeout_does_not_recommend_a_docker_fallback(self) -> None:
        from containerspec.backends import auto_detect_backend

        timeout_error = subprocess.TimeoutExpired(cmd=["docker", "buildx", "version"], timeout=30.0)
        with (
            patch("containerspec.backends.shutil.which", return_value="/usr/bin/docker"),
            patch("containerspec.backends.subprocess.run", side_effect=timeout_error),
            pytest.raises(BuildError) as exc_info,
        ):
            auto_detect_backend(target=RegistryTarget(name="registry.example.com/app"))

        message = str(exc_info.value)
        assert "RegistryTarget requires docker buildx" in message
        assert "timed out after 30s" in message
        assert "backend=DockerBackend()" not in message
        assert exc_info.value.__cause__ is timeout_error

    @pytest.mark.parametrize(
        ("docker_path", "buildx_returncode", "reason"),
        [
            pytest.param(None, 0, "docker_not_on_path", id="docker-missing"),
            pytest.param("/usr/bin/docker", 1, "nonzero_exit", id="buildx-unavailable"),
        ],
    )
    def test_registry_target_without_buildx_raises_without_falling_back(
        self,
        docker_path: str | None,
        buildx_returncode: int,
        reason: str,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec.backends import auto_detect_backend

        def which(cmd: str) -> str | None:
            # Buildah being installed must not turn a registry push into a Buildah build.
            if cmd == "buildah":
                return "/usr/bin/buildah"
            return docker_path

        with (
            patch("containerspec.backends.shutil.which", side_effect=which),
            patch(
                "containerspec.backends.subprocess.run",
                return_value=_completed_proc(buildx_returncode),
            ),
            caplog.at_level(logging.WARNING, logger="containerspec"),
            pytest.raises(BuildError, match="requires docker buildx") as exc_info,
        ):
            auto_detect_backend(target=RegistryTarget(name="registry.example.com/app"))

        assert reason in str(exc_info.value)
        (record,) = log_records(caplog, "containerspec.backend.buildx_unavailable")
        assert getattr(record, "reason", None) == reason
        assert getattr(record, "fallback_backend", None) == "none"
        assert getattr(record, "target", None) == "RegistryTarget"
