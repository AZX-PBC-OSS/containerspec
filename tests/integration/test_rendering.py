"""Real Docker builds for rendered directives, scripts, and redaction."""

from __future__ import annotations

import logging
import os
import subprocess
import uuid
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.conftest import assert_no_secret_in_logs
from tests.integration.helpers import (
    _buildx_build_rendered_dockerfile,
    _default_buildkit_backend,
    _docker_inspect,
    _docker_run,
    _e2e_syntax_for_backend,
    _make_backend,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _unlink_if_present,
)

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


class TestStopsignalAndShell:
    """Real builds verifying STOPSIGNAL/SHELL config and built-in POSIX insulation."""

    @pytest.mark.asyncio
    async def test_stopsignal_and_shell_are_recorded_in_the_image_config(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .stopsignal("SIGQUIT")
            .shell(["/bin/false"])
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-stopsignal-shell"),
            syntax=_pin_e2e_syntax(),
        )

        config = _docker_inspect(built.tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "SIGQUIT"
        assert config["Shell"] == ["/bin/false"]

    @pytest.mark.asyncio
    async def test_built_in_posix_layers_run_after_a_non_posix_shell(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .stopsignal(9)
            .shell(["/bin/false"])
            .user(uid=1000, gid=1000, name="app")
            .chown("/data")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-shell-insulation"),
            syntax=_pin_e2e_syntax(),
        )

        config = _docker_inspect(built.tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "9"
        result = _docker_run(
            built.tag, "sh", "-c", 'id -u && id -g && stat -c "%u:%g" /data', timeout=30
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["1000", "1000", "1000:1000"]

    @pytest.mark.asyncio
    async def test_inherited_shell_still_insulates_child_stage_layers(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        parent = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .shell(["/bin/false"])
            .user(uid=1000, gid=1000, name="app")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(parent).chown("/data").entrypoint([])
        built = await child.build(
            docker_tag_factory("containerspec-test-inherited-shell"),
            syntax=_pin_e2e_syntax(),
        )

        result = _docker_run(built.tag, "sh", "-c", 'id -u && stat -c "%u:%g" /data', timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["1000", "1000:1000"]


class TestRunScriptBuild:
    """Real builds executing multiline scripts across both rendering backends.

    BuildKit renders a heredoc and the classic builder receives the same body as
    a shell argument. Execution cases run on both engines; BuildKit-only mount
    and shebang cases run separately.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_multiline_script_executes_as_one_shell_program(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_script(
                "first=one\n"
                "second=two\n"
                'printf "%s\\n" "$first" "$second" > /etc/run-script.txt\n'
                "# a comment inside the body\n"
                'printf "unchained\\n" >> /etc/run-script.txt\n'
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["one", "two", "unchained"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_body_may_carry_its_own_heredoc_terminator(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_script(
                "cat <<EOF > /etc/run-script-nested.txt\n"
                "inner\n"
                "EOF\n"
                'printf "outer\\n" >> /etc/run-script-nested.txt\n'
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-nested"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-nested.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == ["inner", "outer"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_python_interpreter_reads_the_script_from_stdin(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("python:3.12-slim")
            )
            .run_script(
                "import sys\n"
                "from pathlib import Path\n"
                "major, minor = sys.version_info[:2]\n"
                "Path('/etc/run-script-python.txt').write_text(f'{major}.{minor}')\n",
                shell="python3",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-python"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-python.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "3.12"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_shell_argv_applies_its_flags(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("alpine:3.20")
            )
            .run_script(
                'printf "%s\\n" "$-" > /etc/run-script-flags.txt\n',
                shell=["/bin/sh", "-eu"],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-flags"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-flags.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        flags = result.stdout.decode().strip()
        assert "e" in flags
        assert "u" in flags

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_active_shell_layer_applies_to_the_script(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # A SHELL directive must end with the flag that consumes the command
        # (``-c``), which is what both backends append the script to.
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .shell(["/bin/sh", "-eu", "-c"])
            .run_script('printf "%s\\n" "$-" > /etc/run-script-active-shell.txt\n')
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-active-shell"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-active-shell.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        flags = result.stdout.decode().strip()
        assert "e" in flags
        assert "u" in flags

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_explicit_interpreter_overrides_an_active_shell(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                _pin_e2e_image("python:3.12-slim")
            )
            .shell(["/bin/bash", "-ec"])
            .run_script(
                "from pathlib import Path\n"
                "Path('/etc/run-script-override.txt').write_text('override-ok')\n",
                shell="python3",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-override"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-override.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "override-ok"

    @pytest.mark.asyncio
    async def test_cache_mount_is_writable_by_the_active_user_in_a_script(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import CacheMount, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .run_script(
                "set -eu\n"
                "mkdir -p /var/cache/app\n"
                "printf 'cached\\n' > /var/cache/app/marker\n"
                "cat /var/cache/app/marker > /home/app/script-ran\n",
                mounts=[CacheMount("/var/cache/app")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-mount"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # The script copies the cache-mount marker into /home/app/script-ran as
        # positive proof the body executed as uid 1000 and could write the
        # mounted cache; /var/cache/app/marker itself stays absent from the image.
        ran = _docker_run(built.tag, "cat", "/home/app/script-ran", timeout=30)
        assert ran.returncode == 0, ran.stderr.decode()
        assert ran.stdout.decode() == "cached\n"

        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /var/cache/app/marker")
        assert leftover.returncode == 0, leftover.stderr.decode()

    @pytest.mark.asyncio
    async def test_buildkit_executes_a_shebang_script_with_its_interpreter(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .run_script(
                "#!/usr/bin/env python3\n"
                "from pathlib import Path\n"
                "Path('/etc/run-script-shebang.txt').write_text('shebang-ok')\n"
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-run-script-shebang"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        result = _docker_run(built.tag, "cat", "/etc/run-script-shebang.txt", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "shebang-ok"


class TestPresentationFormattingBuild:
    """A committed header/comments=False Dockerfile parsed and built by real BuildKit.

    ``build()`` never forwards presentation options, so this renders the file the
    way a caller committing it would and hands it straight to
    ``docker buildx build``. BuildKit must accept the assembled leading comment
    block, the suppressed layer annotations, and the remaining ``#``/``#!`` lines
    inside a heredoc body.
    """

    def test_assembled_header_and_suppressed_comments_build_and_run(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        base = _pin_e2e_image("python:3.12-slim")
        syntax = _pin_e2e_syntax()
        spec = (
            ImageSpec.from_registry(base)
            .run_script(
                "#!/usr/bin/env python3\n"
                "from pathlib import Path\n"
                "Path('/etc/assembled-shebang.txt').write_text('shebang-ok')\n"
            )
            # A SHELL directive only affects later instructions, so the shebang
            # script above still runs under the default shell.
            .shell(["/bin/sh", "-eu", "-c"])
            .stopsignal("SIGTERM")
            .run_script(
                "# a comment inside the heredoc body\n"
                "first=one\n"
                "second=two\n"
                'printf "%s\\n" "$first" "$second" > /etc/assembled-script.txt\n'
            )
            .entrypoint([])
        )
        dockerfile = spec.to_dockerfile(
            syntax=syntax,
            header=["DO NOT EDIT - generated by containerspec", "Source: app/spec.py"],
            comments=False,
        )
        assert dockerfile.startswith(
            f"# syntax={syntax}\n"
            "# DO NOT EDIT - generated by containerspec\n"
            "# Source: app/spec.py\n"
            "\n"
            f"FROM {base}\n"
        )
        assert "# run_script(" not in dockerfile
        assert "# stopsignal" not in dockerfile
        assert "# a comment inside the heredoc body" in dockerfile

        (tmp_path / "Dockerfile").write_text(dockerfile, encoding="utf-8")
        tag = docker_tag_factory("containerspec-test-presentation")
        built = _buildx_build_rendered_dockerfile(
            context=tmp_path, dockerfile=tmp_path / "Dockerfile", tag=tag
        )
        assert built.returncode == 0, built.stderr.decode()

        config = _docker_inspect(tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["StopSignal"] == "SIGTERM"
        assert config["Shell"] == ["/bin/sh", "-eu", "-c"]

        shebang = _docker_run(tag, "cat", "/etc/assembled-shebang.txt", timeout=30)
        assert shebang.returncode == 0, shebang.stderr.decode()
        assert shebang.stdout.decode().strip() == "shebang-ok"

        script = _docker_run(tag, "cat", "/etc/assembled-script.txt", timeout=30)
        assert script.returncode == 0, script.stderr.decode()
        assert script.stdout.decode().splitlines() == ["one", "two"]


class TestDockerRendering:
    """Rendered env/ARG/label directives, redaction, and header assembly against a real daemon."""

    @pytest.mark.asyncio
    async def test_portable_docker_backend_env_healthcheck_and_switch_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .env({"LITERAL": "price$50"})
            .env({"PATH": "/custom/bin:$PATH"}, expand=True)
            .healthcheck(["sh", "-c", "exit 0"], interval="30s", timeout="5s", retries=2)
            .switch_user("nobody")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-portable-directives"),
            backend=DockerBackend(),
        )
        tag = built.tag
        assert built.uid is None

        env_result = _docker_run(tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("LITERAL") == "price$50"
        path_value = env_map.get("PATH", "")
        assert path_value.startswith("/custom/bin:")
        assert "/usr/bin" in path_value.split(":")

        user_result = _docker_run(tag, "id", "-un", timeout=30)
        assert user_result.returncode == 0, user_result.stderr.decode()
        assert user_result.stdout.decode().strip() == "nobody"

        inspect_data = _docker_inspect(tag, timeout=30)
        config = inspect_data[0]["Config"]
        assert isinstance(config, dict)
        healthcheck = config["Healthcheck"]
        assert healthcheck["Test"] == ["CMD", "sh", "-c", "exit 0"]
        assert healthcheck["Interval"] == 30_000_000_000
        assert healthcheck["Timeout"] == 5_000_000_000
        assert healthcheck["Retries"] == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_arg_literal_dollar_and_expand(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("LITERAL", "abc$def")
            .arg("BASE", "/opt")
            .arg("SUB", "$BASE/app", expand=True)
            .env({"OUT_LITERAL": "$LITERAL", "OUT_SUB": "$SUB"}, expand=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-arg-expand-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        env_result = _docker_run(built.tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("OUT_LITERAL") == "abc$def"
        assert env_map.get("OUT_SUB") == "/opt/app"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_env_and_arg_apostrophes_survive_real_build(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .arg("BASE", "ok")
            .arg("ARG_ODD", "don't")
            .arg("ARG_BAL", "a'b'c")
            .arg("ARG_LIT", "it's$BASE")
            .arg("ARG_EXP", "it's$BASE", expand=True)
            .env(
                {
                    "ENV_ODD": "don't",
                    "ENV_BAL": "a'b'c",
                    "ENV_LIT": "it's$BASE",
                }
            )
            .env(
                {
                    "ENV_EXP": "it's$BASE",
                    "FROM_ARG_ODD": "$ARG_ODD",
                    "FROM_ARG_BAL": "$ARG_BAL",
                    "FROM_ARG_LIT": "$ARG_LIT",
                    "FROM_ARG_EXP": "$ARG_EXP",
                },
                expand=True,
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-apostrophes-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        env_result = _docker_run(built.tag, "env", timeout=30)
        assert env_result.returncode == 0, env_result.stderr.decode()
        env_map = dict(
            line.split("=", 1) for line in env_result.stdout.decode().splitlines() if "=" in line
        )
        assert env_map.get("ENV_ODD") == "don't"
        assert env_map.get("ENV_BAL") == "a'b'c"
        assert env_map.get("ENV_LIT") == "it's$BASE"
        assert env_map.get("ENV_EXP") == "it'sok"
        assert env_map.get("FROM_ARG_ODD") == "don't"
        assert env_map.get("FROM_ARG_BAL") == "a'b'c"
        assert env_map.get("FROM_ARG_LIT") == "it's$BASE"
        assert env_map.get("FROM_ARG_EXP") == "it'sok"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_label_persists_in_image_metadata(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .label(
                {
                    "org.opencontainers.image.version": "1.2.3",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "com.example.note": 'say "hi" $LITERAL don\'t \\x',
                    "app.kubernetes.io/name": "containerspec-test",
                }
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-label-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        inspect_data = _docker_inspect(built.tag, timeout=30)
        config = inspect_data[0]["Config"]
        assert isinstance(config, dict)
        labels = config["Labels"]
        assert isinstance(labels, dict)
        assert labels["org.opencontainers.image.version"] == "1.2.3"
        assert labels["org.opencontainers.image.authors"] == "Ada Lovelace <ada@example.com>"
        assert labels["com.example.note"] == 'say "hi" $LITERAL don\'t \\x'
        assert labels["app.kubernetes.io/name"] == "containerspec-test"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_failed_build_redacts_echoed_env_and_arg_secrets(
        self,
        backend_name: str,
        docker_tag_factory: Callable[[str], str],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        from containerspec import BuildError, ImageSpec

        env_secret = f"docker-e2e-env-secret-{uuid.uuid4().hex[:10]}"
        arg_secret = f"docker-e2e-arg-secret-{uuid.uuid4().hex[:10]}"
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .env({"ENV_SECRET": env_secret})
            .arg("ARG_SECRET", arg_secret)
            .run_commands('echo "leak=$ENV_SECRET:$ARG_SECRET" >&2; exit 19')
        )

        saved_path: str | None = None
        try:
            with (
                caplog.at_level(logging.DEBUG, logger="containerspec"),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build(
                    docker_tag_factory(f"containerspec-test-redact-{backend_name}"),
                    backend=_make_backend(backend_name),
                    syntax=_e2e_syntax_for_backend(backend_name),
                )

            err = exc_info.value
            saved_path = err.dockerfile_path
            cause = err.__cause__
            assert isinstance(cause, BuildError)
            assert err.stderr is not None and "<redacted>" in err.stderr
            assert cause.stderr is not None and "<redacted>" in cause.stderr
            for secret in (env_secret, arg_secret):
                assert secret not in str(err)
                assert secret not in str(cause)
                assert secret not in (err.stderr or "")
                assert secret not in (cause.stderr or "")
            assert_no_secret_in_logs(caplog, (env_secret, arg_secret))
        finally:
            _unlink_if_present(saved_path)

    def test_to_dockerfile_syntax_none_builds_with_buildkit(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).apk_install("jq").entrypoint([])
        )
        df = spec.to_dockerfile(syntax=None)
        assert "# syntax=" not in df
        assert "--mount=type=cache" in df

        (tmp_path / "Dockerfile").write_text(df, encoding="utf-8")
        repo = docker_tag_factory("containerspec-test-syntax-none")
        tag = f"{repo}:latest"
        cmd = ["docker", "buildx", "build"]
        builder = os.environ.get("BUILDX_BUILDER")
        if builder:
            cmd.extend(["--builder", builder])
        cmd.extend(["--load", "-t", tag, str(tmp_path)])
        build_result = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            timeout=120,
            check=False,
        )
        assert build_result.returncode == 0, build_result.stderr.decode(errors="replace")

        run_result = _docker_run(tag, "jq", "--version", timeout=30)
        assert run_result.returncode == 0, run_result.stderr.decode()
        assert b"jq-" in run_result.stdout
