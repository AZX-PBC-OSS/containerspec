"""Build-diagnostic and secret-redaction tests across backends and invocation options."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from containerspec import (
    BuildError,
    BuildKitBackend,
    DockerBackend,
    DockerTarget,
    ImageSpec,
    RegistryTarget,
)
from containerspec.targets import _PushedImageMetadata
from tests.conftest import (
    FakeBackend,
    FakeDockerClient,
    _sha256_digest,
    assert_no_secret_in_logs,
    docker_cache_hit_client,
    log_records,
    make_proc,
    record_local_image,
)


def _is_file(path: str | Path) -> bool:
    return Path(path).is_file()


_ATTESTATION_VALUE = (
    "mode=max,builder-id=https://builderuser:builderpass@builder.example,token=attestation-secret"
)
_MASKED_ATTESTATION_VALUE = (
    "mode=max,builder-id=https://<redacted>@builder.example,token=<redacted>"
)


class TestBuildSecretRedaction:
    @pytest.mark.asyncio
    async def test_build_error_redaction_is_single_pass_from_capture_to_outer_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"PASSWORD": "redacted"}
        )
        client = FakeDockerClient()
        proc_fail = make_proc(returncode=1, stderr=b"step failed with ENV PASSWORD=redacted")

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == "step failed with ENV PASSWORD=<redacted>"
        assert "<<redacted>>" not in str(err)
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "stderr", None) == err.stderr

    @pytest.mark.parametrize("save_succeeds", [True, False], ids=["saved", "write-failed"])
    @pytest.mark.asyncio
    async def test_failed_dockerfile_details_redact_secret_path_segments(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
        save_succeeds: bool,
    ) -> None:
        secret = "temporary-path-secret-7788"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env({"API_TOKEN": secret})
        client = FakeDockerClient()
        backend = FakeBackend(error=BuildError("buildx failed"))
        debug_tmp = tmp_path / secret / "present"
        debug_tmp.mkdir(parents=True)
        monkeypatch.setattr(tempfile, "tempdir", str(debug_tmp))
        if not save_succeeds:

            def _deny_temp_file(*args: object, **kwargs: object) -> object:
                raise OSError(28, "No space left on device", str(debug_tmp / "Dockerfile"))

            monkeypatch.setattr(tempfile, "NamedTemporaryFile", _deny_temp_file)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=backend)

        err = exc_info.value
        assert secret not in err.reason
        assert secret not in str(err)
        assert_no_secret_in_logs(caplog, (secret,))
        if save_succeeds:
            assert err.dockerfile_path is not None
            assert _is_file(err.dockerfile_path)
            assert "Failed Dockerfile saved to" in err.reason
        else:
            assert err.dockerfile_path is None
            assert "Failed to save debug Dockerfile" in err.reason

    @pytest.mark.asyncio
    async def test_buildkit_redacts_env_arg_escaped_short_and_stage_secrets_from_logs_and_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        env_secret = "super-secret-env-token-998877"
        dollar_secret = "tok$1234"
        arg_secret = "super-secret-arg-default-665544"
        stage_secret = "stage-only-secret-443322"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_TOKEN": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": env_secret, "DOLLAR_SECRET": dollar_secret, "SHORT": "ab"})
            .arg("BUILD_TOKEN", arg_secret)
        )
        client = FakeDockerClient()

        echoed_stderr = (
            f"ENV SHORT=ab\n"
            f"echoed {env_secret} and {dollar_secret} and tok\\$1234\n"
            f"arg={arg_secret} stage={stage_secret}\n"
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail) as mock_exec,
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        outer = exc_info.value
        # Subprocess still receives the real canonical JSON label.
        raw_argv = list(mock_exec.call_args.args)
        assert any(env_secret in tok and arg_secret in tok for tok in raw_argv)

        cause = outer.__cause__
        assert isinstance(cause, BuildError)
        assert cause.cmd is not None
        assert outer.cmd is not None
        assert outer.cmd == cause.cmd
        assert outer.returncode == cause.returncode == 1
        assert outer.stderr == cause.stderr
        assert outer.stderr is not None
        assert "ENV SHORT=<redacted>" in outer.stderr
        assert "exit code 1 on linux/amd64" in outer.stderr

        forbidden = (
            env_secret,
            dollar_secret,
            "tok\\$1234",
            arg_secret,
            stage_secret,
            "ENV SHORT=ab",
        )
        for text in (str(outer), str(cause), outer.stderr, " ".join(outer.cmd)):
            for secret in forbidden:
                assert secret not in text

        error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
        assert len(error_records) == 1
        assert error_records[0].message == "containerspec.build.failed"
        assert getattr(error_records[0], "cmd", None) == cause.cmd
        assert getattr(error_records[0], "rc", None) == 1
        assert getattr(error_records[0], "stderr", None) == outer.stderr
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_buildkit_redacts_sensitive_expanded_label_values(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "super-secret-label-token-112233"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).label(
            {"org.opencontainers.image.token": label_secret}, expand=True
        )
        echoed_stderr = (
            f'LABEL org.opencontainers.image.token="{label_secret}"\n'
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=FakeDockerClient(), backend=BuildKitBackend())

        outer = exc_info.value
        assert outer.stderr is not None
        assert "LABEL org.opencontainers.image.token=<redacted>" in outer.stderr
        for text in (outer.stderr, str(outer)):
            assert label_secret not in text
            assert 'LABEL org.opencontainers.image.token="' not in text

    @pytest.mark.asyncio
    async def test_targeted_build_redacts_reachable_stage_secrets_and_build_args(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stage_secret = "reachable-stage-secret-112233"
        build_arg_secret = "targeted-build-arg-secret-445566"

        builder = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_TOKEN": stage_secret})
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            builder, "/out", "/out"
        )
        echoed_stderr = (
            f"ENV STAGE_TOKEN={stage_secret}\nechoed {build_arg_secret}\n"
            "process exited with exit code 1 on linux/amd64"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                build_args={"API_TOKEN": build_arg_secret},
                target_stage="builder",
            )

        outer = exc_info.value
        assert outer.stderr is not None
        assert "ENV STAGE_TOKEN=<redacted>" in outer.stderr
        for text in (outer.stderr, str(outer), " ".join(outer.cmd or [])):
            assert stage_secret not in text
            assert build_arg_secret not in text
        assert_no_secret_in_logs(caplog, (stage_secret, build_arg_secret))

    @pytest.mark.asyncio
    async def test_targeted_build_does_not_redact_unreachable_stage_values(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        stage_secret = "reachable-stage-secret-556677"
        builder = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_TOKEN": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder, "/out", "/out")
            .env({"RUNTIME_TOKEN": "runtime"})
        )
        echoed_stderr = f"ENV STAGE_TOKEN={stage_secret}\nruntime export failed\n".encode()
        proc_fail = make_proc(returncode=1, stderr=echoed_stderr)

        with (
            caplog.at_level(logging.ERROR, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                target_stage="builder",
            )

        outer = exc_info.value
        assert outer.stderr is not None
        assert stage_secret not in outer.stderr
        assert "runtime export failed" in outer.stderr
        assert_no_secret_in_logs(caplog, (stage_secret,))
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "stderr", None) == outer.stderr

    @pytest.mark.asyncio
    async def test_docker_backend_redacts_echoed_secrets_across_worker_thread(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from collections.abc import Iterator

        from docker.errors import BuildError as DockerBuildError

        env_secret = "docker-env-secret-112233"
        arg_secret = "docker-arg-secret-445566"
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"API_KEY": env_secret, "PASSWORD": "redacted"})
            .arg("ARG_KEY", arg_secret)
            .run_commands("exit 9")
        )

        def build_log() -> Iterator[Any]:
            yield {"stream": f"Step 2/4 : ENV API_KEY={env_secret}\n"}
            yield {"stream": "Step 3/4 : ENV PASSWORD=redacted\n"}
            yield {"stream": f"Step 4/4 : ARG ARG_KEY={arg_secret}\n"}
            yield {
                "error": f"command failed with {env_secret}",
                "errorDetail": {"code": 9, "message": f"detail {arg_secret}"},
            }

        client = FakeDockerClient(
            build_error=DockerBuildError(f"build failed leaking {env_secret}", build_log())
        )
        backend = DockerBackend(client=client)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=backend)

        err = exc_info.value
        assert err.returncode == 9
        assert err.stderr is not None
        assert "<redacted>" in err.stderr
        assert "Step 3/4 : ENV PASSWORD=<redacted>" in err.stderr
        assert "<<redacted>>" not in err.stderr
        for secret in (env_secret, arg_secret):
            assert secret not in err.reason
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, (env_secret, arg_secret))

    @pytest.mark.asyncio
    async def test_non_sensitive_short_env_values_preserve_diagnostics_while_redacting_directives(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"TERM": "linux", "PORT": "8000", "APP_ENV": "production"})
            .arg("PYTHON_VERSION", "3.12")
        )
        client = FakeDockerClient()
        stderr_payload = (
            b"ENV TERM=linux\n"
            b"ARG PYTHON_VERSION=3.12\n"
            b"Failed installing util-linux on port 8000 in production for Python 3.12\n"
        )
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert "ENV TERM=<redacted>" in err.stderr
        assert "ENV TERM=linux" not in err.stderr
        assert "ARG PYTHON_VERSION=<redacted>" in err.stderr
        assert "ARG PYTHON_VERSION=3.12" not in err.stderr
        assert "Failed installing util-linux on port 8000 in production for Python 3.12" in (
            err.stderr
        )

    @pytest.mark.asyncio
    async def test_sensitive_keys_and_long_non_sensitive_values_are_redacted_when_echoed_bare(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        api_token = "tok123"
        db_pass = "p@ss"
        long_opaque = "opaque-value-16x"
        stage_long = "stage-opaque-value-99"
        stage_pass = "s3cr"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env({"STAGE_CFG": stage_long, "STAGE_PASS": stage_pass})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .env({"API_TOKEN": api_token, "DB_PASS": db_pass, "CUSTOM_BLOB": long_opaque})
        )
        client = FakeDockerClient()
        stderr_payload = (
            f"run echoed {api_token} {db_pass} {long_opaque} {stage_long} {stage_pass}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert err.stderr.strip() == (
            "run echoed <redacted> <redacted> <redacted> <redacted> <redacted>"
        )
        secrets = (api_token, db_pass, long_opaque, stage_long, stage_pass)
        for secret in secrets:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, secrets)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("directive", ["ENV", "ARG"], ids=["env", "arg"])
    async def test_surrogateescaped_directive_values_are_redacted_in_build_errors(
        self, directive: str
    ) -> None:
        """POSIX surrogateescape values remain buildable and redact across rendered lines and JSON."""
        from containerspec.validation import neutralize_lone_surrogates

        secret = "päss\udcff-token"
        neutralized = neutralize_lone_surrogates(secret)
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        spec = (
            base.env({"PASSWORD": secret}) if directive == "ENV" else base.arg("PASSWORD", secret)
        )
        dockerfile_lines = spec.to_dockerfile().splitlines()
        comment_prefix = "# env(" if directive == "ENV" else "# arg("
        rendered_comment = next(
            line for line in dockerfile_lines if line.startswith(comment_prefix)
        )
        rendered_directive = next(
            line for line in dockerfile_lines if line.startswith(f"{directive} PASSWORD=")
        )
        canonical = spec._canonical_json(client=None)

        client = FakeDockerClient()
        raw_stderr = (
            f"{directive} PASSWORD={secret}\n".encode("utf-8", errors="surrogateescape")
            + f"{rendered_directive}\n{rendered_comment}\n{canonical}\n".encode()
        )
        proc_fail = make_proc(returncode=1, stderr=raw_stderr)

        with (
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        lines = err.stderr.splitlines()
        assert lines[0] == f"{directive} PASSWORD=<redacted>"
        assert lines[1] == f"{directive} PASSWORD=<redacted>"
        if directive == "ARG":
            assert lines[2] == '# arg("PASSWORD", "<redacted>")'
            assert '"default": "<redacted>"' in lines[3]
        else:
            assert '"PASSWORD": "<redacted>"' in lines[2]
            assert '"PASSWORD": "<redacted>"' in lines[3]

        for forbidden in (
            secret,
            neutralized,
            json.dumps(secret)[1:-1],
            json.dumps(neutralized)[1:-1],
        ):
            assert forbidden not in err.stderr
            assert forbidden not in str(err)

    @pytest.mark.asyncio
    async def test_short_bare_values_are_redacted_for_compound_credential_keys(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """A credential marker anywhere in the key scrubs its short bare value too."""
        short_secrets = {
            "PGPASSWORD": "pgp1",
            "PGPASSFILE": "pgp2",
            "SSL_CERTIFICATE": "crt1",
            "CREDS": "crd1",
            "PASSWORDS": "pwd1",
            "KEYSTORE": "str1",
            "SECRETS": "sec1",
            "HF_TOKEN": "tok1",
            "API_KEY": "apk1",
            "HTTP_AUTHORIZATION": "ath1",
            "DATABASE_DSN": "dsn1",
            "SESSION_COOKIE": "cok1",
            "PRIVATE_PEM": "pem1",
            "MYCREDENTIALS": "crd2",
            "TOKENIZER_PARALLELISM": "para42",
        }
        # No marker here, and every value is under the length always-redacted floor.
        benign = {"APP_ENV": "prod", "WORKERS": "wrk4", "LOG_LEVEL": "dbug"}
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {**short_secrets, **benign}
        )
        client = FakeDockerClient()
        echoed = " ".join([*short_secrets.values(), *benign.values()])
        proc_fail = make_proc(
            returncode=1,
            stderr=(f"ENV HF_TOKEN={short_secrets['HF_TOKEN']}\nenv echoed {echoed}\n").encode(),
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        expected_echo = " ".join(["<redacted>"] * len(short_secrets) + list(benign.values()))
        assert err.stderr == f"ENV HF_TOKEN=<redacted>\nenv echoed {expected_echo}\n"
        for secret in short_secrets.values():
            assert secret not in err.stderr
            assert secret not in err.reason
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, short_secrets.values())

    @pytest.mark.asyncio
    async def test_non_sensitive_long_oci_labels_and_authors_are_not_redacted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Standard OCI labels (long SHAs, URLs, authors) must survive build failure logs."""
        version_val = "sha-0123456789abcdef"
        revision_val = "0123456789abcdef0123456789abcdef01234567"
        source_url = "https://github.com/example/containerspec"
        authors_val = "Ada Lovelace <ada@example.com>"
        upper_authors_val = "Grace Hopper <grace@example.com>"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).label(
            {
                "org.opencontainers.image.version": version_val,
                "org.opencontainers.image.revision": revision_val,
                "org.opencontainers.image.source": source_url,
                "org.opencontainers.image.authors": authors_val,
                "ORG.OPENCONTAINERS.IMAGE.AUTHORS": upper_authors_val,
            }
        )
        client = FakeDockerClient()
        stderr_payload = (
            f'LABEL org.opencontainers.image.version="{version_val}"\n'
            f'LABEL org.opencontainers.image.authors="{authors_val}"\n'
            f"failed building {version_val} rev {revision_val} from {source_url} "
            f"by {authors_val} and {upper_authors_val}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == stderr_payload.decode()
        (failed_log,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed_log, "stderr", None) == stderr_payload.decode()

    @pytest.mark.asyncio
    async def test_sensitive_label_keys_redact_directive_and_bare_values_above_length_floor(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Sensitive label keys redact directives; bare values redact only when len >= 4."""
        token_val = "super-secret-value"
        escaped_token = "tok$1234"
        short_token = "abc"
        stage_secret = "stage-label-secret-99"

        builder_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .label({"com.example.stage_secret": stage_secret})
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder_stage, "/out", "/out")
            .label(
                {
                    "com.example.api_token": token_val,
                    "com.example.escaped_token": escaped_token,
                    "com.example.short_key": short_token,
                    "com.example.empty_token": "",
                }
            )
        )
        client = FakeDockerClient()
        stderr_payload = (
            f'LABEL com.example.api_token="{token_val}"\n'
            f'LABEL com.example.escaped_token="tok\\$1234"\n'
            f'LABEL com.example.short_key="{short_token}"\n'
            f"echoed {token_val} {escaped_token} tok\\$1234 {stage_secret} keep-{short_token}-here\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert err.stderr == (
            "LABEL com.example.api_token=<redacted>\n"
            "LABEL com.example.escaped_token=<redacted>\n"
            "LABEL com.example.short_key=<redacted>\n"
            "echoed <redacted> <redacted> <redacted> <redacted> keep-abc-here\n"
        )
        forbidden = (token_val, escaped_token, "tok\\$1234", stage_secret)
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_json_comment_lines_redact_unicode_and_short_sensitive_values(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Rendered ``# label(...)`` and ``# env(...)`` JSON comments scrub unicode and short secrets."""
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .label(
                {
                    "com.example.api_token": "café-label-secret",
                    "com.example.short_key": "ab",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "org.opencontainers.image.version": "1.2.3",
                }
            )
            .env(
                {
                    "API_TOKEN": "café-env-secret",
                    "DB_KEY": "xy",
                    "CUSTOM_BLOB": "café-long-opaque-blob-16",
                    "PORT": "8000",
                }
            )
            .arg("BUILD_TOKEN", "café-arg-secret")
        )
        rendered_comments = [
            line
            for line in spec.to_dockerfile().splitlines()
            if line.startswith(("# label(", "# env(", "# arg("))
        ]
        assert len(rendered_comments) == 3

        client = FakeDockerClient()
        stderr_payload = ("\n".join(rendered_comments) + "\n").encode("utf-8")
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert '"com.example.api_token": "<redacted>"' in err.stderr
        assert '"com.example.short_key": "<redacted>"' in err.stderr
        assert '"org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>"' in err.stderr
        assert '"org.opencontainers.image.version": "1.2.3"' in err.stderr
        assert '"API_TOKEN": "<redacted>"' in err.stderr
        assert '"DB_KEY": "<redacted>"' in err.stderr
        assert '"CUSTOM_BLOB": "<redacted>"' in err.stderr
        assert '"PORT": "8000"' in err.stderr
        assert '# arg("BUILD_TOKEN", "<redacted>")' in err.stderr

        forbidden = (
            "café-label-secret",
            r"caf\u00e9-label-secret",
            "café-env-secret",
            r"caf\u00e9-env-secret",
            "café-long-opaque-blob-16",
            r"caf\u00e9-long-opaque-blob-16",
            "café-arg-secret",
            r"caf\u00e9-arg-secret",
            '"com.example.short_key": "ab"',
            '"DB_KEY": "xy"',
        )
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_rendered_directives_and_comments_match_output_redaction(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Rendered ``ENV``, ``ARG``, and ``LABEL`` directives and comments stay aligned with redaction."""
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .env(
                {
                    "API_TOKEN": 'env$tok "quoted" space',
                    "DB_KEY": "xy",
                    "PORT": "8000",
                }
            )
            .env({"EXPANDED_SECRET": "prefix $HOME suffix"}, expand=True)
            .arg("BUILD_TOKEN", "arg$tok 'quoted'")
            .arg("SHORT_PWD", "ab")
            .arg("EXPANDED_TOKEN", "$BASE/secret", expand=True)
            .label(
                {
                    "com.example.api_token": 'lbl$tok "quoted"',
                    "com.example.short_key": "z1",
                    "org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>",
                    "org.opencontainers.image.version": "1.2.3",
                }
            )
        )
        rendered_lines = [
            line
            for line in spec.to_dockerfile().splitlines()
            if line.startswith(("ENV ", "ARG ", "LABEL ", "# env(", "# arg(", "# label("))
        ]
        assert len(rendered_lines) == 17

        client = FakeDockerClient()
        stderr_payload = ("\n".join(rendered_lines) + "\n").encode("utf-8")
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=client, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        out_lines = err.stderr.splitlines()
        assert "ENV API_TOKEN=<redacted>" in out_lines
        assert "ENV DB_KEY=<redacted>" in out_lines
        assert "ENV PORT=<redacted>" in out_lines
        assert "ENV EXPANDED_SECRET=<redacted>" in out_lines
        assert "ARG BUILD_TOKEN=<redacted>" in out_lines
        assert "ARG SHORT_PWD=<redacted>" in out_lines
        assert "ARG EXPANDED_TOKEN=<redacted>" in out_lines
        assert "LABEL com.example.api_token=<redacted>" in out_lines
        assert "LABEL com.example.short_key=<redacted>" in out_lines
        assert (
            'LABEL org.opencontainers.image.authors="Ada Lovelace <ada@example.com>"' in out_lines
        )
        assert 'LABEL org.opencontainers.image.version="1.2.3"' in out_lines
        assert '# arg("BUILD_TOKEN", "<redacted>")' in out_lines
        assert '# arg("SHORT_PWD", "<redacted>")' in out_lines
        assert '# arg("EXPANDED_TOKEN", "<redacted>")' in out_lines
        assert '"API_TOKEN": "<redacted>"' in err.stderr
        assert '"DB_KEY": "<redacted>"' in err.stderr
        assert '"EXPANDED_SECRET": "<redacted>"' in err.stderr
        assert '"com.example.api_token": "<redacted>"' in err.stderr
        assert '"com.example.short_key": "<redacted>"' in err.stderr
        assert '"org.opencontainers.image.authors": "Ada Lovelace <ada@example.com>"' in err.stderr
        assert '"org.opencontainers.image.version": "1.2.3"' in err.stderr

        forbidden = (
            'env$tok "quoted" space',
            r"env\$tok",
            "prefix $HOME suffix",
            "arg$tok 'quoted'",
            r"arg\$tok",
            "$BASE/secret",
            'lbl$tok "quoted"',
            r"lbl\$tok",
        )
        for secret in forbidden:
            assert secret not in err.stderr
            assert secret not in str(err)
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_build_args_are_redacted_from_stderr_and_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sensitive_value = "build-arg-secret-value-1234"
        short_value = "abc"
        short_secret = "x!"
        unicode_secret = "é"
        html_secret = "<>&"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--build-arg TOKEN={sensitive_value}\n"
            f"--build-arg=TOKEN={sensitive_value}\n"
            f"ARG SHORT={short_value}\n"
            f"SHORT={short_value}\n"
            f'{{"TOKEN": "{sensitive_value}"}}\n'
            f'{{"API_KEY": "{short_secret}"}}\n'
            f'{{"API_KEY":"{short_secret}"}}\n'
            f'{{"SHORT": "{short_value}"}}\n'
            f'{{"UNICODE_KEY": "{unicode_secret}"}}\n'
            '{"HTML_KEY":"\\u003c\\u003e\\u0026"}\n'
            f"RUN echo {sensitive_value}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                build_args={
                    "TOKEN": sensitive_value,
                    "SHORT": short_value,
                    "API_KEY": short_secret,
                    "UNICODE_KEY": unicode_secret,
                    "HTML_KEY": html_secret,
                },
            )

        err = exc_info.value
        assert err.stderr == (
            "--build-arg TOKEN=<redacted>\n"
            "--build-arg=TOKEN=<redacted>\n"
            "ARG SHORT=<redacted>\n"
            "SHORT=<redacted>\n"
            '{"TOKEN": "<redacted>"}\n'
            '{"API_KEY": "<redacted>"}\n'
            '{"API_KEY":"<redacted>"}\n'
            '{"SHORT": "<redacted>"}\n'
            '{"UNICODE_KEY": "<redacted>"}\n'
            '{"HTML_KEY":"<redacted>"}\n'
            "RUN echo <redacted>\n"
        )
        for text in (err.stderr, str(err)):
            assert sensitive_value not in text
            assert short_secret not in text
            assert unicode_secret not in text
        assert_no_secret_in_logs(
            caplog,
            (sensitive_value, short_secret, unicode_secret, html_secret, r"\u003c\u003e\u0026"),
        )

    @pytest.mark.asyncio
    async def test_sensitive_runtime_labels_are_redacted_while_benign_labels_survive(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "runtime-label-secret"
        target = DockerTarget(
            "myapp",
            labels={"com.example.api_token": label_secret, "com.example.ci": "42"},
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--label com.example.api_token={label_secret}\n"
            f"--label com.example.ci=42\n"
            f'{{"com.example.api_token": "{label_secret}"}}\n'
            f"echoed {label_secret}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, client=FakeDockerClient(), backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == (
            "--label com.example.api_token=<redacted>\n"
            "--label com.example.ci=42\n"
            '{"com.example.api_token": "<redacted>"}\n'
            "echoed <redacted>\n"
        )
        assert_no_secret_in_logs(caplog, (label_secret,))

    @pytest.mark.asyncio
    async def test_sensitive_runtime_labels_stay_redacted_when_the_spec_label_is_detached(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "detached-label-secret"
        target = DockerTarget(
            "myapp",
            labels={"com.example.api_token": label_secret, "com.example.ci": "42"},
            attach_spec_label=False,
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--label com.example.api_token={label_secret}\n"
            f"--label com.example.ci=42\n"
            f"echoed {label_secret}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, client=FakeDockerClient(), backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == (
            "--label com.example.api_token=<redacted>\n"
            "--label com.example.ci=42\n"
            "echoed <redacted>\n"
        )
        assert_no_secret_in_logs(caplog, (label_secret,))

    @pytest.mark.parametrize("cached", [False, True], ids=["fresh-export", "cache-hit"])
    @pytest.mark.asyncio
    async def test_extra_tag_log_fields_redact_sensitive_aliases(
        self, caplog: pytest.LogCaptureFixture, cached: bool
    ) -> None:
        alias_secret = "ci-alias-token-778899"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"CI_TOKEN": alias_secret}
        )
        if cached:
            client = docker_cache_hit_client(spec, name="myapp")
            backend = FakeBackend()
        else:
            client = FakeDockerClient()

            async def record_export(**call: object) -> None:
                record_local_image(client, call, image_id="sha256:fresh")

            backend = FakeBackend(on_export=record_export)

        with caplog.at_level(logging.INFO, logger="containerspec"):
            await spec.build(
                DockerTarget("myapp", extra_tags=(alias_secret,)),
                client=client,
                backend=backend,
            )

        event_name = "containerspec.build.cache_hit" if cached else "containerspec.build.complete"
        (event,) = log_records(caplog, event_name)
        assert getattr(event, "extra_tags", None) == ["myapp:<redacted>"]
        assert_no_secret_in_logs(caplog, (alias_secret,))

    @pytest.mark.asyncio
    async def test_explicit_docker_tag_is_redacted_from_classic_backend_and_digest_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        tag_secret = "ci-tag-token-778899"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"CI_TOKEN": tag_secret}
        )
        client = FakeDockerClient(get_error=RuntimeError("image unavailable"))

        with caplog.at_level(logging.INFO, logger="containerspec"):
            result = await spec.build(
                DockerTarget("myapp", tag=tag_secret),
                client=client,
                backend=DockerBackend(client=client),
            )

        assert result.tag == f"myapp:{tag_secret}"
        for event_name in (
            "containerspec.docker.build",
            "containerspec.docker.complete",
            "containerspec.docker.digest_unavailable",
        ):
            (event,) = log_records(caplog, event_name)
            assert getattr(event, "tag", None) == "myapp:<redacted>"
        assert_no_secret_in_logs(caplog, (tag_secret,))

    @pytest.mark.asyncio
    async def test_sensitive_registry_target_labels_and_tag_are_redacted(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        label_secret = "registry-label-secret"
        target = RegistryTarget(
            "registry.example.com/app",
            tag=label_secret,
            labels={"com.example.api_token": label_secret, "com.example.ci": "42"},
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--label com.example.api_token={label_secret}\n--label com.example.ci=42\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr == (
            "--label com.example.api_token=<redacted>\n--label com.example.ci=42\n"
        )
        assert_no_secret_in_logs(caplog, (label_secret,))
        (backend_failure,) = log_records(caplog, "containerspec.buildx.dockerfile_failed")
        assert label_secret not in str(getattr(backend_failure, "tag", ""))

    @pytest.mark.asyncio
    async def test_sensitive_registry_extra_tags_are_redacted_from_buildx_and_failure_logs(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        alias_secret = "registry-alias-token-445566"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"API_TOKEN": alias_secret}
        )
        target = RegistryTarget(
            "registry.example.com/app", tag="v1", extra_tags=(alias_secret, "latest")
        )
        proc_fail = make_proc(returncode=1, stderr=f"push failed for {alias_secret}\n".encode())

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, backend=BuildKitBackend())

        cmd = exc_info.value.cmd
        assert cmd is not None
        output = cmd[cmd.index("--output") + 1]
        # The alias is a known secret through the spec's ENV, so the multi-name
        # record keeps its whole-field CSV quoting and masks it while retaining
        # the references around it.
        assert output == (
            'type=image,"name=registry.example.com/app:v1,registry.example.com/app:<redacted>,'
            'registry.example.com/app:latest",push=true'
        )
        (failure,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failure, "extra_tags", None) == [
            "registry.example.com/app:<redacted>",
            "registry.example.com/app:latest",
        ]
        assert_no_secret_in_logs(caplog, (alias_secret,))

    @pytest.mark.asyncio
    async def test_registry_extra_tags_that_are_not_known_secrets_stay_readable(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        target = RegistryTarget(
            "registry.example.com/app", tag="v1", extra_tags=("release-candidate", "latest")
        )
        proc_fail = make_proc(returncode=1, stderr=b"push failed\n")
        expected_output = (
            'type=image,"name=registry.example.com/app:v1,'
            'registry.example.com/app:release-candidate,registry.example.com/app:latest",push=true'
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(target, backend=BuildKitBackend())

        cmd = exc_info.value.cmd
        assert cmd is not None
        # Published aliases are the audit trail of which references a push
        # updated, so only values the build already treats as sensitive are
        # masked; a tag it has no other reason to mask stays readable.
        assert expected_output in cmd
        (failure,) = log_records(caplog, "containerspec.build.failed")
        logged_cmd = getattr(failure, "cmd", None)
        assert logged_cmd is not None
        assert expected_output in logged_cmd
        assert getattr(failure, "extra_tags", None) == [
            "registry.example.com/app:release-candidate",
            "registry.example.com/app:latest",
        ]

    @pytest.mark.asyncio
    async def test_sensitive_registry_extra_tags_are_redacted_from_pushed_and_complete_events(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        alias_secret = "registry-alias-token-778899"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"API_TOKEN": alias_secret}
        )
        target = RegistryTarget("registry.example.com/app", tag="v1", extra_tags=(alias_secret,))

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            patch(
                "containerspec.targets._read_pushed_image_metadata",
                return_value=_PushedImageMetadata(digest=_sha256_digest("ab")),
            ),
        ):
            await spec.build(target, backend=FakeBackend())

        for event_name in ("containerspec.build.pushed", "containerspec.build.complete"):
            (event,) = log_records(caplog, event_name)
            assert getattr(event, "extra_tags", None) == ["registry.example.com/app:<redacted>"]
        assert_no_secret_in_logs(caplog, (alias_secret,))

    @pytest.mark.asyncio
    async def test_sensitive_registry_extra_tags_are_redacted_from_failed_and_cancelled_events(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        alias_secret = "registry-alias-token-991122"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).env(
            {"API_TOKEN": alias_secret}
        )
        target = RegistryTarget(
            "registry.example.com/app", tag="v1", extra_tags=(alias_secret, "latest")
        )
        expected = [
            "registry.example.com/app:<redacted>",
            "registry.example.com/app:latest",
        ]

        with (
            caplog.at_level(logging.INFO, logger="containerspec"),
            pytest.raises(BuildError, match="custom export failure"),
        ):
            await spec.build(
                target, backend=FakeBackend(error=RuntimeError("custom export failure"))
            )

        (failed,) = log_records(caplog, "containerspec.build.failed")
        assert getattr(failed, "extra_tags", None) == expected
        assert_no_secret_in_logs(caplog, (alias_secret,))

        caplog.clear()
        entered = asyncio.Event()

        async def wait_until_cancelled(**_call: object) -> None:
            entered.set()
            await asyncio.Event().wait()

        with caplog.at_level(logging.INFO, logger="containerspec"):
            task = asyncio.create_task(
                spec.build(target, backend=FakeBackend(on_export=wait_until_cancelled))
            )
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        (cancelled,) = log_records(caplog, "containerspec.build.cancelled")
        assert getattr(cancelled, "extra_tags", None) == expected
        assert_no_secret_in_logs(caplog, (alias_secret,))

    @pytest.mark.parametrize(
        ("cache_from", "cache_secret", "masked_entry"),
        [
            pytest.param(
                "type=s3,region=us-east-1,secret_access_key=cache-access-secret-value",
                "cache-access-secret-value",
                "type=s3,region=us-east-1,secret_access_key=<redacted>",
                id="bare-field",
            ),
            pytest.param(
                'type=s3,region=us-east-1,"password=cache,secret-value"',
                "cache,secret-value",
                "type=s3,region=us-east-1,password=<redacted>",
                id="quoted-csv-field",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_sensitive_external_cache_values_are_redacted_from_stderr(
        self,
        caplog: pytest.LogCaptureFixture,
        cache_from: str,
        cache_secret: str,
        masked_entry: str,
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = f"--cache-from {cache_from}\nechoed {cache_secret}\n".encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
            )

        err = exc_info.value
        assert err.stderr == f"--cache-from {masked_entry}\nechoed <redacted>\n"
        assert_no_secret_in_logs(caplog, (cache_secret,))

    @pytest.mark.asyncio
    async def test_cache_entry_redaction_also_scrubs_retained_fields(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        url_secret = "cache-url-secret-123"
        cache_from = f'type=gha,"url=https://{url_secret}.example",token=s3cr3t'
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        proc_fail = make_proc(
            returncode=1,
            stderr=f"--cache-from {cache_from}\n".encode(),
        )

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
                build_args={"CACHE_URL": url_secret},
            )

        err = exc_info.value
        assert err.stderr == (
            "--cache-from type=gha,url=https://<redacted>.example,token=<redacted>\n"
        )
        assert_no_secret_in_logs(caplog, (url_secret, "s3cr3t"))

    @pytest.mark.asyncio
    async def test_azblob_sas_url_cache_credentials_are_redacted_across_argv_stderr_json_and_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        sas_sig_encoded = "SAS%2BSECRET%2F123"
        sas_sig_decoded = "SAS+SECRET/123"
        account_url = f"https://acct.blob.core.windows.net/?sv=2022&sig={sas_sig_encoded}"
        cache_from = f"type=azblob,mode=max,account_url={account_url}"
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"--cache-from {cache_from}\n"
            f"POST {account_url} failed\n"
            f'{{"account_url": "{account_url}"}}\n'
            f'{{"account_url":"https://acct.blob.core.windows.net/?sv=2022\\u0026sig={sas_sig_encoded}"}}\n'
            f"decoded signature {sas_sig_decoded} and raw {sas_sig_encoded}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=(cache_from,)),
            )

        err = exc_info.value
        expected_masked_url = "https://acct.blob.core.windows.net/?<redacted>"
        assert err.cmd is not None
        assert err.stderr is not None
        assert f"type=azblob,mode=max,account_url={expected_masked_url}" in err.cmd
        assert err.stderr == (
            f"--cache-from type=azblob,mode=max,account_url={expected_masked_url}\n"
            f"POST {expected_masked_url} failed\n"
            '{"account_url": "<redacted>"}\n'
            '{"account_url":"<redacted>"}\n'
            "decoded signature <redacted> and raw <redacted>\n"
        )
        forbidden = (sas_sig_encoded, sas_sig_decoded, f"sig={sas_sig_encoded}")
        for text in (err.stderr, str(err), " ".join(err.cmd)):
            for secret in forbidden:
                assert secret not in text
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.asyncio
    async def test_url_userinfo_fragment_and_malformed_cache_urls_are_redacted_in_build_errors(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        s3_url = "https://cacheuser:s3cr3tpass@s3.example.com:9000/bucket#fragtoken99"
        malformed_url = "https://[::1/bad-host-secret"
        benign_url = "https://acct.blob.core.windows.net/cache"
        cache_from = (
            f"type=s3,endpoint_url={s3_url}",
            f"type=azblob,account_url={malformed_url}",
            f"type=azblob,account_url={benign_url}",
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        stderr_payload = (
            f"connecting to {s3_url} as cacheuser with s3cr3tpass and fragtoken99\n"
            f"bad url {malformed_url}\n"
            f"ok url {benign_url}\n"
        ).encode()
        proc_fail = make_proc(returncode=1, stderr=stderr_payload)

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(cache_from=cache_from),
            )

        err = exc_info.value
        assert err.cmd is not None
        assert err.stderr is not None
        assert "type=s3,endpoint_url=https://<redacted>@s3.example.com:9000/bucket#<redacted>" in (
            err.cmd
        )
        assert "type=azblob,account_url=<redacted>" in err.cmd
        assert f"type=azblob,account_url={benign_url}" in err.cmd
        assert err.stderr == (
            "connecting to https://<redacted>@s3.example.com:9000/bucket#<redacted> "
            "as <redacted> with <redacted> and <redacted>\n"
            "bad url <redacted>\n"
            f"ok url {benign_url}\n"
        )
        forbidden = ("cacheuser", "s3cr3tpass", "fragtoken99", malformed_url)
        for text in (err.stderr, str(err), " ".join(err.cmd)):
            for secret in forbidden:
                assert secret not in text
        assert_no_secret_in_logs(caplog, forbidden)

    @pytest.mark.parametrize(
        ("backend", "flag"),
        [
            pytest.param(
                BuildKitBackend(provenance=_ATTESTATION_VALUE), "--provenance", id="provenance"
            ),
            pytest.param(BuildKitBackend(sbom=_ATTESTATION_VALUE), "--sbom", id="sbom"),
        ],
    )
    @pytest.mark.asyncio
    async def test_attestation_string_credentials_are_redacted_from_stderr_and_logs(
        self, caplog: pytest.LogCaptureFixture, backend: BuildKitBackend, flag: str
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        proc_fail = make_proc(returncode=1, stderr=f"{flag} {_ATTESTATION_VALUE}\n".encode())

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(RegistryTarget("registry.example.com/team/myapp"), backend=backend)

        err = exc_info.value
        cmd = err.cmd
        stderr = err.stderr
        assert cmd is not None
        assert stderr is not None
        assert f"{flag}={_MASKED_ATTESTATION_VALUE}" in cmd
        assert stderr == f"{flag} {_MASKED_ATTESTATION_VALUE}\n"
        forbidden = ("builderuser", "builderpass", "attestation-secret")
        for text in (stderr, str(err), " ".join(cmd)):
            for secret in forbidden:
                assert secret not in text
        assert_no_secret_in_logs(caplog, forbidden)

    def test_collect_output_redactions_fails_closed_on_malformed_cache_spec(self) -> None:
        from containerspec import _build
        from containerspec._process import bind_output_redaction, redact_text

        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)
        malformed = 'type=azblob,"account_url=https://acct/?sig=unclosed-secret'

        rules = _build.collect_output_redactions(spec, buildx_csv_values=(malformed,))
        with bind_output_redaction(rules):
            redacted = redact_text(f"--cache-from {malformed}")

        assert redacted == "--cache-from <redacted>"
        assert "unclosed-secret" not in redacted

    def test_collect_output_redactions_masks_global_arg_defaults_without_a_fake_comment(
        self,
    ) -> None:
        from containerspec import _build
        from containerspec._process import bind_output_redaction, redact_text

        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("GLOBAL_TOKEN", "global-secret-value")
            .arg("STAGE_TOKEN", "stage-secret-value")
        )
        rendered = spec.to_dockerfile()
        rules = _build.collect_output_redactions(spec)

        assert '# arg("GLOBAL_TOKEN", ' not in rendered
        assert '# arg("GLOBAL_TOKEN", "global-secret-value")' not in rules
        with bind_output_redaction(rules):
            redacted = redact_text(rendered)

        assert "ARG GLOBAL_TOKEN=<redacted>" in redacted
        assert '# arg("STAGE_TOKEN", "<redacted>")' in redacted
        assert "global-secret-value" not in redacted
        assert "stage-secret-value" not in redacted

    def test_collect_output_redactions_covers_a_global_arg_declared_on_a_stage(self) -> None:
        from containerspec import _build
        from containerspec._process import bind_output_redaction, redact_text

        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("TOOL_TOKEN", "stage-global-secret")
            .with_stage("tools")
        )
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
            tools, "/bin/tool", "/usr/local/bin/tool"
        )

        rules = _build.collect_output_redactions(spec)
        with bind_output_redaction(rules):
            redacted = redact_text("ARG TOOL_TOKEN=stage-global-secret\n")

        assert redacted == "ARG TOOL_TOKEN=<redacted>\n"

    @pytest.mark.asyncio
    async def test_buildkit_redacts_a_global_arg_default_from_failure_output(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "global-build-arg-secret"
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("REGISTRY_TOKEN", secret)
            .run_commands("echo hi")
        )
        proc_fail = make_proc(returncode=1, stderr=f"ARG REGISTRY_TOKEN={secret}\n".encode())

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build("myapp", client=FakeDockerClient(), backend=BuildKitBackend())

        err = exc_info.value
        assert err.stderr is not None
        assert "ARG REGISTRY_TOKEN=<redacted>" in err.stderr
        for text in (err.stderr, str(err)):
            assert secret not in text
        assert_no_secret_in_logs(caplog, (secret,))

    @pytest.mark.asyncio
    async def test_targeted_build_redacts_a_global_default_from_an_unselected_stage(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret = "unselected-global-secret"
        sibling = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("SIBLING_TOKEN", secret)
            .with_stage("sibling")
        )
        builder = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("builder")
        spec = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(sibling, "/sibling", "/sibling")
            .copy_from_stage(builder, "/out", "/out")
        )
        proc_fail = make_proc(returncode=1, stderr=f"ARG SIBLING_TOKEN={secret}\n".encode())

        with (
            caplog.at_level(logging.DEBUG, logger="containerspec"),
            patch("asyncio.create_subprocess_exec", return_value=proc_fail),
            pytest.raises(BuildError) as exc_info,
        ):
            await spec.build(
                "myapp",
                client=FakeDockerClient(),
                backend=BuildKitBackend(),
                target_stage="builder",
            )

        err = exc_info.value
        assert err.stderr is not None
        assert "ARG SIBLING_TOKEN=<redacted>" in err.stderr
        for text in (err.stderr, str(err), " ".join(err.cmd or [])):
            assert secret not in text
        assert_no_secret_in_logs(caplog, (secret,))

    def test_handle_redacts_projected_sibling_global_while_reusing_it_does_not_inherit_it(
        self,
    ) -> None:
        from containerspec import DockerfileSpec, _build
        from containerspec._process import bind_output_redaction, redact_text

        secret = "sibling-handle-secret-value"
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = ImageSpec.from_stage(base).run_commands("echo api").with_stage("api")
        worker = (
            ImageSpec.from_stage(base)
            .global_arg("WORKER_TOKEN", secret)
            .run_commands("echo worker")
            .with_stage("worker")
        )
        df1 = DockerfileSpec.from_stages(api, worker)

        handle_rules = _build.collect_output_redactions(df1.stage("api").spec)
        with bind_output_redaction(handle_rules):
            redacted_handle = redact_text(f"ARG WORKER_TOKEN={secret}\n")

        assert redacted_handle == "ARG WORKER_TOKEN=<redacted>\n"
        assert secret not in redacted_handle

        reused_root = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            df1.stage("api"), "/out", "/out"
        )
        reused_rules = _build.collect_output_redactions(reused_root)
        assert secret not in reused_rules
        assert f"ARG WORKER_TOKEN={secret}" not in reused_rules
