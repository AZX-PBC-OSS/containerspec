"""Scenario tests that do not require Docker.

Covers hash stability, pure Dockerfile generation, and the post-0.2.0 feature
slices (custom ``uv`` pinning, host-path-independent ``copy()`` hashing,
``load_dockerignore()``, and ``tors``-backed output redaction) composed through
``ImageSpec``'s public entry points. Runs in default CI without
CONTAINERSPEC_E2E=1 and without a Docker daemon.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from docker.errors import ImageNotFound

from containerspec import (
    BuildError,
    BuildKitBackend,
    ImageSpec,
    load_dockerignore,
)
from tests.conftest import make_proc, staged_relative_files


class TestHashStability:
    def test_reordered_packages_same_hash(self) -> None:
        """apt_install order doesn't change the hash."""
        a = ImageSpec.from_registry("base", pin_digest=False).apt_install("git", "curl", "jq")
        b = ImageSpec.from_registry("base", pin_digest=False).apt_install("jq", "git", "curl")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_different_package_managers_different_hash(self) -> None:
        """apt_install vs apk_install vs dnf_install produce different hashes."""
        apt = ImageSpec.from_registry("base", pin_digest=False).apt_install("git")
        apk = ImageSpec.from_registry("base", pin_digest=False).apk_install("git")
        dnf = ImageSpec.from_registry("base", pin_digest=False).dnf_install("git")
        assert apt.content_hash(client=None) != apk.content_hash(client=None)
        assert apt.content_hash(client=None) != dnf.content_hash(client=None)
        assert apk.content_hash(client=None) != dnf.content_hash(client=None)


class TestPureDockerfileGeneration:
    def test_dockerfile_no_docker_needed(self, tmp_path) -> None:
        """to_dockerfile() works without Docker installed."""
        app_py = tmp_path / "app.py"
        app_py.write_text("print('hello')")
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .apt_install("git", "curl")
            .uv_pip_install("httpx", "rich")
            .pip_install("requests")
            .env({"ENV1": "val1", "ENV2": "val2"})
            .workdir("/app")
            .run_commands("echo hello", "echo world")
            .user(uid=1000, gid=1000, name="dev")
            .chown("/app")
            .expose(8000, 8080)
            .cmd(["python", "main.py"])
            .volume("/data", "/cache")
            .copy(str(app_py), "/app/app.py")
            .entrypoint(["python"])
        )
        df = spec.to_dockerfile()
        assert "# syntax=docker/dockerfile:1.7" in df
        assert "FROM python:3.12-slim" in df
        assert "ENV VIRTUAL_ENV=/opt/venv" in df
        # Install renderers use exec form (JSON arrays), so the command tokens
        # appear as JSON-quoted strings rather than space-separated shell words.
        assert '"apt-get", "install"' in df
        assert '"uv", "pip", "install"' in df
        assert '"pip", "install"' in df
        assert "WORKDIR /app" in df
        assert "USER root" in df
        assert "USER 1000:1000" in df
        assert "EXPOSE 8000 8080" in df
        assert "CMD [" in df
        assert "VOLUME [" in df
        assert f"COPY {app_py} /app/app.py" in df
        assert "ENTRYPOINT [" in df
        h = spec.content_hash(client=None)
        assert len(h) == 64
        tag = spec.tag("myimage", client=None)
        assert tag.startswith("myimage:sha-")


class TestComposedFeatureSlices:
    """Custom uv pinning, host-path-independent copy() hashing,
    load_dockerignore(), and output redaction compose through one spec."""

    _UV_DIGEST = "sha256:" + "ab" * 32
    _TOKEN = "hf-secret-token-value"  # noqa: S105

    @staticmethod
    def _write_project(run: Path) -> Path:
        """A project tree whose .dockerignore excludes markdown and logs."""
        app = run / "app"
        (app / "sub").mkdir(parents=True)
        (app / "main.py").write_text("print('hi')\n")
        (app / "sub" / "mod.py").write_text("x = 1\n")
        (app / "README.md").write_text("root readme\n")
        (app / "sub" / "NOTES.md").write_text("nested notes\n")
        (app / "debug.log").write_text("log\n")
        (app / ".dockerignore").write_text("# generated docs\n*.md\ndebug.log\n")
        return app

    def _spec(self, app: Path) -> ImageSpec:
        return (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12", uv_version="0.14.0", uv_digest=self._UV_DIGEST)
            .env({"HF_TOKEN": self._TOKEN, "TOKENIZER_PARALLELISM": "false"})
            .copy(str(app), "/app", ignore=load_dockerignore(app / ".dockerignore"))
            .entrypoint([])
        )

    def test_explicit_uv_digest_renders_pinned_without_digest_resolution(
        self, tmp_path: Path
    ) -> None:
        """pin_digest=False stays offline; the explicit uv_digest still pins the image."""
        spec = self._spec(self._write_project(tmp_path / "run-1"))

        df = spec.to_dockerfile()
        assert f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{self._UV_DIGEST} /uv /uvx /bin/" in df
        assert len(spec.content_hash(client=None)) == 64

    def test_relocated_project_shares_hash_tag_and_staged_context(self, tmp_path: Path) -> None:
        """Identical trees in different scratch dirs are one cache key, staged alike."""
        spec_1 = self._spec(self._write_project(tmp_path / "run-1"))
        spec_2 = self._spec(self._write_project(tmp_path / "run-2"))

        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)
        assert staged_relative_files(spec_1) == staged_relative_files(spec_2)

    def test_staged_context_applies_dockerignore_and_reverifies_sources(
        self, tmp_path: Path
    ) -> None:
        """load_dockerignore() rules prune staging, and mutated sources fail re-verification.

        Docker's slash-free ``*.md`` matches the root only, so the nested
        ``sub/NOTES.md`` still ships while ``README.md`` and ``debug.log``
        (``*.md`` / ``debug.log``, root-anchored) are pruned.
        """
        app = self._write_project(tmp_path / "run-1")
        spec = self._spec(app)

        staged = staged_relative_files(spec)
        assert staged == {
            "app/.dockerignore",
            "app/main.py",
            "app/sub/NOTES.md",
            "app/sub/mod.py",
        }

        app.joinpath("main.py").write_text("print('mutated')\n")
        with pytest.raises(ValueError, match="changed after spec construction"):
            staged_relative_files(spec)

    @pytest.mark.asyncio
    async def test_failing_build_redacts_credentials_but_not_tokenizer_parallelism(
        self, tmp_path: Path
    ) -> None:
        """A real build() failure redacts the token while leaving unrelated env intact."""
        app = self._write_project(tmp_path / "run-1")
        spec = self._spec(app)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        proc_fail = make_proc(
            returncode=1,
            stderr=(
                f"step failed with ENV HF_TOKEN={self._TOKEN} TOKENIZER_PARALLELISM=false"
            ).encode(),
        )

        saved_path: str | None = None
        try:
            with (
                patch(
                    "containerspec.backends.asyncio.create_subprocess_exec",
                    return_value=proc_fail,
                ),
                pytest.raises(BuildError) as exc_info,
            ):
                await spec.build("myapp", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr == (
                "step failed with ENV HF_TOKEN=<redacted> TOKENIZER_PARALLELISM=false"
            )
            assert self._TOKEN not in str(err)
        finally:
            if saved_path is not None:
                Path(saved_path).unlink(missing_ok=True)
