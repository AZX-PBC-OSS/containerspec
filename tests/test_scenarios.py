"""Scenario tests that do not require Docker.

Covers pure Dockerfile generation, composed feature slices (custom ``uv``
pinning, host-path-independent ``copy()`` hashing, ``load_dockerignore()``, and
``tors``-backed output redaction), the assembled hardened-image workflow
(non-root account, deny-by-default ``.dockerignore`` negation, optional syntax
directive), the assembled monorepo workflow (ARG-backed label expansion, a
deferred account switch, ``COPY --chmod``, typed RUN mounts, subdirectory
``.dockerignore`` rebasing, and ``context_dir=``), and the digest-resolving
multi-stage pipeline through ``ImageSpec``'s public entry points.
Runs in default CI without CONTAINERSPEC_E2E=1 and without a Docker daemon.
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import ClassVar
from unittest.mock import MagicMock, patch

import pytest
from docker.errors import ImageNotFound

from containerspec import (
    BuildError,
    BuildKitBackend,
    BuiltImage,
    CacheMount,
    Copy,
    ImageSpec,
    SecretMount,
    load_dockerignore,
)
from containerspec.distros import DistroName
from tests.conftest import (
    FakeBackend,
    FakeDockerClient,
    _sha256_digest,
    cleanup_build_context,
    make_proc,
    staged_relative_files,
    staged_relative_tree,
)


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
        # Install renderers use exec-form JSON arrays; native package managers
        # explicitly invoke a shell and keep package names in positional argv.
        assert "apt-get install -y --no-install-recommends" in df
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
    _TOKEN = "hf-secret-token-value"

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
            .env({"HF_TOKEN": self._TOKEN, "APP_ENV": "false"})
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
        """Identical trees in different scratch dirs are one cache key, staged identically."""
        spec_1 = self._spec(self._write_project(tmp_path / "run-1"))
        spec_2 = self._spec(self._write_project(tmp_path / "run-2"))

        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)
        assert staged_relative_files(spec_1) == staged_relative_files(spec_2)

        ctx_1, df_1 = spec_1._prepare_build_context()
        ctx_2, df_2 = spec_2._prepare_build_context()
        try:
            copy_1 = [line for line in df_1.splitlines() if line.startswith("COPY ctx_")]
            copy_2 = [line for line in df_2.splitlines() if line.startswith("COPY ctx_")]
            assert len(copy_1) == 1
            assert copy_1 == copy_2
        finally:
            cleanup_build_context(ctx_1)
            cleanup_build_context(ctx_2)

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
            ".dockerignore",
            "main.py",
            "sub/NOTES.md",
            "sub/mod.py",
        }

        app.joinpath("main.py").write_text("print('mutated')\n")
        with pytest.raises(ValueError, match="changed after spec construction"):
            staged_relative_files(spec)

    @pytest.mark.asyncio
    async def test_failing_build_redacts_credentials_but_not_unrelated_env(
        self, tmp_path: Path
    ) -> None:
        """A real build() failure redacts the token while leaving unrelated env intact."""
        app = self._write_project(tmp_path / "run-1")
        spec = self._spec(app)
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        proc_fail = make_proc(
            returncode=1,
            stderr=(f"step failed with ENV HF_TOKEN={self._TOKEN} APP_ENV=false").encode(),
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
            assert err.stderr == "step failed with ENV HF_TOKEN=<redacted> APP_ENV=false"
            assert self._TOKEN not in str(err)
        finally:
            if saved_path is not None:
                await asyncio.to_thread(Path(saved_path).unlink, missing_ok=True)


class TestHardenedImageWorkflow:
    """A hardened non-root account, a deny-by-default .dockerignore with ``!``
    re-inclusion, and an omitted ``# syntax=`` directive compose into one image
    spec driven through the public API (render, hash, tag, build).

    The Debian/Shadow and Alpine/BusyBox profiles are exercised so the assembled
    workflow is proven against both user-creation command families.
    """

    @staticmethod
    def _write_project(root: Path) -> Path:
        """A project tree where deny-by-default + negation ships exactly app/ and brand PNGs."""
        app = root / "app"
        app.mkdir(parents=True)
        (app / "main.py").write_text("print('hi')\n")
        brand = root / "web" / "public" / "brand"
        brand.mkdir(parents=True)
        (brand / "logo.png").write_text("brand png\n")
        (root / "web" / "public" / "hero.png").write_text("excluded png\n")
        (root / "README.md").write_text("excluded readme\n")
        (root / "assets").mkdir()
        (root / "assets" / "banner.png").write_text("excluded png\n")
        (root / "docs").mkdir()
        (root / "docs" / "notes.md").write_text("excluded notes\n")
        (root / ".dockerignore").write_text("*\n!app/\n**/*.png\n!web/public/brand/*.png\n")
        return root

    # (base, distro, nologin_shell, group_add, user_add) — Shadow vs BusyBox user-creation families.
    _PROFILES: ClassVar[list[object]] = [
        pytest.param(
            "python:3.12-slim",
            "debian",
            "/usr/sbin/nologin",
            "groupadd -g 10001 app",
            "useradd -u 10001 -g 10001 -M -d /nonexistent -s /usr/sbin/nologin app",
            id="debian-shadow",
        ),
        pytest.param(
            "python:3.12-alpine",
            "alpine",
            "/sbin/nologin",
            "addgroup -g 10001 app",
            "adduser -u 10001 -G app -D -H -h /nonexistent -s /sbin/nologin app",
            id="alpine-busybox",
        ),
    ]

    def _spec(
        self, root: Path, *, base: str, distro: DistroName, nologin_shell: str = "/usr/sbin/nologin"
    ) -> ImageSpec:
        spec = (
            ImageSpec.from_registry(base, pin_digest=False, distro=distro)
            .add_python("3.12")
            .uv_pip_install("requests")
            .copy(str(root), "/srv/app", ignore=load_dockerignore(root / ".dockerignore"))
        )
        return (
            spec.user(
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/nonexistent",
                shell=nologin_shell,
            )
            .chown("/srv/app/data")
            # add_python() created the venv as root; the app user installs into it next.
            .chown("/opt/venv")
            .uv_pip_install("httpx")
            .workdir("/srv/app")
            .entrypoint(["python"])
        )

    @pytest.mark.parametrize(
        ("base", "distro", "nologin_shell", "group_add", "user_add"), _PROFILES
    )
    def test_hardened_account_renders_profile_commands_without_home_mounts(
        self,
        tmp_path: Path,
        base: str,
        distro: DistroName,
        nologin_shell: str,
        group_add: str,
        user_add: str,
    ) -> None:
        """The no-home nologin account renders per-distro creation commands, chown()
        keeps resolving to it through the USER root sandwich, and home-based cache
        mounts are omitted for the homeless account while root's stay intact; uv
        installs cache-free instead of defaulting into /nonexistent/.cache/uv."""
        spec = self._spec(
            self._write_project(tmp_path / "run"),
            base=base,
            distro=distro,
            nologin_shell=nologin_shell,
        )

        df = spec.to_dockerfile(syntax=None)

        # Both profile creation commands compose into the single idempotent RUN line.
        assert group_add in df
        assert user_add in df
        assert "USER 10001:10001" in df
        assert "RUN mkdir -p /srv/app/data && chown -R 10001:10001 /srv/app/data" in df
        # uv_pip_install after the hardened user has no home to cache under, so it
        # must not leave uv to default into /nonexistent/.cache/uv.
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in df
        assert "--mount=type=cache,target=/nonexistent" not in df
        # The earlier uv install ran as root, so its home cache mount survives.
        assert "--mount=type=cache,target=/root/.cache/uv" in df

    @pytest.mark.parametrize(
        ("base", "distro", "nologin_shell", "group_add", "user_add"),
        [
            pytest.param(
                "ubuntu:24.04",
                "debian",
                "/usr/sbin/nologin",
                "groupadd -r -g 1000 app",
                "useradd -r -u 1000 -g 1000 -m -d /var/lib/app -s /usr/sbin/nologin app",
                id="ubuntu-shadow",
            ),
            pytest.param(
                "node:22-slim",
                "debian",
                "/usr/sbin/nologin",
                "groupadd -r -g 1000 app",
                "useradd -r -u 1000 -g 1000 -m -d /var/lib/app -s /usr/sbin/nologin app",
                id="node-shadow",
            ),
            pytest.param(
                "alpine:3.20",
                "alpine",
                "/sbin/nologin",
                "addgroup -S -g 1000 app",
                'adduser -S -u 1000 -G "$cs_g" -D -h /var/lib/app -s /sbin/nologin app',
                id="alpine-busybox",
            ),
        ],
    )
    def test_reusing_a_preoccupied_uid_composes_with_the_workflow(
        self,
        base: str,
        distro: DistroName,
        nologin_shell: str,
        group_add: str,
        user_add: str,
    ) -> None:
        """An opted-in system account at a pre-occupied uid keeps ownership, HOME,
        the idempotent preflight, and the derived image metadata coherent."""
        spec = (
            ImageSpec.from_registry(base, pin_digest=False, distro=distro)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/var/lib/app",
                shell=nologin_shell,
                system=True,
                on_conflict="reuse",
            )
            .chown("/var/lib/app")
            .uv_pip_install("httpx")
            .entrypoint(["python"])
        )

        df = spec.to_dockerfile(syntax=None)

        assert "USER 1000:1000" in df
        assert "ENV HOME=/var/lib/app" in df
        assert group_add in df
        assert user_add in df
        assert "RUN mkdir -p /var/lib/app && chown -R 1000:1000 /var/lib/app" in df
        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert len(spec.content_hash(client=None)) == 64
        assert spec._resolve_uid() == 1000
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    @pytest.mark.asyncio
    async def test_reused_account_build_reports_uid_and_hf_home(self) -> None:
        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .uv_pip_install("httpx")
        )

        built = await spec.build("reuse/app", client=FakeDockerClient(), backend=FakeBackend())

        assert isinstance(built, BuiltImage)
        assert built.uid == 1000
        assert built.hf_home == "/home/app/.cache/huggingface"

    @pytest.mark.asyncio
    async def test_air_gapped_dockerfile_omits_syntax_but_build_keeps_default(
        self, tmp_path: Path
    ) -> None:
        """to_dockerfile(syntax=None) drops the directive yet keeps BuildKit mounts
        and the uv COPY --from; build() still renders its default syntax header."""
        spec = self._spec(
            self._write_project(tmp_path / "run"), base="python:3.12-slim", distro="debian"
        )

        df = spec.to_dockerfile(syntax=None)

        assert "# syntax=" not in df
        assert "COPY --from=ghcr.io/astral-sh/uv:" in df
        assert "--mount=type=cache" in df
        assert len(spec.content_hash(client=None)) == 64

        backend = FakeBackend()
        await spec.build("hardened/app", client=FakeDockerClient(), backend=backend)

        assert len(backend.calls) == 1
        assert backend.calls[0]["dockerfile"].startswith("# syntax=docker/dockerfile:1.7")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "nologin_shell"),
        [
            pytest.param("python:3.12-slim", "debian", "/usr/sbin/nologin", id="debian-shadow"),
            pytest.param("python:3.12-alpine", "alpine", "/sbin/nologin", id="alpine-busybox"),
        ],
    )
    async def test_built_image_reports_hardened_uid_and_no_home_cache(
        self, tmp_path: Path, base: str, distro: DistroName, nologin_shell: str
    ) -> None:
        """build() resolves the hardened account's uid, omits hf_home unless ENV
        overrides it, and tags the image with the offline content hash."""
        root = self._write_project(tmp_path / "run")
        spec = self._spec(root, base=base, distro=distro, nologin_shell=nologin_shell)
        with_env = self._spec(root, base=base, distro=distro, nologin_shell=nologin_shell).env(
            {"HF_HOME": "/mnt/hf"}
        )
        client = FakeDockerClient()

        built = await spec.build("hardened/app", client=client, backend=FakeBackend())
        built_env = await with_env.build("hardened/app", client=client, backend=FakeBackend())

        assert isinstance(built, BuiltImage)
        assert built.uid == 10001
        assert built.hf_home is None
        assert built.tag == spec.tag("hardened/app", client=None)
        assert isinstance(built_env, BuiltImage)
        assert built_env.hf_home == "/mnt/hf"

    def test_deny_by_default_context_ships_only_reincluded_files_with_lazy_ancestors(
        self, tmp_path: Path
    ) -> None:
        """``*`` denies everything; ``!app/`` and ``!web/public/brand/*.png`` ship
        exactly those files, emitting excluded ``web/`` ancestors only because a
        re-included descendant exists while wholly-excluded directories vanish."""
        spec = self._spec(
            self._write_project(tmp_path / "run"), base="python:3.12-slim", distro="debian"
        )

        files, dirs = staged_relative_tree(spec)

        assert files == {"app/main.py", "web/public/brand/logo.png"}
        assert {"app", "web", "web/public", "web/public/brand"} <= dirs
        assert not ({"assets", "docs"} & dirs)

    def test_relocated_projects_share_hash_tag_and_staged_context(self, tmp_path: Path) -> None:
        """Identical trees in different scratch dirs hash, tag, and stage identically."""
        spec_1 = self._spec(
            self._write_project(tmp_path / "run-1"), base="python:3.12-slim", distro="debian"
        )
        spec_2 = self._spec(
            self._write_project(tmp_path / "run-2"), base="python:3.12-slim", distro="debian"
        )

        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("hardened/app", client=None) == spec_2.tag("hardened/app", client=None)
        assert staged_relative_tree(spec_1) == staged_relative_tree(spec_2)

    @pytest.mark.asyncio
    async def test_build_ignores_excluded_mutations_but_reverifies_reincluded_files(
        self, tmp_path: Path
    ) -> None:
        """Mutating excluded files changes neither the tag nor the build, while a
        mutated re-included file fails build-time re-verification loudly."""
        root = self._write_project(tmp_path / "run")
        spec = self._spec(root, base="python:3.12-slim", distro="debian")
        tag = spec.tag("hardened/app", client=None)

        (root / "README.md").write_text("mutated readme\n")
        (root / "assets" / "banner.png").write_text("mutated png\n")
        (root / "web" / "public" / "hero.png").write_text("mutated png\n")
        reconstructed = self._spec(root, base="python:3.12-slim", distro="debian")
        assert reconstructed.tag("hardened/app", client=None) == tag

        built = await spec.build("hardened/app", client=FakeDockerClient(), backend=FakeBackend())
        assert isinstance(built, BuiltImage)
        assert built.tag == tag

        (root / "app" / "main.py").write_text("mutated source\n")
        mutated = self._spec(root, base="python:3.12-slim", distro="debian")
        assert mutated.tag("hardened/app", client=None) != tag
        with pytest.raises(ValueError, match="changed after spec construction"):
            await spec.build("hardened/app", client=FakeDockerClient(), backend=FakeBackend())


class TestAssembledPipeline:
    """One composed spec proving the validation slices interoperate end to end.

    A ``pybase`` stage installs Python through a custom uv pin, a ``builder``
    stage copies and hashes a local build tree, and the final stage copies from
    that stage, two external images, and an auto-hashed local app tree while
    carrying a POSIX ``surrogateescape`` token in ``ENV`` directives. The tests
    drive the public entry points (``resolve_digests``, ``to_dockerfile``,
    ``content_hash``, ``tag``, ``build``) with a fake registry and backend, so
    digest pinning, eager validation, copy hashing, and output redaction are
    exercised as one pipeline instead of in isolation.
    """

    _SECRET = "päss\udcff-token"
    _NEUTRALIZED = "päss\ufffd-token"
    _DIGESTS: ClassVar[dict[str, str]] = {
        "python:3.12-slim": _sha256_digest("11"),
        "ghcr.io/astral-sh/uv:0.14.0": "sha512:" + "22" * 64,
        "ghcr.io/acme/runtime:2.0": "blake3:" + "33" * 32,
        "ghcr.io/acme/toolchain:1.2": "sha256+b64:AbCdEf0123_-=",
    }
    _MALFORMED_DIGESTS: ClassVar[list[object]] = [
        pytest.param("sha256:" + "a" * 63, id="sha256-short"),
        pytest.param("sha256:" + "A" * 64, id="sha256-uppercase-hex"),
        pytest.param("sha512:" + "A" * 128, id="sha512-uppercase-hex"),
        pytest.param("blake3:" + "g" * 64, id="blake3-non-hex"),
        pytest.param("sha256:", id="missing-payload"),
    ]

    @staticmethod
    def _write_project(root: Path, *, main_source: str = "print('hello')\n") -> tuple[Path, Path]:
        app = root / "app"
        (app / "pkg").mkdir(parents=True)
        (app / "main.py").write_text(main_source)
        (app / "pkg" / "mod.py").write_text("x = 1\n")
        (app / "debug.log").write_text("debug trace\n")
        dist = root / "dist"
        dist.mkdir()
        (dist / "bundle.js").write_text("console.log('hello')\n")
        (dist / "bundle.js.map").write_text("{}\n")
        return app, dist

    def _spec(self, root: Path, *, main_source: str = "print('hello')\n") -> ImageSpec:
        app, dist = self._write_project(root, main_source=main_source)
        pybase = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .with_stage("pybase")
        )
        builder = (
            ImageSpec.from_stage(pybase)
            .copy(str(dist), "/build/dist/", ignore=("*.map",))
            .run_commands("npm run build")
            .env({"BUILD_TOKEN": self._SECRET})
            .with_stage("builder")
        )
        return (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .copy_from_stage(builder, "/build/dist", "/app/dist/")
            .copy_from_image("ghcr.io/acme/runtime:2.0", "/bin/tool", "/usr/local/bin/tool")
            .copy_from_image("ghcr.io/acme/toolchain:1.2", "/bin/cc", "/usr/local/bin/cc")
            .copy(str(app), "/app", ignore=("*.log",))
            .env({"HF_TOKEN": self._SECRET})
            .entrypoint(["python", "-m", "app"])
        )

    @pytest.mark.asyncio
    async def test_resolved_digests_drive_render_hash_tag_and_build(self, tmp_path: Path) -> None:
        spec = self._spec(tmp_path / "run")
        client = FakeDockerClient(registry_digests=dict(self._DIGESTS))

        resolved = await spec.resolve_digests(client=client)

        assert resolved == self._DIGESTS
        assert sorted(client.images.registry_calls) == sorted(self._DIGESTS)

        dockerfile = spec.to_dockerfile(resolved_digests=resolved)
        digest = spec.content_hash(resolved_digests=resolved)
        tag = spec.tag("warden/assembled", resolved_digests=resolved)

        assert digest == spec.content_hash(client=client)
        assert tag == spec.tag("warden/assembled", client=client)

        backend = FakeBackend()
        built = await spec.build("warden/assembled", client=client, backend=backend)
        built_dockerfile = backend.calls[0]["dockerfile"]

        assert built.tag == tag
        # build() stages local copy sources under ctx_*, so only the pinned
        # registry references render byte-identically to to_dockerfile().
        assert "COPY ctx_" in built_dockerfile

        python_digest = self._DIGESTS["python:3.12-slim"]
        uv_digest = self._DIGESTS["ghcr.io/astral-sh/uv:0.14.0"]
        runtime_digest = self._DIGESTS["ghcr.io/acme/runtime:2.0"]
        toolchain_digest = self._DIGESTS["ghcr.io/acme/toolchain:1.2"]
        pinned_lines = [
            f"FROM python:3.12-slim@{python_digest} AS pybase",
            "FROM pybase AS builder",
            f"FROM python:3.12-slim@{python_digest}",
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/",
            "COPY --from=builder /build/dist /app/dist/",
            f"COPY --from=ghcr.io/acme/runtime:2.0@{runtime_digest} /bin/tool /usr/local/bin/tool",
            f"COPY --from=ghcr.io/acme/toolchain:1.2@{toolchain_digest} /bin/cc /usr/local/bin/cc",
        ]
        for line in pinned_lines:
            assert line in dockerfile
            assert line in built_dockerfile

        copy_layer = next(layer for layer in spec.layers if isinstance(layer, Copy))
        assert len(copy_layer.content_hash) == 64
        assert len(copy_layer.src_hashes) == 1

        assert "\udcff" not in dockerfile
        assert self._NEUTRALIZED in dockerfile

    def test_auto_hashed_copy_content_busts_the_assembled_cache_key(self, tmp_path: Path) -> None:
        first = self._spec(tmp_path / "first")
        relocated = self._spec(tmp_path / "relocated")
        changed = self._spec(tmp_path / "changed", main_source="print('changed')\n")

        baseline = first.content_hash(resolved_digests=self._DIGESTS)

        assert relocated.content_hash(resolved_digests=self._DIGESTS) == baseline
        assert changed.content_hash(resolved_digests=self._DIGESTS) != baseline

    @pytest.mark.asyncio
    async def test_failed_assembled_build_redacts_the_surrogate_normalized_token(
        self, tmp_path: Path
    ) -> None:
        spec = self._spec(tmp_path / "run")
        client = FakeDockerClient(registry_digests=dict(self._DIGESTS))
        proc_fail = make_proc(
            returncode=1,
            stderr=f"step failed with ENV HF_TOKEN={self._NEUTRALIZED}".encode(),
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
                await spec.build("warden/assembled", client=client, backend=BuildKitBackend())

            err = exc_info.value
            saved_path = err.dockerfile_path
            assert err.stderr == "step failed with ENV HF_TOKEN=<redacted>"
            assert self._NEUTRALIZED not in str(err)
            assert self._SECRET not in str(err)
        finally:
            if saved_path is not None:
                await asyncio.to_thread(Path(saved_path).unlink, missing_ok=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_digest", _MALFORMED_DIGESTS)
    async def test_malformed_registry_digest_stops_resolution_and_build(
        self, tmp_path: Path, bad_digest: str
    ) -> None:
        spec = self._spec(tmp_path / "run")
        client = FakeDockerClient(
            registry_digests={**self._DIGESTS, "ghcr.io/acme/runtime:2.0": bad_digest}
        )
        failure = "Digest resolution failed for 'ghcr.io/acme/runtime:2.0'"

        with pytest.raises(RuntimeError, match=failure):
            await spec.resolve_digests(client=client)
        with pytest.raises(RuntimeError, match=failure):
            await spec.build("warden/assembled", client=client, backend=FakeBackend())

    @pytest.mark.parametrize("bad_digest", _MALFORMED_DIGESTS)
    def test_malformed_resolved_digest_fails_every_render_entry_point(
        self, tmp_path: Path, bad_digest: str
    ) -> None:
        spec = self._spec(tmp_path / "run")
        resolved = {**self._DIGESTS, "ghcr.io/acme/runtime:2.0": bad_digest}

        for render in (
            lambda: spec.to_dockerfile(resolved_digests=resolved),
            lambda: spec.content_hash(resolved_digests=resolved),
            lambda: spec.tag("warden/assembled", resolved_digests=resolved),
        ):
            with pytest.raises(
                ValueError,
                match=re.escape("resolved_digests digest for 'ghcr.io/acme/runtime:2.0'"),
            ):
                render()


class TestMonorepoContextWorkflow:
    """ARG-backed label expansion, a deferred account switch, ``COPY --chmod``,
    typed RUN mounts, subdirectory ``.dockerignore`` rebasing, and ``context_dir=``
    compose into one monorepo image driven through the public API.

    ``web/`` is copied out of the repository without changing the process working
    directory, the shipped tree is exactly what the rebased root ``.dockerignore``
    selects, and ``build()`` stages that same tree before exporting.
    """

    @staticmethod
    def _write_monorepo(root: Path) -> Path:
        (root / "web" / "public" / "brand").mkdir(parents=True)
        (root / "web" / "dist").mkdir()
        (root / "scripts").mkdir()
        (root / "web" / "index.html").write_text("<h1>monorepo</h1>\n")
        (root / "web" / "main.js").write_text("console.log('hi')\n")
        (root / "web" / "dist" / "bundle.js").write_text("excluded build output\n")
        (root / "web" / "public" / "hero.png").write_bytes(b"excluded hero png")
        (root / "web" / "public" / "brand" / "logo.png").write_bytes(b"brand png")
        (root / "scripts" / "deploy.sh").write_text("#!/bin/sh\necho deploy\n")
        (root / ".dockerignore").write_text(
            "*\n!web/\nweb/dist/\n**/*.png\n!web/public/brand/logo.png\n"
        )
        return root

    def _spec(self, root: Path, *, include_secret: bool = True) -> ImageSpec:
        mounts: list[CacheMount | SecretMount] = [
            CacheMount("/home/app/.cache", sharing="shared"),
        ]
        if include_secret:
            mounts.append(SecretMount("deploy-key", required=True, mode="400"))
        return (
            ImageSpec.from_registry(
                "python:3.12-slim", pin_digest=False, distro="debian", context_dir=root
            )
            .arg("GIT_SHA", "unknown")
            .label({"org.opencontainers.image.version": "$GIT_SHA"}, expand=True)
            .apt_install("git")
            .user(uid=10001, gid=10001, name="app", switch=False)
            .copy(
                "web",
                "/srv/web",
                chmod="755",
                ignore=load_dockerignore(root / ".dockerignore", subdir="web"),
            )
            .copy("scripts/deploy.sh", "/usr/local/bin/deploy.sh", chmod="0700")
            .switch_user("app")
            .chown("/srv/web")
            .run_commands("deploy.sh --prepare", mounts=mounts)
            .workdir("/srv/web")
            .cmd(["python", "-m", "http.server"])
        )

    def test_rendered_dockerfile_carries_every_feature_without_the_host_root(
        self, tmp_path: Path
    ) -> None:
        root = self._write_monorepo(tmp_path / "repo")

        spec = self._spec(root)
        df = spec.to_dockerfile()

        assert 'LABEL org.opencontainers.image.version="$GIT_SHA"' in df
        # The account is created but root stays active until the explicit switch.
        assert '# user(uid=10001, gid=10001, name="app", switch=False)' in df
        assert "useradd -u 10001 -g 10001 -m -d /home/app app" in df
        assert '# switch_user("app")\nUSER app' in df
        assert "USER 10001:10001" not in df
        # Sources are repository-relative, copied with their canonical mode.
        assert "COPY --chmod=0755 web /srv/web" in df
        assert "COPY --chmod=0700 scripts/deploy.sh /usr/local/bin/deploy.sh" in df
        # The activated account owns both mounts and the copied tree.
        assert "--mount=type=cache,target=/home/app/.cache,sharing=shared,uid=10001,gid=10001" in df
        assert "--mount=type=secret,id=deploy-key,required=true,mode=0400,uid=10001,gid=10001" in df
        assert "RUN mkdir -p /srv/web && chown -R 10001:10001 /srv/web" in df
        # The host checkout never leaks into the rendered Dockerfile.
        assert str(root) not in df
        assert len(spec.content_hash(client=None)) == 64

    def test_rebased_dockerignore_governs_the_assembled_cache_key(self, tmp_path: Path) -> None:
        root = self._write_monorepo(tmp_path / "repo")
        before = self._spec(root).content_hash(client=None)

        (root / "web" / "dist" / "bundle.js").write_text("excluded change\n")
        (root / "web" / "public" / "hero.png").write_bytes(b"excluded change")
        assert self._spec(root).content_hash(client=None) == before

        (root / "web" / "main.js").write_text("console.log('changed')\n")
        assert self._spec(root).content_hash(client=None) != before

    def test_prepared_context_stages_the_rebased_tree_and_the_script(self, tmp_path: Path) -> None:
        root = self._write_monorepo(tmp_path / "repo")
        spec = self._spec(root)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_roots = sorted(
                entry.name for entry in Path(context_dir).iterdir() if entry.name.startswith("ctx_")
            )
            trees = [
                {
                    path.relative_to(Path(context_dir) / name).as_posix()
                    for path in (Path(context_dir) / name).rglob("*")
                    if path.is_file()
                }
                for name in staged_roots
            ]
            assert {"index.html", "main.js", "public/brand/logo.png"} in trees
            assert {"deploy.sh"} in trees
            assert "dist/bundle.js" not in set().union(*trees)
            assert "public/hero.png" not in set().union(*trees)
            # COPY reads the staged context, never the caller's checkout path.
            assert "COPY --chmod=0755 ctx_" in dockerfile
            assert "COPY --chmod=0700 ctx_" in dockerfile
            assert str(root) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.asyncio
    async def test_build_stages_the_rebased_context_and_activates_the_account(
        self, tmp_path: Path
    ) -> None:
        root = self._write_monorepo(tmp_path / "repo")
        backend = FakeBackend()

        with pytest.raises(ValueError, match=r"deploy-key.*to_dockerfile\(\).*--secret"):
            await self._spec(root, include_secret=True).build(
                "monorepo/app", client=FakeDockerClient(), backend=backend
            )
        assert backend.calls == []

        spec = self._spec(root, include_secret=False)
        built = await spec.build("monorepo/app", client=FakeDockerClient(), backend=backend)

        assert isinstance(built, BuiltImage)
        assert built.tag == spec.tag("monorepo/app", client=None)
        assert built.uid == 10001
        assert built.hf_home == "/home/app/.cache/huggingface"
        assert len(backend.calls) == 1
        build_dockerfile = backend.calls[0]["dockerfile"]
        assert "COPY --chmod=0755 ctx_" in build_dockerfile
        assert "COPY --chmod=0700 ctx_" in build_dockerfile
        assert "USER app" in build_dockerfile
        assert str(root) not in build_dockerfile
