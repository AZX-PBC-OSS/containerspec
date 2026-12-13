"""Real Docker builds for language and package-manager installs."""

from __future__ import annotations

import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest

from tests.integration.helpers import (
    _docker_run,
    _e2e_syntax_for_backend,
    _FailOnRebuildBackend,
    _make_backend,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _temporary_buildx_container_builder,
)

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


def _write_minimal_wheel(
    directory: Path,
    *,
    distribution: str,
    version: str,
    module: str,
    requires_dist: Sequence[str] = (),
) -> Path:
    """Write a minimal pure-Python wheel with stdlib ``zipfile``.

    Building the wheel on the host lets the container install run through pip's
    and uv's real local-wheel path without network access or a build backend.
    """
    dist_info = f"{distribution}-{version}.dist-info"
    wheel_path = directory / f"{distribution}-{version}-py3-none-any.whl"
    metadata_lines = [
        "Metadata-Version: 2.1",
        f"Name: {distribution.replace('_', '-')}",
        f"Version: {version}",
        "Summary: containerspec local wheel install fixture",
        *(f"Requires-Dist: {req}" for req in requires_dist),
    ]
    metadata = "\n".join(metadata_lines) + "\n"
    wheel_metadata = (
        "Wheel-Version: 1.0\n"
        "Generator: containerspec-tests\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    )
    # Hash and size fields may be empty in RECORD; pip and uv accept an
    # unhashed RECORD for a wheel installed from a local file.
    record = "\n".join(
        (
            f"{module}.py,,",
            f"{dist_info}/METADATA,,",
            f"{dist_info}/WHEEL,,",
            f"{dist_info}/RECORD,,",
        )
    )
    with zipfile.ZipFile(wheel_path, "w") as archive:
        archive.writestr(f"{module}.py", f'__version__ = "{version}"\n')
        archive.writestr(f"{dist_info}/METADATA", metadata)
        archive.writestr(f"{dist_info}/WHEEL", wheel_metadata)
        archive.writestr(f"{dist_info}/RECORD", f"{record}\n")
    return wheel_path


class TestRootlessToolInstalls:
    """Verify tool installers remain executable by non-root users via resolved paths."""

    @pytest.mark.asyncio
    async def test_uv_managed_python_runs_as_non_root(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "whoami", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"app" in result.stdout

        result2 = _docker_run(tag, "/opt/venv/bin/python", "-c", "print('venv-ok')", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()
        assert b"venv-ok" in result2.stdout

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_before_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-nvm-rootless-before"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/usr/local/bin/node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

    @pytest.mark.asyncio
    async def test_nvm_node_runs_as_non_root_when_installed_after_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """nvm_install() called after .user(): global /usr/local/bin symlinks are
        unreachable (root-owned), so node must land somewhere the user owns and
        can add to their own PATH, and npm's global prefix must follow suit so
        a later npm_install() doesn't try to write into /usr/local either."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .user(uid=1000, gid=1000, name="app")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-nvm-rootless-after"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

        result_ts = _docker_run(tag, "tsc", "--version", timeout=60)
        assert result_ts.returncode == 0, result_ts.stderr.decode()

    @pytest.mark.asyncio
    async def test_cargo_install_builds_and_runs_for_non_root_and_root(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """One cargo build stays runnable for the default non-root user and root.

        ``rust_install()`` and ``cargo_install()`` run as root, so the cargo home
        and its binaries live under ``/opt``; the assertions prove the ``PATH``
        they export still resolves the crate after a non-root ``.user()`` switch
        and for an explicit root invocation. The crate is pinned and
        dependency-free, so the build stays fast while still exercising the real
        download, compile, and install path.
        """
        from containerspec import ImageSpec

        binary = "/opt/cargo/bin/hello-world-in-rust"
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates", "build-essential")
            .rust_install()
            .cargo_install("hello-world-in-rust@0.1.1")
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-cargo-rootless")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        uid = _docker_run(built.tag, "id", "-u", timeout=30)
        assert uid.returncode == 0, uid.stderr.decode()
        assert uid.stdout.decode().strip() == "1000"

        # ``user=None`` runs as the image's default (non-root) account.
        for user in (None, "0"):
            context = "the default non-root user" if user is None else "root"
            resolved = _docker_run(
                built.tag, "sh", "-c", "command -v hello-world-in-rust", timeout=30, user=user
            )
            assert resolved.returncode == 0, f"{context}: {resolved.stderr.decode()}"
            assert resolved.stdout.decode().strip() == binary, context

            greeting = _docker_run(built.tag, "hello-world-in-rust", timeout=60, user=user)
            assert greeting.returncode == 0, f"{context}: {greeting.stderr.decode()}"
            assert greeting.stdout.decode() == "hello world!!\n", context

    @pytest.mark.asyncio
    @pytest.mark.parametrize("pnpm_version", [None, "9.12.3"], ids=["unpinned", "pinned"])
    async def test_pnpm_install_builds_and_runs_as_non_root(
        self,
        pnpm_version: str | None,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """pnpm_install() must configure PNPM_HOME and PATH so `pnpm add -g`
        succeeds both unpinned and with an exact SemVer pin, placing global
        binaries under /opt/pnpm/bin when installed as root."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .pnpm_install("cowsay", pnpm_version=pnpm_version)
            # node:22-slim already ships node and npm, and its bundled ``node``
            # account owns UID/GID 1000, so the non-root switch needs a new id.
            .user(uid=1001, gid=1001, name="app")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/opt/pnpm/bin/cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "pnpm", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        reported = version.stdout.decode().strip()
        if pnpm_version is not None:
            assert reported == pnpm_version
        else:
            assert reported
        # Neither PNPM_HOME nor /root's store path may remain baked into the
        # image, and npm's bootstrap cache must stay in its BuildKit cache mount;
        # run as uid 0 so /root's 0700 mode cannot mask a leaked path.
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test ! -e /opt/pnpm/store && test ! -e /root/.local/share/pnpm/store && "
            "test ! -e /root/.npm/_cacache",
            user="0",
        )
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_pinned_pnpm_install_builds_and_runs_after_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """A pinned pnpm_install() after .user() must place global binaries
        under the active user's PNPM_HOME/bin and pin pnpm to that release."""
        from containerspec import ImageSpec

        pinned_pnpm = "9.12.3"
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .user(uid=1000, gid=1000, name="app")
            .nvm_install("22")
            .pnpm_install("cowsay", pnpm_version=pinned_pnpm)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-after-user"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "/home/app/.local/share/pnpm/bin/cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "pnpm", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        assert version.stdout.decode().strip() == pinned_pnpm
        # The npm bootstrap cache stays in its BuildKit cache mount rather than
        # the active user's home layer.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /home/app/.npm/_cacache")
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("yarn_version", [None, "1.22.22"], ids=["unpinned", "pinned"])
    async def test_yarn_install_builds_and_runs(
        self,
        yarn_version: str | None,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """yarn_install() must bootstrap yarn via npm before `yarn global add`,
        working both unpinned and with an exact Yarn Classic 1.x pin."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            # node:22-slim pre-bundles Yarn Classic, so npm's global install of
            # yarn would fail with EEXIST; strip it so the bootstrap below is
            # what provides yarn and the assertions stay deletion-sensitive.
            .run_commands(
                "rm -rf /usr/local/bin/yarn /usr/local/bin/yarnpkg /opt/yarn* && ! command -v yarn"
            )
            .yarn_install("cowsay", yarn_version=yarn_version)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-yarn"),
            syntax=_pin_e2e_syntax(),
        )
        result = _docker_run(built.tag, "cowsay", "hi", timeout=60)
        assert result.returncode == 0, result.stderr.decode()
        assert b"hi" in result.stdout
        version = _docker_run(built.tag, "yarn", "--version", timeout=60)
        assert version.returncode == 0, version.stderr.decode()
        reported = version.stdout.decode().strip()
        if yarn_version is not None:
            assert reported == yarn_version
        else:
            assert reported
        # npm's bootstrap cache stays in its BuildKit cache mount, not /root.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /root/.npm/_cacache", user="0")
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")


class TestAlpineBuild:
    @pytest.mark.asyncio
    async def test_alpine_apk_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        """Build an Alpine image with apk_install, verify packages are present."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .apk_install("jq", "curl")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-alpine"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "jq", "--version", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"jq" in result.stdout

        result2 = _docker_run(tag, "curl", "--version", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("base", ["alpine:3.20", "alpine:3.23"])
    async def test_apk_install_populates_and_reuses_the_buildkit_cache(
        self, base: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """The mounted apk cache installs packages, stays out of the image, and serves later builds."""
        from containerspec import BuildKitBackend, CacheMount, ImageSpec

        pinned_base = _pin_e2e_image(base)
        name = docker_tag_factory("containerspec-test-apk-cache")
        offline_name = docker_tag_factory("containerspec-test-apk-cache-offline")
        syntax = _pin_e2e_syntax()
        with _temporary_buildx_container_builder() as builder:
            backend = BuildKitBackend(builder=builder)
            installed = await (
                ImageSpec.from_registry(pinned_base).apk_install("jq").entrypoint([])
            ).build(name, backend=backend, syntax=syntax)

            version = _docker_run(installed.tag, "jq", "--version", timeout=30)
            assert version.returncode == 0, version.stderr.decode(errors="replace")

            # The mounted /var/cache/apk never reaches the image layer, and apk's
            # own cache symlink stays absent.
            image_cache = _docker_run(
                installed.tag,
                "sh",
                "-c",
                "test ! -e /etc/apk/cache && test ! -L /etc/apk/cache && "
                'test -d /var/cache/apk && test -z "$(ls -A /var/cache/apk)"',
                timeout=30,
            )
            assert image_cache.returncode == 0, image_cache.stderr.decode(errors="replace")

            # A distinct spec with networking disabled can only succeed if the
            # first build left jq and its index in the shared cache mount.
            offline = await (
                ImageSpec.from_registry(pinned_base)
                .run_commands(
                    "apk add --cache-dir /var/cache/apk --no-network jq",
                    mounts=[CacheMount("/var/cache/apk")],
                )
                .entrypoint([])
            ).build(offline_name, backend=backend, syntax=syntax)

            offline_version = _docker_run(offline.tag, "jq", "--version", timeout=30)
            assert offline_version.returncode == 0, offline_version.stderr.decode(errors="replace")


class TestToolInstalls:
    """Root installs through pip, uv, and nvm."""

    @pytest.mark.asyncio
    async def test_python_pip_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-pip")
        syntax = _pin_e2e_syntax()
        built = await spec.build(name, syntax=syntax)
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "python", "-c", "import httpx; print('ok')")
        assert result.returncode == 0, result.stderr.decode()
        assert b"ok" in result.stdout

        built_again = await spec.build(
            name,
            backend=_FailOnRebuildBackend(supports_buildkit=True),
            syntax=syntax,
        )
        assert built_again.tag == built.tag

    @pytest.mark.asyncio
    async def test_python_uv_pip_build_and_run(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .uv_pip_install("httpx")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-uv")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "python", "-c", "import httpx; print('uv-ok')")
        assert result.returncode == 0, result.stderr.decode()
        assert b"uv-ok" in result.stdout

    @pytest.mark.asyncio
    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"])
    async def test_pip_installs_a_local_wheel_with_find_links_and_no_deps(
        self,
        tmp_path: Path,
        installer: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        wheel_dir = tmp_path / "wheels"
        wheel_dir.mkdir()
        _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_wheel_fixture",
            version="1.2.3",
            module="containerspec_wheel_fixture",
            requires_dist=("containerspec-dep-fixture==0.1.0",),
        )
        _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_dep_fixture",
            version="0.1.0",
            module="containerspec_dep_fixture",
        )
        direct_wheel = _write_minimal_wheel(
            wheel_dir,
            distribution="containerspec_direct_wheel",
            version="2.0.0",
            module="containerspec_direct_wheel",
        )
        spec = ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
        if installer == "uv_pip_install":
            spec = spec.add_python("3.12")
        install = getattr(spec.copy(str(wheel_dir), "/app/wheels/"), installer)
        spec = install(
            "containerspec-wheel-fixture==1.2.3",
            f"/app/wheels/{direct_wheel.name}",
            find_links=["/app/wheels"],
            no_deps=True,
        ).entrypoint([])

        built = await spec.build(
            docker_tag_factory(f"containerspec-test-{installer}-wheel"),
            syntax=_pin_e2e_syntax(),
        )

        check = (
            "import importlib\n"
            "import containerspec_wheel_fixture as wheel_pkg\n"
            "import containerspec_direct_wheel as direct_pkg\n"
            "assert wheel_pkg.__version__ == '1.2.3', wheel_pkg.__version__\n"
            "assert direct_pkg.__version__ == '2.0.0', direct_pkg.__version__\n"
            "try:\n"
            "    importlib.import_module('containerspec_dep_fixture')\n"
            "except ModuleNotFoundError:\n"
            "    print('ok')\n"
            "else:\n"
            "    raise AssertionError('containerspec_dep_fixture must not be installed')\n"
        )
        result = _docker_run(built.tag, "python", "-c", check)
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "ok"

    @pytest.mark.asyncio
    async def test_node_nvm_build_and_run(self, docker_tag_factory: Callable[[str], str]) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("debian:bookworm-slim"))
            .apt_install("curl", "ca-certificates")
            .nvm_install("22")
            .npm_install("typescript")
            .entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-nvm")
        built = await spec.build(name, syntax=_pin_e2e_syntax())
        assert built.tag.startswith(f"{name}:sha-")

        result = _docker_run(built.tag, "node", "--version", timeout=120)
        assert result.returncode == 0, result.stderr.decode()
        assert b"v22" in result.stdout

        result_ts = _docker_run(built.tag, "tsc", "--version", timeout=60)
        assert result_ts.returncode == 0, result_ts.stderr.decode()


class TestAddPython:
    """``add_python`` as a first layer and for a non-root account."""

    @pytest.mark.asyncio
    async def test_alpine_portable_add_python_first_layer(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import DockerBackend, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).add_python("3.12").entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-alpine-python"),
            backend=DockerBackend(),
        )
        result = _docker_run(
            built.tag,
            "/opt/venv/bin/python",
            "-c",
            "import sys; print(sys.version_info[:2])",
            timeout=60,
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().strip() == "(3, 12)"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_non_root_add_python(
        self, backend_name: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-nonroot-python-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        tag = built.tag

        whoami_result = _docker_run(tag, "whoami", timeout=30)
        assert whoami_result.returncode == 0, whoami_result.stderr.decode()
        assert whoami_result.stdout.decode().strip() == "app"

        pkg_result = _docker_run(
            tag,
            "python",
            "-c",
            "import packaging, sys; print(sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert pkg_result.returncode == 0, pkg_result.stderr.decode()
        assert pkg_result.stdout.decode().strip() == "/home/app/.venv packaging"
