"""Real Docker builds for the lockfile-driven ``uv`` and ``pnpm`` layers."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.integration.helpers import (
    _build_failing,
    _default_buildkit_backend,
    _docker,
    _docker_run,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _require_docker_ok,
    _temporary_buildx_container_builder,
)

if TYPE_CHECKING:
    from containerspec import ImageSpec

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


_UV_LOCAL_PROJECT_PYPROJECT = """\
[project]
name = "demo"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["six==1.17.0"]

[build-system]
# uv 0.13.15 embeds this backend, so the second sync builds the local package
# without downloading a build backend from the index.
requires = ["uv_build>=0.13.15,<0.14"]
build-backend = "uv_build"

[tool.uv.build-backend]
# Flat layout: uv's default cache keys track manifests and a top-level src/
# directory, so editing demo/__init__.py alone leaves the cached wheel key
# unchanged and reproduces stale-wheel reuse on a cached second sync.
module-root = ""
"""

_UV_LOCAL_PROJECT_LOCK = """\
version = 1
revision = 5
requires-python = ">=3.12"

[[package]]
name = "demo"
version = "0.1.0"
source = { editable = "." }
dependencies = [
    { name = "six" },
]

[package.metadata]
requires-dist = [{ name = "six", specifier = "==1.17.0" }]

[[package]]
name = "six"
version = "1.17.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/94/e7/b2c673351809dca68a0e064b6af791aa332cf192da575fd474ed7d6f16a2/six-1.17.0.tar.gz", hash = "sha256:ff70335d468e7eb6ec65b95b99d3a2836546063f63acc5171de367e834932a81", size = 34031, upload-time = "2024-12-04T17:35:28.174Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/b7/ce/149a00dd41f10bc29e5921b496af8b574d8413afcd5e30dfa0ed46c2cc5e/six-1.17.0-py2.py3-none-any.whl", hash = "sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274", size = 11050, upload-time = "2024-12-04T17:35:26.475Z" },
]
"""


def _write_uv_local_project(root: Path, *, value: str) -> Path:
    """Write a buildable flat-layout ``demo`` package exporting ``value``."""
    _write_project_files(
        root,
        {"pyproject.toml": _UV_LOCAL_PROJECT_PYPROJECT, "uv.lock": _UV_LOCAL_PROJECT_LOCK},
    )
    module = root / "demo" / "__init__.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text(f'VALUE = "{value}"\n', encoding="utf-8")
    return root


_UV_SYNC_PROJECT_FILES: dict[str, str] = {
    "pyproject.toml": """\
[project]
name = "app"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = ["six==1.17.0"]

[dependency-groups]
dev = ["iniconfig==2.1.0"]
""",
    "uv.lock": """\
version = 1
revision = 5
requires-python = ">=3.12"

[[package]]
name = "app"
version = "0.1.0"
source = { virtual = "." }
dependencies = [
    { name = "six" },
]

[package.dev-dependencies]
dev = [
    { name = "iniconfig" },
]

[package.metadata]
requires-dist = [{ name = "six", specifier = "==1.17.0" }]

[package.metadata.requires-dev]
dev = [{ name = "iniconfig", specifier = "==2.1.0" }]

[[package]]
name = "iniconfig"
version = "2.1.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/f2/97/ebf4da567aa6827c909642694d71c9fcf53e5b504f2d96afea02718862f3/iniconfig-2.1.0.tar.gz", hash = "sha256:3abbd2e30b36733fee78f9c7f7308f2d0050e88f0087fd25c2645f63c773e1c7", size = 4793, upload-time = "2025-03-19T20:09:59.721Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/2c/e1/e6716421ea10d38022b952c159d5161ca1193197fb744506875fbb87ea7b/iniconfig-2.1.0-py3-none-any.whl", hash = "sha256:9deba5723312380e77435581c6bf4935c94cbfab9b1ed33ef8d238ea168eb760", size = 6050, upload-time = "2025-03-19T20:10:01.071Z" },
]

[[package]]
name = "six"
version = "1.17.0"
source = { registry = "https://pypi.org/simple" }
sdist = { url = "https://files.pythonhosted.org/packages/94/e7/b2c673351809dca68a0e064b6af791aa332cf192da575fd474ed7d6f16a2/six-1.17.0.tar.gz", hash = "sha256:ff70335d468e7eb6ec65b95b99d3a2836546063f63acc5171de367e834932a81", size = 34031, upload-time = "2024-12-04T17:35:28.174Z" }
wheels = [
    { url = "https://files.pythonhosted.org/packages/b7/ce/149a00dd41f10bc29e5921b496af8b574d8413afcd5e30dfa0ed46c2cc5e/six-1.17.0-py2.py3-none-any.whl", hash = "sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274", size = 11050, upload-time = "2024-12-04T17:35:26.475Z" },
]
""",
}

_PNPM_PROJECT_FILES: dict[str, str] = {
    "package.json": """\
{
  "name": "app",
  "version": "0.1.0",
  "private": true,
  "scripts": {
    "build": "node -e \\"require('fs').writeFileSync('build-proof', String(require('is-number')(42)))\\""
  },
  "dependencies": {
    "is-number": "7.0.0"
  },
  "devDependencies": {
    "is-odd": "3.0.1"
  }
}
""",
    "pnpm-lock.yaml": """\
lockfileVersion: '9.0'

settings:
  autoInstallPeers: true
  excludeLinksFromLockfile: false

importers:

  .:
    dependencies:
      is-number:
        specifier: 7.0.0
        version: 7.0.0
    devDependencies:
      is-odd:
        specifier: 3.0.1
        version: 3.0.1

packages:

  is-number@6.0.0:
    resolution: {integrity: sha512-Wu1VHeILBK8KAWJUAiSZQX94GmOE45Rg6/538fKwiloUu21KncEkYGPqob2oSZ5mUT73vLGrHQjKw3KMPwfDzg==}
    engines: {node: '>=0.10.0'}

  is-number@7.0.0:
    resolution: {integrity: sha512-41Cifkg6e8TylSpdtTpeLVMqvSBEVzTttHvERD741+pnZ8ANv0004MRL43QKPDlK9cGvNp6NZWZUBlbGXYxxng==}
    engines: {node: '>=0.12.0'}

  is-odd@3.0.1:
    resolution: {integrity: sha512-CQpnWPrDwmP1+SMHXZhtLtJv90yiyVfluGsX5iNCVkrhQtU3TQHsUWPG9wkdk9Lgd5yNpAg9jQEo90CBaXgWMA==}
    engines: {node: '>=4'}

snapshots:

  is-number@6.0.0: {}

  is-number@7.0.0: {}

  is-odd@3.0.1:
    dependencies:
      is-number: 6.0.0
""",
}

_PNPM_SHA256 = "a" * 64
_PNPM_SHA512 = "b" * 128
_NPM_INVOCATION_MARKER = "npm must not run for an invalid manifest"
_INVALID_MANIFEST_NPM = f"""\
#!/bin/sh
echo '{_NPM_INVOCATION_MARKER}' >&2
exit 97
"""
_MISMATCHED_PNPM_NPM = """\
#!/bin/sh
prefix=
while [ "$#" -gt 0 ]; do
  if [ "$1" = "--prefix" ]; then
    prefix=$2
    shift 2
  else
    shift
  fi
done
if [ -n "$prefix" ]; then
  mkdir -p "$prefix/bin"
  launcher="$prefix/bin/pnpm"
else
  launcher=/tmp/manifest-bin/pnpm
fi
printf '#!/bin/sh\\necho 0.0.0\\n' > "$launcher"
chmod +x "$launcher"
"""

# The manifest the image carries when the release is derived in the build. It
# declares a production and a development dependency so the install that follows
# proves both selections work without a bootstrap pin in the spec.
_PNPM_MANIFEST = """\
{{
  "name": "app",
  "version": "0.1.0",
  "private": true,
  "packageManager": "{package_manager}",
  "dependencies": {{
    "is-number": "7.0.0"
  }},
  "devDependencies": {{
    "is-odd": "3.0.1"
  }}
}}
"""


def _pnpm_manifest(package_manager: str, *, bom: bool = False) -> str:
    """Build a pnpm manifest declaring ``package_manager``, optionally BOM-prefixed."""
    manifest = _PNPM_MANIFEST.format(package_manager=package_manager)
    return f"\ufeff{manifest}" if bom else manifest


_UV_WORKSPACE_MEMBER_PYPROJECT = """\
[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.12"

[build-system]
# uv 0.13.15 embeds this backend, so a non-editable workspace install builds
# each member without downloading a build backend from the index.
requires = ["uv_build>=0.13.15,<0.14"]
build-backend = "uv_build"
"""

_UV_WORKSPACE_PROJECT_FILES: dict[str, str] = {
    # A virtual workspace root carries no project of its own; uv installs every
    # member by default, so the selections below narrow that set.
    "pyproject.toml": """\
[tool.uv.workspace]
members = ["member-a", "member-b"]
""",
    "uv.lock": """\
version = 1
revision = 5
requires-python = ">=3.12"

[manifest]
members = [
    "member-a",
    "member-b",
]

[[package]]
name = "member-a"
version = "0.1.0"
source = { editable = "member-a" }

[[package]]
name = "member-b"
version = "0.1.0"
source = { editable = "member-b" }
""",
    "member-a/pyproject.toml": _UV_WORKSPACE_MEMBER_PYPROJECT.format(name="member-a"),
    "member-b/pyproject.toml": _UV_WORKSPACE_MEMBER_PYPROJECT.format(name="member-b"),
}


def _write_uv_workspace_project(root: Path) -> Path:
    """Write an offline two-member virtual workspace with one module per member."""
    _write_project_files(root, _UV_WORKSPACE_PROJECT_FILES)
    for member, value in (("member-a", "a"), ("member-b", "b")):
        module = root / member / "src" / member.replace("-", "_") / "__init__.py"
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text(f'VALUE = "{value}"\n', encoding="utf-8")
    return root


def _write_project_files(root: Path, files: Mapping[str, str]) -> Path:
    """Write a project's lockfile inputs into ``root`` and return it."""
    root.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def _assert_pnpm_lockfile_install(
    built_tag: str,
    *,
    home: str,
    absent_paths: Sequence[str] = ("/app/package.json", "/app/pnpm-lock.yaml"),
) -> None:
    """Assert a real pnpm lockfile install is usable and keeps its store out of the image.

    ``absent_paths`` names the project files the build bind-mounted, which must
    never enter the image layer. A project whose manifest the image legitimately
    carries passes only the mounted paths.
    """
    installed = _docker_run(
        built_tag,
        "sh",
        "-c",
        "cd /app && node -e \"console.log(require('is-number')(42))\"",
        timeout=60,
    )
    assert installed.returncode == 0, installed.stderr.decode(errors="replace")
    assert installed.stdout.decode().strip() == "true"

    # --prod ran without the devDependencies from the same lockfile.
    dev_dependency = _docker_run(built_tag, "sh", "-c", "cd /app && node -e \"require('is-odd')\"")
    assert dev_dependency.returncode != 0
    assert "Cannot find module 'is-odd'" in dev_dependency.stderr.decode(errors="replace")

    version = _docker_run(built_tag, "pnpm", "--version", timeout=60)
    assert version.returncode == 0, version.stderr.decode(errors="replace")
    assert version.stdout.decode().strip() == "9.12.3"

    # The store and pnpm's registry metadata cache live only in BuildKit cache
    # mounts, never under PNPM_HOME or the active home, npm's bootstrap cache
    # stays in its own mount, and the bind-mounted project files never enter the
    # image.
    leftovers = [
        f"test ! -e {home}/.local/share/pnpm/store",
        "test ! -e /opt/pnpm/store",
        f'test ! -e {home}/.cache/pnpm || test -z "$(ls -A {home}/.cache/pnpm)"',
        f"test ! -e {home}/.npm/_cacache",
        *(f"test ! -e {path}" for path in absent_paths),
    ]
    leftover = _docker_run(built_tag, "sh", "-c", " && ".join(leftovers))
    assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")


class TestLockfileDependencyLayers:
    """Real BuildKit builds for the lockfile-driven ``uv`` and ``pnpm`` run layers."""

    @pytest.mark.asyncio
    async def test_uv_sync_installs_locked_dependencies_from_bind_mounted_lockfiles(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _UV_SYNC_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.15"), "/uv", "/usr/local/bin/uv"
            )
            .env({"UV_PYTHON_DOWNLOADS": "never"})
            .workdir("/app")
            .uv_sync(
                no_dev=True,
                no_install_project=True,
                compile_bytecode=True,
                mounts=[
                    BindMount("/app/pyproject.toml", source=str(project / "pyproject.toml")),
                    BindMount("/app/uv.lock", source=str(project / "uv.lock")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/app/.venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # --no-dev left the project's dev dependency group out of the environment.
        dev_group = _docker_run(built.tag, "/app/.venv/bin/python", "-c", "import iniconfig")
        assert dev_group.returncode != 0
        assert "ModuleNotFoundError" in dev_group.stderr.decode(errors="replace")

        # --compile-bytecode wrote bytecode beside the installed module.
        compiled = _docker_run(built.tag, "find", "/app/.venv", "-name", "six*.pyc")
        assert compiled.returncode == 0, compiled.stderr.decode(errors="replace")
        assert compiled.stdout.strip()

        # The bind-mounted project files and the uv cache stay out of the image layer.
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test ! -e /app/pyproject.toml && test ! -e /app/uv.lock && test ! -e /root/.cache/uv",
        )
        assert leftover.returncode == 0, leftover.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_active_installs_into_the_existing_virtual_environment(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # The venv setup mirrors what add_python() emits for its /opt/venv.
        project = _write_project_files(tmp_path / "project", _UV_SYNC_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.15"), "/uv", "/usr/local/bin/uv"
            )
            .env({"UV_PYTHON_DOWNLOADS": "never", "VIRTUAL_ENV": "/opt/venv"})
            .run_commands("/usr/local/bin/python -m venv /opt/venv")
            .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
            .workdir("/app")
            .uv_sync(active=True, no_dev=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync-active"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/opt/venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # The sync targeted the active environment instead of creating a project .venv.
        project_venv = _docker_run(built.tag, "test", "-e", "/app/.venv")
        assert project_venv.returncode == 1, project_venv.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_locked_false_overrides_env_lock_flags_and_cache_dir(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        # Omit uv.lock so UV_LOCKED=1 or UV_FROZEN=1 would fail unless
        # locked=False emits explicit --no-locked --no-frozen flags.
        project = _write_project_files(
            tmp_path / "project",
            {"pyproject.toml": _UV_SYNC_PROJECT_FILES["pyproject.toml"]},
        )
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .copy_from_image(
                _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.15"), "/uv", "/usr/local/bin/uv"
            )
            .env(
                {
                    "UV_PYTHON_DOWNLOADS": "never",
                    "UV_LOCKED": "1",
                    "UV_FROZEN": "1",
                    "UV_CACHE_DIR": "/tmp/custom-uv-cache",
                }
            )
            .copy("pyproject.toml", "/app/", context_dir=str(project))
            .workdir("/app")
            .uv_sync(locked=False, no_dev=True, no_install_project=True)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-uv-sync-editable"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        installed = _docker_run(
            built.tag,
            "/app/.venv/bin/python",
            "-c",
            "import six; print(six.__version__)",
            timeout=60,
        )
        assert installed.returncode == 0, installed.stderr.decode(errors="replace")
        assert installed.stdout.decode().strip() == "1.17.0"

        # Editable sync wrote uv.lock, and explicit --cache-dir kept both the
        # overridden UV_CACHE_DIR and /root/.cache/uv out of the image layer.
        cache_check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "test -s /app/uv.lock && test ! -e /tmp/custom-uv-cache && test ! -e /root/.cache/uv",
        )
        assert cache_check.returncode == 0, cache_check.stderr.decode(errors="replace")

    @pytest.mark.asyncio
    async def test_uv_sync_no_cache_rebuilds_a_local_package_after_the_source_changes(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """An uncached second sync rebuilds fresh source where a cached control stays stale."""
        from containerspec import ImageSpec

        project = _write_uv_local_project(tmp_path / "project", value="v1")
        # One builder for all three builds so later builds see the primer's
        # BuildKit layer and cache-mount content.
        backend = _default_buildkit_backend()
        repository = docker_tag_factory("containerspec-test-uv-sync-no-cache")

        def two_stage_spec(*, no_cache: bool) -> ImageSpec:
            return (
                ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
                .copy_from_image(
                    _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.15"),
                    "/uv",
                    "/usr/local/bin/uv",
                )
                .env({"UV_PYTHON_DOWNLOADS": "never"})
                .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
                .workdir("/app")
                .uv_sync(no_dev=True, no_install_project=True, no_editable=True)
                .copy("demo", "/app/demo", context_dir=str(project))
                .uv_sync(no_dev=True, no_editable=True, no_cache=no_cache)
                .entrypoint([])
            )

        def imported_package(tag: str) -> tuple[str, str, str]:
            result = _docker_run(
                tag,
                "sh",
                "-c",
                "cd /tmp && /app/.venv/bin/python -c "
                '"import demo, six; print(demo.VALUE, six.__version__, demo.__file__)"',
                timeout=60,
            )
            _require_docker_ok(result, action=f"import demo from {tag}")
            value, version, location = result.stdout.decode().strip().split()
            return value, version, location

        def sync_commands(tag: str) -> list[str]:
            """The image's recorded ``uv sync`` commands, newest layer first."""
            history = _docker("history", "--no-trunc", "--format", "{{.CreatedBy}}", tag)
            _require_docker_ok(history, action=f"docker history {tag}")
            return [
                line
                for line in history.stdout.decode(errors="replace").splitlines()
                if "uv sync" in line
            ]

        # Build #1 (primer): populate /root/.cache/uv with a v1 wheel.
        primer = await two_stage_spec(no_cache=False).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        primer_value, primer_version, primer_location = imported_package(primer.tag)
        assert (primer_value, primer_version) == ("v1", "1.17.0")
        assert primer_location.startswith("/app/.venv/")

        # Change only the package source while manifests stay untouched.
        (project / "demo" / "__init__.py").write_text('VALUE = "v2"\n', encoding="utf-8")

        # Build #2 (cached control): the new v2 source is copied into /app/demo,
        # yet the cached second sync silently reinstalls the stale v1 wheel.
        cached_control = await two_stage_spec(no_cache=False).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        copied_source = _docker_run(cached_control.tag, "cat", "/app/demo/__init__.py")
        _require_docker_ok(copied_source, action=f"read copied source in {cached_control.tag}")
        assert copied_source.stdout.decode().strip() == 'VALUE = "v2"'
        control_value, control_version, control_location = imported_package(cached_control.tag)
        assert (control_value, control_version) == ("v1", "1.17.0")
        assert control_location.startswith("/app/.venv/")

        # Build #3 (treatment): no_cache=True bypasses the cached wheel and
        # installs the fresh v2 source while keeping stage-1 dependencies.
        rebuilt = await two_stage_spec(no_cache=True).build(
            repository, backend=backend, syntax=_pin_e2e_syntax()
        )
        value, version, location = imported_package(rebuilt.tag)
        assert (value, version) == ("v2", "1.17.0")
        assert location.startswith("/app/.venv/")
        rebuilt_syncs = sync_commands(rebuilt.tag)
        assert rebuilt_syncs, "the rebuilt image records no uv sync command"
        assert "--no-cache" in rebuilt_syncs[0]
        assert any("--cache-dir" in line for line in rebuilt_syncs[1:])
        uncached = _docker_run(rebuilt.tag, "sh", "-c", "test ! -e /root/.cache/uv")
        _require_docker_ok(uncached, action=f"verify /root/.cache/uv absent in {rebuilt.tag}")

    @pytest.mark.asyncio
    async def test_uv_sync_workspace_selection_installs_only_the_selected_members(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """``package=`` narrows a virtual-root workspace sync to one member; ``all_packages=True`` installs every member."""
        from containerspec import ImageSpec

        project = _write_uv_workspace_project(tmp_path / "project")

        def workspace_spec(*, all_packages: bool) -> ImageSpec:
            package = None if all_packages else "member-a"
            return (
                ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
                .copy_from_image(
                    _pin_e2e_image("ghcr.io/astral-sh/uv:0.13.15"),
                    "/uv",
                    "/usr/local/bin/uv",
                )
                .env({"UV_PYTHON_DOWNLOADS": "never", "UV_OFFLINE": "1"})
                .copy(("pyproject.toml", "uv.lock"), "/app/", context_dir=str(project))
                .copy(
                    "member-a/pyproject.toml",
                    "/app/member-a/pyproject.toml",
                    context_dir=str(project),
                )
                .copy(
                    "member-b/pyproject.toml",
                    "/app/member-b/pyproject.toml",
                    context_dir=str(project),
                )
                .workdir("/app")
                # Dependency-only sync: no workspace member is installed yet.
                .uv_sync(
                    no_dev=True,
                    no_install_workspace=True,
                    package=package,
                    all_packages=all_packages,
                )
                .copy("member-a/src", "/app/member-a/src", context_dir=str(project))
                .copy("member-b/src", "/app/member-b/src", context_dir=str(project))
                # Non-editable sync: build wheels for the selected members only.
                .uv_sync(
                    no_dev=True,
                    no_editable=True,
                    no_cache=True,
                    package=package,
                    all_packages=all_packages,
                )
                .entrypoint([])
            )

        def import_member(tag: str, module: str) -> subprocess.CompletedProcess[bytes]:
            # /tmp keeps the copied source trees off sys.path; reporting __file__
            # distinguishes a wheel in the venv from an editable source install.
            return _docker_run(
                tag,
                "sh",
                "-c",
                f"cd /tmp && /app/.venv/bin/python -c "
                f"'import {module}; print({module}.VALUE, {module}.__file__)'",
                timeout=60,
            )

        selected = await workspace_spec(all_packages=False).build(
            docker_tag_factory("containerspec-test-uv-sync-workspace-package"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        chosen = import_member(selected.tag, "member_a")
        _require_docker_ok(chosen, action=f"import member_a from {selected.tag}")
        chosen_value, chosen_location = chosen.stdout.decode().split()
        assert chosen_value == "a"
        assert chosen_location.startswith("/app/.venv/")
        unselected = import_member(selected.tag, "member_b")
        assert unselected.returncode != 0
        assert "No module named 'member_b'" in unselected.stderr.decode(errors="replace")

        every = await workspace_spec(all_packages=True).build(
            docker_tag_factory("containerspec-test-uv-sync-workspace-all-packages"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        for module, value in (("member_a", "a"), ("member_b", "b")):
            installed = import_member(every.tag, module)
            _require_docker_ok(installed, action=f"import {module} from {every.tag}")
            installed_value, installed_location = installed.stdout.decode().split()
            assert installed_value == value
            assert installed_location.startswith("/app/.venv/")

    @pytest.mark.asyncio
    async def test_pnpm_setup_and_pnpm_install_lockfile_install_prod_dependencies_as_root(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _PNPM_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .pnpm_setup(pnpm_version="9.12.3")
            .pnpm_install_lockfile(
                prod=True,
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-lockfile-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        _assert_pnpm_lockfile_install(built.tag, home="/root")

    @pytest.mark.asyncio
    async def test_pnpm_setup_and_pnpm_install_lockfile_install_prod_dependencies_as_non_root(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _PNPM_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .run_commands("install -d -o 1000 -g 1000 /app")
            .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
            .pnpm_setup(pnpm_version="9.12.3")
            .pnpm_install_lockfile(
                prod=True,
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-lockfile-non-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # A non-root pnpm_setup() lands under the reused account's prefix, and the
        # install that follows writes an app-owned node_modules tree as uid 1000.
        launcher = _docker_run(built.tag, "test", "-x", "/home/node/.local/bin/pnpm")
        assert launcher.returncode == 0, launcher.stderr.decode(errors="replace")
        _assert_pnpm_lockfile_install(built.tag, home="/home/node")
        cache_owner = _docker_run(built.tag, "stat", "-c", "%u:%g", "/home/node/.cache")
        assert cache_owner.returncode == 0, cache_owner.stderr.decode(errors="replace")
        assert cache_owner.stdout.decode().strip() == "1000:1000"
        node_modules_owner = _docker_run(built.tag, "stat", "-c", "%u", "/app/node_modules")
        assert node_modules_owner.returncode == 0, node_modules_owner.stderr.decode(
            errors="replace"
        )
        assert node_modules_owner.stdout.decode().strip() == "1000"

    @pytest.mark.asyncio
    async def test_pnpm_install_lockfile_shares_an_explicit_store_dir_with_a_later_run(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, BuildKitBackend, CacheMount, ImageSpec

        project = _write_project_files(tmp_path / "project", _PNPM_PROJECT_FILES)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .run_commands("install -d -o 1000 -g 1000 /app")
            .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
            .pnpm_setup(pnpm_version="9.12.3")
            .pnpm_install_lockfile(
                prod=True,
                store_dir="/pnpm/store",
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            # The install populates the mounted metadata cache, so a fresh mount of
            # the same target must already hold files before the offline reinstall.
            .run_commands(
                'test -n "$(find /home/node/.cache/pnpm -type f -print -quit)"',
                mounts=[CacheMount("/home/node/.cache/pnpm")],
            )
            .run_commands(
                "rm -rf node_modules && pnpm install --offline --prod "
                "--frozen-lockfile --store-dir=/pnpm/store",
                mounts=[
                    CacheMount("/pnpm/store"),
                    CacheMount("/home/node/.cache/pnpm"),
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                ],
            )
            .run_commands(
                "pnpm run build",
                mounts=[BindMount("/app/package.json", source=str(project / "package.json"))],
            )
            .entrypoint([])
        )
        # A fresh builder starts with empty cache mounts, so the offline reinstall
        # can only succeed from the store the install layer wrote.
        with _temporary_buildx_container_builder() as builder:
            built = await spec.build(
                docker_tag_factory("containerspec-test-pnpm-lockfile-store-dir"),
                backend=BuildKitBackend(builder=builder),
                syntax=_pin_e2e_syntax(),
            )

        # The install recorded the shared store, so the later RUN naming the same
        # store neither trips ERR_PNPM_UNEXPECTED_STORE nor hits EACCES creating it.
        modules = _docker_run(built.tag, "cat", "/app/node_modules/.modules.yaml")
        _require_docker_ok(modules, action=f"read node_modules metadata in {built.tag}")
        store_lines = [
            line.strip()
            for line in modules.stdout.decode(errors="replace").splitlines()
            if line.strip().startswith("storeDir:")
        ]
        assert len(store_lines) == 1, store_lines
        recorded_store = store_lines[0].removeprefix("storeDir: ")
        assert recorded_store == "/pnpm/store" or recorded_store.startswith("/pnpm/store/")

        # The build script ran the installed dependency and recorded its result.
        proof = _docker_run(built.tag, "cat", "/app/build-proof")
        _require_docker_ok(proof, action=f"read the run build proof in {built.tag}")
        assert proof.stdout.decode().strip() == "true"

        _assert_pnpm_lockfile_install(built.tag, home="/home/node")

        # The store only ever lived in the cache mount, never in the image layer.
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            'test ! -e /pnpm/store || test -z "$(ls -A /pnpm/store)"',
        )
        _require_docker_ok(leftover, action=f"verify the store stayed out of {built.tag}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "store_dir",
        [
            pytest.param(None, id="home-store"),
            pytest.param("/pnpm/store", id="explicit-store"),
        ],
    )
    async def test_pnpm_install_lockfile_keeps_dependencies_importable_when_workspace_enables_global_virtual_store(
        self,
        store_dir: str | None,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """Mounted stores disable pnpm's global virtual store so ``node_modules`` never dangles."""
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(
            tmp_path / "project",
            {
                **_PNPM_PROJECT_FILES,
                "pnpm-workspace.yaml": "enableGlobalVirtualStore: true\n",
            },
        )
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .run_commands("install -d -o 1000 -g 1000 /app")
            .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
            .pnpm_setup(pnpm_version="12.29.0")
            .pnpm_install_lockfile(
                prod=True,
                store_dir=store_dir,
                mounts=[
                    BindMount("/app/package.json", source=str(project / "package.json")),
                    BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml")),
                    BindMount(
                        "/app/pnpm-workspace.yaml", source=str(project / "pnpm-workspace.yaml")
                    ),
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-lockfile-gvs"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # Once the BuildKit cache mount unmounts, dependencies must still resolve
        # inside /app/node_modules rather than dangling into the store path.
        installed = _docker_run(
            built.tag,
            "sh",
            "-c",
            "cd /app && node -e \"console.log(require('is-number')(42))\"",
            timeout=60,
        )
        _require_docker_ok(installed, action=f"import is-number in {built.tag}")
        assert installed.stdout.decode().strip() == "true"

        store_path = store_dir or "/home/node/.local/share/pnpm/store"
        leftover = _docker_run(
            built.tag,
            "sh",
            "-c",
            f'test ! -e {store_path} || test -z "$(ls -A {store_path})"',
        )
        _require_docker_ok(leftover, action=f"verify {store_path} stayed out of {built.tag}")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_non_root", [False, True], ids=["root", "non-root"])
    async def test_pnpm_setup_places_global_cli_binaries_on_path(
        self,
        as_non_root: bool,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        cli_dir = tmp_path / "demo-cli"
        bin_dir = cli_dir / "bin"
        bin_dir.mkdir(parents=True)
        (cli_dir / "package.json").write_text(
            '{"name": "demo-cli", "version": "1.0.0", "bin": {"demo-cli": "bin/demo-cli.js"}}\n',
            encoding="utf-8",
        )
        cli_script = bin_dir / "demo-cli.js"
        cli_script.write_text(
            '#!/usr/bin/env node\nconsole.log("demo-cli-ok");\n', encoding="utf-8"
        )
        cli_script.chmod(0o755)

        spec = ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
        if as_non_root:
            spec = spec.user(uid=1000, gid=1000, name="node", on_conflict="reuse")
        spec = (
            spec.pnpm_setup(pnpm_version="9.12.3")
            .copy(
                str(cli_dir),
                "/tmp/demo-cli",
                chown="1000:1000" if as_non_root else None,
            )
            .run_commands("pnpm add -g /tmp/demo-cli")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-setup-global-path"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # pnpm 9.x installs global binaries directly into PNPM_HOME rather than
        # PNPM_HOME/bin, so resolving `demo-cli` via PATH proves PNPM_HOME is exposed.
        ran = _docker_run(built.tag, "demo-cli", timeout=60)
        assert ran.returncode == 0, ran.stderr.decode(errors="replace")
        assert ran.stdout.decode().strip() == "demo-cli-ok"


class TestPnpmManifestBootstrap:
    """``pnpm_setup(package_json=...)`` derives its release from an image-local manifest."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("as_non_root", "integrity"),
        [
            pytest.param(False, f"+sha256.{_PNPM_SHA256}", id="root-sha256"),
            pytest.param(True, f"+sha512.{_PNPM_SHA512}", id="non-root-sha512"),
        ],
    )
    async def test_installs_the_release_declared_by_the_container_package_json(
        self,
        as_non_root: bool,
        integrity: str,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import BindMount, ImageSpec

        project = _write_project_files(
            tmp_path / "project",
            {
                "package.json": _pnpm_manifest(f"pnpm@9.12.3{integrity}", bom=True),
                "pnpm-lock.yaml": _PNPM_PROJECT_FILES["pnpm-lock.yaml"],
            },
        )
        home = "/home/node" if as_non_root else "/root"
        spec = ImageSpec.from_registry(_pin_e2e_image("node:22-slim")).workdir("/app")
        if as_non_root:
            spec = spec.run_commands("install -d -o 1000 -g 1000 /app").user(
                uid=1000, gid=1000, name="node", on_conflict="reuse"
            )
        spec = (
            spec.copy("package.json", "/app/package.json", context_dir=str(project))
            .pnpm_setup(package_json="/app/package.json" if as_non_root else "package.json")
            .pnpm_install_lockfile(
                prod=True,
                mounts=[BindMount("/app/pnpm-lock.yaml", source=str(project / "pnpm-lock.yaml"))],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-package-json"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # The manifest the image carries is the only source of the release, and
        # the install that follows runs on the binary it produced.
        _assert_pnpm_lockfile_install(built.tag, home=home, absent_paths=("/app/pnpm-lock.yaml",))

    @pytest.mark.asyncio
    async def test_package_json_bootstrap_supports_node26_package_manager_configuration(
        self,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        # Put a different pnpm release in WORKDIR's package.json while deriving
        # from /srv/package.json so the bootstrap probe genuinely depends on
        # suppressing image-level packageManager enforcement.
        project = _write_project_files(
            tmp_path / "project",
            {
                "workdir-package.json": _pnpm_manifest("pnpm@10.0.0"),
                "service-package.json": _pnpm_manifest(f"pnpm@9.12.3+sha256.{_PNPM_SHA256}"),
            },
        )
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:26-slim"))
            .workdir("/app")
            .copy("workdir-package.json", "/app/package.json", context_dir=str(project))
            .copy("service-package.json", "/srv/package.json", context_dir=str(project))
            .env(
                {
                    "npm_config_manage_package_manager_versions": "true",
                    "pnpm_config_pm_on_fail": "error",
                }
            )
            .pnpm_setup(package_json="/srv/package.json")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-pnpm-package-json-node26"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        version = _docker_run(built.tag, "sh", "-c", "cd /srv && pnpm --version", timeout=60)
        assert version.returncode == 0, version.stderr.decode(errors="replace")
        assert version.stdout.decode().strip() == "9.12.3"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("manifest", "expected"),
        [
            pytest.param(None, "cannot read package.json", id="unreadable-file"),
            pytest.param(
                '{"packageManager": "pnpm@https://registry-user:registry-token@example.test", }',
                "invalid JSON",
                id="malformed-json",
            ),
            pytest.param("[]", "expected a JSON object", id="non-object-manifest"),
            pytest.param(
                '{"name": "app"}',
                "expected a string packageManager field",
                id="missing-package-manager",
            ),
            pytest.param(
                '{"packageManager": 9}',
                "expected a string packageManager field",
                id="non-string-package-manager",
            ),
            pytest.param(
                '{"packageManager": "yarn@1.22.22"}',
                "unsupported packageManager",
                id="other-package-manager",
            ),
            pytest.param(
                '{"packageManager": "pnpm@^9.12.3"}',
                "unsupported packageManager",
                id="version-range",
            ),
            pytest.param(
                '{"packageManager": "pnpm@latest"}',
                "unsupported packageManager",
                id="dist-tag",
            ),
            pytest.param(
                '{"packageManager": "pnpm@09.12.3"}',
                "unsupported packageManager",
                id="leading-zero-version",
            ),
            pytest.param(
                '{"packageManager": "pnpm@https://example.com/pnpm-9.12.3.tgz"}',
                "unsupported packageManager",
                id="tarball-url",
            ),
            pytest.param(
                '{"packageManager": '
                '"pnpm@https://registry-user:registry-token@example.test/pnpm-9.12.3.tgz"}',
                "unsupported packageManager",
                id="url-credentials",
            ),
            pytest.param(
                '{"packageManager": "pnpm@9.12.3+build.1"}',
                "unsupported packageManager",
                id="arbitrary-build-metadata",
            ),
            pytest.param(
                '{"packageManager": "pnpm@9.12.3+sha256.' + "a" * 63 + '"}',
                "unsupported packageManager",
                id="short-integrity",
            ),
            pytest.param(
                '{"packageManager": "pnpm@9.12.3+sha256.' + "A" * 64 + '"}',
                "unsupported packageManager",
                id="uppercase-integrity",
            ),
            pytest.param(
                '{"packageManager": "pnpm@9.12.3\\n"}',
                "unsupported packageManager",
                id="trailing-newline",
            ),
        ],
    )
    async def test_rejects_a_container_package_json_that_does_not_pin_an_exact_release(
        self,
        manifest: str | None,
        expected: str,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        project_files = {"npm": _INVALID_MANIFEST_NPM}
        if manifest is not None:
            project_files["package.json"] = manifest
        project = _write_project_files(tmp_path / "project", project_files)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .workdir("/app")
            .copy("npm", "/tmp/manifest-bin/npm", context_dir=str(project), chmod="0755")
            .env({"PATH": "/tmp/manifest-bin:$PATH"}, expand=True)
        )
        if manifest is not None:
            spec = spec.copy("package.json", "/app/package.json", context_dir=str(project))
        spec = spec.pnpm_setup(package_json="/app/package.json").entrypoint([])

        error = await _build_failing(
            spec, docker_tag_factory("containerspec-test-pnpm-package-json-rejected")
        )

        assert error.stderr is not None
        assert "pnpm_setup: /app/package.json: " in error.stderr
        assert expected in error.stderr
        assert _NPM_INVOCATION_MARKER not in error.stderr
        assert "registry-token" not in error.stderr

    @pytest.mark.asyncio
    @pytest.mark.parametrize("as_non_root", [False, True], ids=["root", "non-root"])
    async def test_package_json_rejects_an_installed_launcher_whose_version_does_not_match(
        self,
        as_non_root: bool,
        tmp_path: Path,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        project = _write_project_files(
            tmp_path / "project",
            {
                "package.json": _pnpm_manifest("pnpm@9.12.3"),
                "npm": _MISMATCHED_PNPM_NPM,
            },
        )
        spec = ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
        if as_non_root:
            spec = spec.user(uid=1000, gid=1000, name="node", on_conflict="reuse")
        spec = (
            spec.workdir("/app")
            .copy("package.json", "/app/package.json", context_dir=str(project))
            .copy("npm", "/tmp/manifest-bin/npm", context_dir=str(project), chmod="0755")
            .env({"PATH": "/tmp/manifest-bin:$PATH"}, expand=True)
            .pnpm_setup(package_json="/app/package.json")
            .entrypoint([])
        )

        error = await _build_failing(
            spec, docker_tag_factory("containerspec-test-pnpm-package-json-mismatched")
        )

        assert error.stderr is not None
        assert "pnpm_setup: /app/package.json: " in error.stderr
        assert 'reports "0.0.0", expected 9.12.3' in error.stderr
