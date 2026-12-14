"""Real Docker builds for user accounts, rootless execution, and home directories."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import pytest

from tests.integration.helpers import (
    _build_failing,
    _default_buildkit_backend,
    _docker_inspect,
    _docker_run,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _unlink_if_present,
)

if TYPE_CHECKING:
    from containerspec.distros import DistroName

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


class TestRootlessBuild:
    @pytest.mark.asyncio
    async def test_rootless_python_build_runs_as_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        """Build a rootless image: user 1000, chown HF_HOME, verify `whoami` returns the user."""
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .pip_install("httpx")
            .env({"HF_HOME": "/home/warden/.cache/huggingface"})
            .user(uid=1000, gid=1000, name="warden")
            .chown("/home/warden/.cache/huggingface")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-rootless"),
            syntax=_pin_e2e_syntax(),
        )
        tag = built.tag

        result = _docker_run(tag, "whoami", timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        assert b"warden" in result.stdout

        result2 = _docker_run(tag, "python", "-c", "import httpx; print('ok')", timeout=30)
        assert result2.returncode == 0, result2.stderr.decode()

        result3 = _docker_run(
            tag,
            "python",
            "-c",
            "import os; print(os.environ.get('HF_HOME')); os.makedirs(os.environ['HF_HOME'], exist_ok=True); print('writable')",
            timeout=30,
        )
        assert result3.returncode == 0, result3.stderr.decode()
        assert b"/home/warden/.cache/huggingface" in result3.stdout
        assert b"writable" in result3.stdout


class TestReusableAndSystemUserAccounts:
    """Real-Docker checks for reused (``on_conflict="reuse"``) and system accounts.

    Every case builds through ``ImageSpec.build()`` and the default BuildKit
    backend, then inspects the running image, so real shadow-utils and BusyBox
    behaviour, the emitted ``USER``/``ENV HOME`` directives, and ``BuiltImage``
    metadata are verified instead of the rendered Dockerfile.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "base",
        [
            pytest.param("node:22-slim", id="node"),
            pytest.param("ubuntu:24.04", id="ubuntu"),
        ],
    )
    async def test_default_user_creation_fails_closed_on_a_preoccupied_uid_gid(
        self, base: str, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base))
            .user(uid=1000, gid=1000, name="app")
            .entrypoint([])
        )
        error = await _build_failing(
            spec, docker_tag_factory("containerspec-test-user-uid-conflict")
        )

        assert error.stderr is not None
        assert "GID '1000' already exists" in error.stderr

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "existing_name", "existing_home"),
        [
            pytest.param("node:22-slim", "node", "/home/node", id="node"),
            pytest.param("ubuntu:24.04", "ubuntu", "/home/ubuntu", id="ubuntu"),
        ],
    )
    @pytest.mark.parametrize(
        "create_home",
        [
            pytest.param(True, id="create-home"),
            pytest.param(False, id="no-create-home"),
        ],
    )
    async def test_reusing_a_preoccupied_uid_gid_builds_a_runnable_account(
        self,
        base: str,
        existing_name: str,
        existing_home: str,
        create_home: bool,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base))
            .user(
                uid=1000,
                gid=1000,
                name="app",
                create_home=create_home,
                on_conflict="reuse",
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == ("/home/app/.cache/huggingface" if create_home else None)

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd 1000; getent group 1000',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "1000"
        assert lines[1] == "1000"
        assert lines[2] == "/home/app"
        passwd_fields = lines[3].split(":")
        assert passwd_fields[0] == existing_name
        assert passwd_fields[2:4] == ["1000", "1000"]
        assert passwd_fields[5] == existing_home
        group_fields = lines[4].split(":")
        assert group_fields[0] == existing_name
        assert group_fields[2] == "1000"

        if create_home:
            home_check = _docker_run(
                built.tag,
                "sh",
                "-c",
                "stat -c %u:%g /home/app && touch /home/app/writable "
                "&& ! getent passwd app && ! getent group app",
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout.decode().strip() == "1000:1000"
        else:
            home_check = _docker_run(
                built.tag,
                "sh",
                "-c",
                "test ! -e /home/app && ! getent passwd app && ! getent group app",
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout == b""

    @pytest.mark.asyncio
    async def test_busybox_reuses_an_existing_gid_under_its_group_name(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .user(uid=10001, gid=100, name="app", on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse-gid"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 10001
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; id -gn; printf "%s\\n" "$HOME"; getent passwd app; getent group 100',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "10001"
        assert lines[1] == "100"
        assert lines[2] == "users"
        assert lines[3] == "/home/app"
        passwd_fields = lines[4].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2:4] == ["10001", "100"]
        assert passwd_fields[5] == "/home/app"
        group_fields = lines[5].split(":")
        assert group_fields[0] == "users"
        assert group_fields[2] == "100"

        home_check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "stat -c %u:%g /home/app && touch /home/app/writable && ! getent group app",
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "10001:100"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "create_home", "home"),
        [
            pytest.param("python:3.12-slim", "debian", True, "/home/app", id="debian-create-home"),
            pytest.param(
                "python:3.12-slim", "debian", False, "/nonexistent", id="debian-no-create-home"
            ),
            pytest.param("alpine:3.20", "alpine", True, "/home/app", id="alpine-create-home"),
            pytest.param(
                "alpine:3.20", "alpine", False, "/nonexistent", id="alpine-no-create-home"
            ),
        ],
    )
    async def test_system_account_builds_with_real_system_tools(
        self,
        base: str,
        distro: DistroName,
        create_home: bool,
        home: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
            .user(uid=999, gid=998, name="app", system=True, create_home=create_home, home=home)
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-user"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 999
        assert built.hf_home == (f"{home}/.cache/huggingface" if create_home else None)

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd app; getent group app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "999"
        assert lines[1] == "998"
        assert lines[2] == home
        passwd_fields = lines[3].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2:4] == ["999", "998"]
        assert passwd_fields[5] == home
        group_fields = lines[4].split(":")
        assert group_fields[0] == "app"
        assert group_fields[2] == "998"

        if create_home:
            home_check = _docker_run(
                built.tag, "sh", "-c", f"stat -c %u:%g {home} && touch {home}/writable"
            )
            assert home_check.returncode == 0, home_check.stderr.decode()
            assert home_check.stdout.decode().strip() == "999:998"
        else:
            home_check = _docker_run(built.tag, "sh", "-c", f"test ! -e {home}")
            assert home_check.returncode == 0, home_check.stderr.decode()

    @pytest.mark.asyncio
    async def test_system_reuse_creates_a_fresh_system_account(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=999, gid=998, name="app", system=True, on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-reuse-new"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 999
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd app; getent group app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "999"
        assert lines[1] == "998"
        assert lines[2] == "/home/app"
        assert lines[3].split(":")[0] == "app"
        assert lines[3].split(":")[2:4] == ["999", "998"]
        assert lines[4].split(":")[0] == "app"
        assert lines[4].split(":")[2] == "998"

        home_check = _docker_run(
            built.tag, "sh", "-c", "stat -c %u:%g /home/app && touch /home/app/writable"
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "999:998"

    @pytest.mark.asyncio
    async def test_system_reuse_accepts_an_existing_regular_account(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .user(uid=1000, gid=1000, name="app", system=True, on_conflict="reuse")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-system-reuse-existing"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == "/home/app/.cache/huggingface"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; getent passwd 1000; ! getent passwd app',
        )
        assert identity.returncode == 0, identity.stderr.decode()
        lines = identity.stdout.decode().splitlines()
        assert lines[0] == "1000"
        assert lines[1] == "1000"
        assert lines[2] == "/home/app"
        assert lines[3].split(":")[0] == "node"
        assert lines[3].split(":")[5] == "/home/node"

        home_check = _docker_run(
            built.tag, "sh", "-c", "stat -c %u:%g /home/app && touch /home/app/writable"
        )
        assert home_check.returncode == 0, home_check.stderr.decode()
        assert home_check.stdout.decode().strip() == "1000:1000"

    @pytest.mark.asyncio
    async def test_deferred_reuse_activates_the_account_by_numeric_id(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("node:22-slim"))
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .env({"HOME": "/home/app"})
            .switch_user("1000:1000")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-user-reuse-deferred"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 1000
        assert built.hf_home == "/home/app/.cache/huggingface"

        result = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; printf "%s\\n" "$HOME"; stat -c %u:%g /home/app; '
            "touch /home/app/writable && echo writable && ! getent passwd app",
        )
        assert result.returncode == 0, result.stderr.decode()
        assert result.stdout.decode().splitlines() == [
            "1000",
            "1000",
            "/home/app",
            "1000:1000",
            "writable",
        ]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "uid", "gid", "name", "shell", "expected_error"),
        [
            pytest.param(
                "node:22-slim",
                None,
                1000,
                2000,
                "app",
                None,
                "user node already owns uid 1000 with gid 1000, but this spec requires gid 2000",
                id="uid-with-wrong-gid",
            ),
            pytest.param(
                "alpine:3.20",
                "alpine",
                406,
                100,
                "guest",
                None,
                "user guest already exists with uid 405, but this spec requires uid 406",
                id="name-with-wrong-uid",
            ),
            pytest.param(
                "node:22-slim",
                None,
                2000,
                2000,
                "node",
                None,
                "group node already exists with gid 1000, but this spec requires gid 2000",
                id="name-with-wrong-gid",
            ),
            pytest.param(
                "ubuntu:24.04",
                None,
                1000,
                1000,
                "app",
                "/bin/sh",
                "already owns uid 1000 with shell /bin/bash, but this spec requires shell /bin/sh",
                id="shell-mismatch",
            ),
        ],
    )
    async def test_reuse_fails_closed_on_an_existing_identity_conflict(
        self,
        base: str,
        distro: DistroName | None,
        uid: int,
        gid: int,
        name: str,
        shell: str | None,
        expected_error: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
            .user(uid=uid, gid=gid, name=name, shell=shell, on_conflict="reuse")
            .entrypoint([])
        )
        error = await _build_failing(spec, docker_tag_factory("containerspec-test-user-mismatch"))

        assert error.stderr is not None
        assert expected_error in error.stderr


class TestUserAccountCreation:
    """Account creation, custom home directories, and home/cache alignment."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_user_creation_is_idempotent_and_fails_loudly_on_uid_conflict(
        self, base: str, distro: DistroName, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BuildError, ImageSpec

        pinned_base = _pin_e2e_image(base)
        syntax = _pin_e2e_syntax()
        idempotent_spec = (
            ImageSpec.from_registry(pinned_base, distro=distro)
            .user(uid=1050, gid=1050, name="app")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="app")
            .entrypoint([])
        )
        built = await idempotent_spec.build(
            docker_tag_factory(f"containerspec-test-user-idem-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        id_result = _docker_run(built.tag, "sh", "-c", "id -u && id -g && test -d /home/app")
        assert id_result.returncode == 0, id_result.stderr.decode()
        assert id_result.stdout.decode().splitlines() == ["1050", "1050"]

        conflict_spec = (
            ImageSpec.from_registry(pinned_base, distro=distro)
            .user(uid=1050, gid=1050, name="first")
            .switch_user("root")
            .user(uid=1050, gid=1050, name="second")
            .entrypoint([])
        )
        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await conflict_spec.build(
                    docker_tag_factory(f"containerspec-test-user-conflict-{distro}"),
                    backend=_default_buildkit_backend(),
                    syntax=syntax,
                )
            saved_path = exc_info.value.dockerfile_path
            cause = exc_info.value.__cause__
            assert isinstance(cause, BuildError)
            assert cause.stderr and "1050" in cause.stderr
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro", "nologin_shell", "conflict_stderr"),
        [
            pytest.param(
                "debian:bookworm-slim",
                "debian",
                "/usr/sbin/nologin",
                "already exists",
                id="debian",
            ),
            pytest.param("alpine:3.20", "alpine", "/sbin/nologin", "in use", id="alpine"),
        ],
    )
    async def test_hardened_user_idempotency_and_conflict_detection(
        self,
        base: str,
        distro: DistroName,
        nologin_shell: str,
        conflict_stderr: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import BuildError, ImageSpec

        base_spec = ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
        syntax = _pin_e2e_syntax()
        created = base_spec.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/nonexistent",
            shell=nologin_shell,
        ).switch_user("root")
        idempotent_spec = created.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/nonexistent",
            shell=nologin_shell,
        ).entrypoint([])
        built = await idempotent_spec.build(
            docker_tag_factory(f"containerspec-test-hardened-user-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        check = _docker_run(
            built.tag,
            "sh",
            "-c",
            "id -u && id -g && getent passwd app && test ! -d /nonexistent",
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode()
        lines = check.stdout.decode().splitlines()
        assert lines[0] == "10001"
        assert lines[1] == "10001"
        passwd_fields = lines[2].split(":")
        assert passwd_fields[0] == "app"
        assert passwd_fields[2] == "10001"
        assert passwd_fields[3] == "10001"
        assert passwd_fields[5] == "/nonexistent"
        assert passwd_fields[6] == nologin_shell

        conflict_spec = created.user(
            uid=10001,
            gid=10001,
            name="app",
            create_home=False,
            home="/var/lib/app",
            shell=nologin_shell,
        ).entrypoint([])
        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await conflict_spec.build(
                    docker_tag_factory(f"containerspec-test-hardened-conflict-{distro}"),
                    backend=_default_buildkit_backend(),
                    syntax=syntax,
                )
            saved_path = exc_info.value.dockerfile_path
            cause = exc_info.value.__cause__
            assert isinstance(cause, BuildError)
            assert cause.stderr is not None and conflict_stderr in cause.stderr
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_custom_home_create_home_nested_and_preexisting_dir(
        self, base: str, distro: DistroName, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        base_spec = ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
        syntax = _pin_e2e_syntax()

        nested_spec = (
            base_spec.user(uid=10001, gid=10001, name="app", create_home=True, home="/srv/app/data")
            .switch_user("root")
            .user(uid=10001, gid=10001, name="app", create_home=True, home="/srv/app/data")
            .entrypoint([])
        )
        nested_built = await nested_spec.build(
            docker_tag_factory(f"containerspec-test-nested-home-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        nested_check = _docker_run(
            nested_built.tag,
            "sh",
            "-c",
            "test -d /srv/app/data "
            "&& stat -c %u:%g /srv/app/data "
            "&& touch /srv/app/data/write-ok "
            '&& printf "%s\\n" "$HOME"',
            timeout=30,
        )
        assert nested_check.returncode == 0, nested_check.stderr.decode()
        nested_lines = nested_check.stdout.decode().splitlines()
        assert nested_lines == ["10001:10001", "/srv/app/data"]

        preexisting_spec = (
            base_spec.run_commands("mkdir -p /var/lib/app")
            .user(uid=10001, gid=10001, name="app", create_home=True, home="/var/lib/app")
            .entrypoint([])
        )
        preexisting_built = await preexisting_spec.build(
            docker_tag_factory(f"containerspec-test-preexisting-home-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        preexisting_check = _docker_run(
            preexisting_built.tag,
            "sh",
            "-c",
            "stat -c %u:%g /var/lib/app && touch /var/lib/app/write-ok",
            timeout=30,
        )
        assert preexisting_check.returncode == 0, preexisting_check.stderr.decode()
        assert preexisting_check.stdout.decode().strip() == "10001:10001"

    @pytest.mark.asyncio
    async def test_env_home_aligns_cache_mount_hf_home_and_runtime_home(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .add_python("3.12")
            .env({"HOME": "/srv/app"})
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        df = spec.to_dockerfile()
        assert "--mount=type=cache,target=/srv/app/.cache/uv,sharing=locked [" in df

        built = await spec.build(
            docker_tag_factory("containerspec-test-env-home-root"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        assert built.hf_home == "/srv/app/.cache/huggingface"
        check = _docker_run(
            built.tag,
            "python",
            "-c",
            "import os, packaging; print(os.environ['HOME'], packaging.__name__)",
            timeout=60,
        )
        assert check.returncode == 0, check.stderr.decode()
        assert check.stdout.decode().strip() == "/srv/app packaging"

    @pytest.mark.asyncio
    async def test_hardened_user_uv_pip_install_no_home_and_provisioned_home(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        python_base = ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
        syntax = _pin_e2e_syntax()
        with_python = python_base.add_python("3.12")
        no_home_spec = (
            with_python.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/nonexistent",
                shell="/usr/sbin/nologin",
            )
            .chown("/opt/venv")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        no_home_built = await no_home_spec.build(
            docker_tag_factory("containerspec-test-hardened-no-home-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert no_home_built.hf_home is None
        no_home_check = _docker_run(
            no_home_built.tag,
            "sh",
            "-c",
            "test ! -d /nonexistent && python -c \"import os, packaging; print(os.environ['HOME'], packaging.__name__)\"",
            timeout=60,
        )
        assert no_home_check.returncode == 0, no_home_check.stderr.decode()
        assert no_home_check.stdout.decode().strip() == "/nonexistent packaging"

        provisioned_spec = (
            python_base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/var/lib/app",
                shell="/usr/sbin/nologin",
            )
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        provisioned_built = await provisioned_spec.build(
            docker_tag_factory("containerspec-test-hardened-provisioned-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert provisioned_built.hf_home == "/var/lib/app/.cache/huggingface"
        provisioned_check = _docker_run(
            provisioned_built.tag,
            "python",
            "-c",
            "import os, sys, packaging; print(os.environ['HOME'], sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert provisioned_check.returncode == 0, provisioned_check.stderr.decode()
        assert (
            provisioned_check.stdout.decode().strip() == "/var/lib/app /var/lib/app/.venv packaging"
        )

        env_home_spec = (
            python_base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                uid=10001,
                gid=10001,
                name="app",
                create_home=False,
                home="/nonexistent",
                shell="/usr/sbin/nologin",
            )
            .env({"HOME": "/var/lib/app"})
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .add_python("3.12")
            .uv_pip_install("packaging")
            .entrypoint([])
        )
        env_home_built = await env_home_spec.build(
            docker_tag_factory("containerspec-test-hardened-env-home-uv"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        assert env_home_built.hf_home == "/var/lib/app/.cache/huggingface"
        env_home_check = _docker_run(
            env_home_built.tag,
            "python",
            "-c",
            "import os, sys, packaging; print(os.environ['HOME'], sys.prefix, packaging.__name__)",
            timeout=60,
        )
        assert env_home_check.returncode == 0, env_home_check.stderr.decode()
        assert env_home_check.stdout.decode().strip() == "/var/lib/app /var/lib/app/.venv packaging"


class TestNamedUserSwitching:
    """``switch="name"`` records the account name while ownership stays numeric."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("base", "distro"),
        [
            pytest.param("debian:bookworm-slim", "debian", id="debian"),
            pytest.param("alpine:3.20", "alpine", id="alpine"),
        ],
    )
    async def test_named_user_survives_a_child_stage_chown_and_cache_mount(
        self, base: str, distro: DistroName, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import CacheMount, ImageSpec

        parent = (
            ImageSpec.from_registry(_pin_e2e_image(base), distro=distro)
            .user(uid=999, gid=998, name="appuser", system=True, switch="name")
            .with_stage("parent")
        )
        spec = (
            ImageSpec.from_stage(parent)
            .run_commands("true", mounts=[CacheMount("/var/cache/app")])
            .chown("/data")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-named-user-{distro}"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        assert built.uid == 999
        config = _docker_inspect(built.tag, timeout=30)[0]["Config"]
        assert isinstance(config, dict)
        assert config["User"] == "appuser"

        identity = _docker_run(
            built.tag,
            "sh",
            "-c",
            'id -u; id -g; id -un; id -gn; stat -c "%u:%g" /data',
            timeout=30,
        )
        assert identity.returncode == 0, identity.stderr.decode()
        assert identity.stdout.decode().splitlines() == [
            "999",
            "998",
            "appuser",
            "appuser",
            "999:998",
        ]
