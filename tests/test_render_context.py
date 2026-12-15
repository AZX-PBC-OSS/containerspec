from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest

from containerspec import Arg, CacheMount, Env, ImageSpec, SecretMount, SpecValidationError
from containerspec.layers import AddPython, PnpmSetup, SystemUpdate, UvPipInstall
from containerspec.renderers import RenderContext, build_render_context


class TestRenderContextCacheMounts:
    def test_uv_cache_follows_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert "/home/warden/.cache/uv" in df
        assert "/root/.cache/uv" not in df

    def test_system_account_home_drives_cache_mounts_and_hf_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=999, gid=999, name="app", system=True)
            .uv_pip_install("httpx")
        )

        assert "/home/app/.cache/uv" in spec.to_dockerfile()
        assert spec._resolve_hf_home() == "/home/app/.cache/huggingface"

    def test_deferred_system_account_keeps_root_writable_until_switch(self) -> None:
        deferred = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=999, gid=999, name="app", system=True, switch=False)
            .uv_pip_install("httpx")
        )
        after_switch = deferred.switch_user("app").uv_pip_install("httpx")

        assert "/root/.cache/uv" in deferred.to_dockerfile()
        assert "/home/app/.cache/uv" in after_switch.to_dockerfile()
        assert after_switch._resolve_hf_home() == "/home/app/.cache/huggingface"

    def test_pip_cache_follows_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert "/home/warden/.cache/pip" in df
        assert "/root/.cache/pip" not in df

    def test_npm_cache_follows_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .nvm_install("22")
            .user(uid=1000, gid=1000, name="warden")
            .npm_install("typescript")
        )
        df = spec.to_dockerfile()
        assert "/home/warden/.npm" in df
        assert "/root/.npm" not in df

    def test_cargo_cache_is_fixed_opt_path(self) -> None:
        """Cargo's cache mount targets CARGO_HOME=/opt/cargo regardless of user context.

        Rustup installs to a fixed /opt location (not $HOME) so cargo/rustc stay
        reachable after a later non-root .user() switch — /root defaults to 0700
        and is unreadable by anyone else. The cache mount must target the same
        path cargo actually reads from, so it can't be home-based either.
        """
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .rust_install()
            .user(uid=1000, gid=1000, name="warden")
            .cargo_install("ripgrep")
        )
        df = spec.to_dockerfile()
        assert "/opt/cargo/registry" in df
        assert "/home/warden/.cargo" not in df

    def test_uv_cache_root_when_no_user(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("httpx")
        df = spec.to_dockerfile()
        assert "/root/.cache/uv" in df


class TestRunCommandsMountOwnership:
    """``run_commands()`` mounts inherit the active user's ownership at render time."""

    def test_cache_mount_inherits_the_active_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .run_commands("make", mounts=[CacheMount("/var/cache/app")])
        )

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=1000,gid=1000 make"
            in spec.to_dockerfile()
        )

    def test_secret_mount_inherits_the_active_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1001, name="warden")
            .run_commands("make", mounts=[SecretMount("build_token")])
        )

        assert "RUN --mount=type=secret,id=build_token,uid=1000,gid=1001 make" in (
            spec.to_dockerfile()
        )

    def test_cache_mount_omits_ownership_for_root(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "make", mounts=[CacheMount("/var/cache/app")]
        )

        assert "RUN --mount=type=cache,target=/var/cache/app,sharing=locked make" in (
            spec.to_dockerfile()
        )

    def test_cache_mount_is_omitted_for_an_unknown_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_commands("make", mounts=[CacheMount("/var/cache/app")])
        )

        df = spec.to_dockerfile()

        assert "RUN make" in df
        assert "type=cache" not in df

    @pytest.mark.parametrize(
        ("mode", "expected_mode"),
        [
            pytest.param(None, "0400", id="default-mode"),
            pytest.param("0440", "0440", id="group-only-mode"),
        ],
    )
    def test_secret_mount_fails_fast_for_an_unknown_non_root_user_without_read_access(
        self, mode: str | None, expected_mode: str
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_commands("make", mounts=[SecretMount("build_token", mode=mode)])
        )

        for call in (spec.to_dockerfile, lambda: spec.content_hash(client=None)):
            with pytest.raises(ValueError) as exc_info:
                call()
            msg = str(exc_info.value)
            assert "build_token" in msg
            assert "nobody" in msg
            assert expected_mode in msg

    @pytest.mark.parametrize(
        ("mount", "expected_flag"),
        [
            pytest.param(
                SecretMount("build_token", uid=65534),
                "--mount=type=secret,id=build_token,uid=65534",
                id="explicit-uid",
            ),
            pytest.param(
                SecretMount("build_token", gid=65534),
                "--mount=type=secret,id=build_token,gid=65534",
                id="explicit-gid",
            ),
            pytest.param(
                SecretMount("build_token", mode="0444"),
                "--mount=type=secret,id=build_token,mode=0444",
                id="world-readable-mode",
            ),
        ],
    )
    def test_secret_mount_escape_hatches_render_for_an_unknown_non_root_user(
        self, mount: SecretMount, expected_flag: str
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_commands("make", mounts=[mount])
        )

        assert f"RUN {expected_flag} make" in spec.to_dockerfile()
        assert len(spec.content_hash(client=None)) == 64

    def test_explicit_cache_ownership_survives_an_unknown_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_commands("make", mounts=[CacheMount("/var/cache/app", uid=1000, gid=1001)])
        )

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=1000,gid=1001 make"
            in spec.to_dockerfile()
        )

    def test_deferred_user_creation_leaves_mount_ownership_root_until_switch(self) -> None:
        deferred = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="warden", switch=False
        )
        while_root = deferred.run_commands("make", mounts=[CacheMount("/var/cache/app")])
        after_switch = while_root.switch_user("warden").run_commands(
            "make again", mounts=[CacheMount("/var/cache/app")]
        )

        assert "RUN --mount=type=cache,target=/var/cache/app,sharing=locked make" in (
            while_root.to_dockerfile()
        )
        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=1000,gid=1000 "
            "make again"
        ) in after_switch.to_dockerfile()

    def test_explicit_mount_ownership_wins_over_the_active_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .run_commands(
                "make",
                mounts=[
                    CacheMount("/var/cache/app", uid=0),
                    SecretMount("build_token", gid=0),
                ],
            )
        )

        run_lines = [
            line for line in spec.to_dockerfile().splitlines() if line.startswith("RUN --mount=")
        ]

        assert run_lines == [
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=0 "
            "--mount=type=secret,id=build_token,gid=0 make"
        ]


class TestRunScriptMountOwnership:
    """``run_script()`` mounts share ``run_commands()`` ownership resolution."""

    def test_cache_mount_inherits_the_active_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .run_script("make\n", mounts=[CacheMount("/var/cache/app")])
        )

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=1000,gid=1000 "
            "<<'EOF'\nmake\nEOF"
        ) in spec.to_dockerfile()

    def test_secret_mount_inherits_the_active_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1001, name="warden")
            .run_script("make\n", mounts=[SecretMount("build_token")])
        )

        assert "RUN --mount=type=secret,id=build_token,uid=1000,gid=1001 <<'EOF'" in (
            spec.to_dockerfile()
        )

    def test_cache_mount_is_omitted_for_an_unknown_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_script("make\n", mounts=[CacheMount("/var/cache/app")])
        )

        df = spec.to_dockerfile()

        assert "RUN <<'EOF'\nmake\nEOF" in df
        assert "type=cache" not in df

    def test_secret_mount_fails_closed_for_an_unknown_non_root_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .run_script("make\n", mounts=[SecretMount("build_token")])
        )

        with pytest.raises(ValueError, match="build_token"):
            spec.to_dockerfile()


class TestSystemUpdateDistroInference:
    @pytest.mark.parametrize(
        ("manager", "ensure_curl"),
        [
            pytest.param(
                "apt",
                "apt-get install -y --no-install-recommends curl ca-certificates",
                id="apt-debian",
            ),
            pytest.param("dnf", "dnf install -y curl ca-certificates", id="dnf-rhel"),
            pytest.param(
                "pacman",
                "pacman -Syu --needed --noconfirm curl ca-certificates",
                id="pacman-arch",
            ),
            pytest.param("zypper", "zypper install -y curl ca-certificates", id="zypper-opensuse"),
        ],
    )
    def test_update_manager_selects_its_distro_for_portable_add_python(
        self, manager: str, ensure_curl: str
    ) -> None:
        """An unrecognizable base still gets the update manager's distro family."""
        spec = getattr(
            ImageSpec.from_registry("custom-base:latest", pin_digest=False), f"{manager}_update"
        )()
        df = spec.add_python("3.12").to_dockerfile(buildkit=False)

        assert ensure_curl in df


class TestSystemUpdateCacheBustScope:
    """``ARG``/``ENV`` scope is resolved once from the layers preceding an update."""

    def test_context_tracks_stage_args_and_env_names(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("SECURITY_UPDATE")
            .arg("UNUSED", "1")
            .env({"SECURITY_UPDATE": "daily", "EMPTY": ""})
        )

        ctx = build_render_context(spec)

        assert ctx.stage_args == {"SECURITY_UPDATE", "UNUSED"}
        assert ctx.inherited_args == set()
        assert ctx.env_names == {"SECURITY_UPDATE", "EMPTY"}

    def test_direct_layer_rejects_an_undeclared_cache_bust_arg(self) -> None:
        spec = replace(
            ImageSpec.from_registry("base", pin_digest=False),
            layers=(SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),),
        )

        with pytest.raises(
            SpecValidationError, match="cache_bust_arg 'SECURITY_UPDATE' is not declared"
        ):
            spec.to_dockerfile()

    @pytest.mark.parametrize("expand", [False, True], ids=["literal", "expand"])
    @pytest.mark.parametrize("env_first", [False, True], ids=["arg-first", "env-first"])
    @pytest.mark.parametrize("value", ["daily", ""], ids=["nonempty", "empty"])
    def test_direct_layer_rejects_an_env_that_shadows_its_cache_bust_arg(
        self, expand: bool, env_first: bool, value: str
    ) -> None:
        arg = Arg("SECURITY_UPDATE")
        env = Env({"SECURITY_UPDATE": value}, expand=expand)
        declarations = (env, arg) if env_first else (arg, env)
        spec = replace(
            ImageSpec.from_registry("base", pin_digest=False),
            layers=(
                *declarations,
                SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),
            ),
        )

        with pytest.raises(
            SpecValidationError, match="cache_bust_arg 'SECURITY_UPDATE' is shadowed"
        ):
            spec.to_dockerfile()

    def test_direct_layer_renders_its_declared_cache_bust_arg(self) -> None:
        spec = replace(
            ImageSpec.from_registry("base", pin_digest=False),
            layers=(
                Arg("SECURITY_UPDATE"),
                SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),
            ),
        )

        assert r": \"${SECURITY_UPDATE}\" && " in spec.to_dockerfile()

    def test_direct_layer_rejects_an_arg_declared_only_after_the_update(self) -> None:
        spec = replace(
            ImageSpec.from_registry("base", pin_digest=False),
            layers=(
                SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),
                Arg("SECURITY_UPDATE"),
            ),
        )

        with pytest.raises(
            SpecValidationError, match="cache_bust_arg 'SECURITY_UPDATE' is not declared"
        ):
            spec.to_dockerfile()

    def test_direct_layer_ignores_an_env_declared_only_after_the_update(self) -> None:
        spec = replace(
            ImageSpec.from_registry("base", pin_digest=False),
            layers=(
                Arg("SECURITY_UPDATE"),
                SystemUpdate(manager="apt", cache_bust_arg="SECURITY_UPDATE"),
                Env({"SECURITY_UPDATE": "later"}),
            ),
        )

        dockerfile = spec.to_dockerfile()

        assert r": \"${SECURITY_UPDATE}\" && " in dockerfile
        assert "ENV SECURITY_UPDATE=later" in dockerfile

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    @pytest.mark.parametrize(
        ("builder", "expected_env_names"),
        [
            pytest.param(
                lambda base: base.add_python("3.12"),
                {"UV_PYTHON_INSTALL_DIR", "PATH", "VIRTUAL_ENV"},
                id="add-python-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").add_python("3.12"),
                {"UV_PYTHON_INSTALL_DIR", "PATH", "VIRTUAL_ENV"},
                id="add-python-non-root",
            ),
            pytest.param(
                lambda base: base.uv_pip_install("httpx"),
                {"UV_LINK_MODE"},
                id="uv-pip-install",
            ),
            pytest.param(
                lambda base: base.nvm_install("22"),
                {"NVM_DIR"},
                id="nvm-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").nvm_install("22"),
                {"NVM_DIR", "PATH"},
                id="nvm-non-root",
            ),
            pytest.param(
                lambda base: base.pnpm_setup(),
                {"PNPM_HOME", "PATH"},
                id="pnpm-setup-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").pnpm_setup(),
                {"PNPM_HOME", "PATH"},
                id="pnpm-setup-non-root",
            ),
            pytest.param(
                lambda base: base.pnpm_install("typescript"),
                {"PNPM_HOME", "PATH"},
                id="pnpm-install-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").pnpm_install("typescript"),
                {"PNPM_HOME", "PATH"},
                id="pnpm-install-non-root",
            ),
            pytest.param(
                lambda base: base.brew_install("jq"),
                {"PATH"},
                id="brew-install",
            ),
            pytest.param(
                lambda base: base.rust_install(),
                {"CARGO_HOME", "RUSTUP_HOME", "PATH"},
                id="rust-install-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").rust_install(),
                {"CARGO_HOME", "RUSTUP_HOME", "PATH"},
                id="rust-install-non-root",
            ),
            pytest.param(
                lambda base: base.uvx_install("ruff"),
                {"UV_TOOL_DIR", "UV_TOOL_BIN_DIR"},
                id="uvx-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").uvx_install("ruff"),
                {"UV_TOOL_DIR", "UV_TOOL_BIN_DIR", "PATH"},
                id="uvx-non-root",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", on_conflict="reuse"),
                {"HOME"},
                id="user-reuse-direct",
            ),
            pytest.param(
                lambda base: base.user(
                    uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False
                ),
                set(),
                id="user-reuse-deferred",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app"),
                set(),
                id="user-create-no-env",
            ),
        ],
    )
    def test_context_env_names_matches_every_rendered_env_directive(
        self,
        buildkit: bool,
        builder: Callable[[ImageSpec], ImageSpec],
        expected_env_names: set[str],
    ) -> None:
        spec = builder(ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False))
        rendered_env_names = {
            line.removeprefix("ENV ").split("=", 1)[0]
            for line in spec.to_dockerfile(buildkit=buildkit).splitlines()
            if line.startswith("ENV ")
        }
        ctx = build_render_context(spec, buildkit=buildkit)

        assert ctx.env_names == expected_env_names
        assert ctx.env_names == rendered_env_names

    @pytest.mark.parametrize(
        ("builder", "arg_name"),
        [
            pytest.param(
                lambda base: base.uv_pip_install("httpx"),
                "UV_LINK_MODE",
                id="uv-pip-install-uv-link-mode",
            ),
            pytest.param(
                lambda base: base.add_python("3.12"),
                "PATH",
                id="add-python-path",
            ),
            pytest.param(
                lambda base: base.add_python("3.12"),
                "VIRTUAL_ENV",
                id="add-python-virtual-env",
            ),
            pytest.param(
                lambda base: base.pnpm_setup(),
                "PNPM_HOME",
                id="pnpm-setup-pnpm-home",
            ),
            pytest.param(
                lambda base: base.pnpm_install("typescript"),
                "PNPM_HOME",
                id="pnpm-install-pnpm-home",
            ),
            pytest.param(
                lambda base: base.rust_install(),
                "CARGO_HOME",
                id="rust-install-cargo-home",
            ),
            pytest.param(
                lambda base: base.brew_install("jq"),
                "PATH",
                id="brew-install-path",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").nvm_install("22"),
                "PATH",
                id="nvm-non-root-path",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app").uvx_install("ruff"),
                "PATH",
                id="uvx-non-root-path",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", on_conflict="reuse"),
                "HOME",
                id="user-reuse-env-home",
            ),
        ],
    )
    def test_fluent_update_rejects_cache_bust_arg_shadowed_by_renderer_env(
        self,
        builder: Callable[[ImageSpec], ImageSpec],
        arg_name: str,
    ) -> None:
        base = builder(ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)).arg(
            arg_name
        )

        with pytest.raises(
            SpecValidationError,
            match=f"cache_bust_arg '{arg_name}' is shadowed by an active ENV",
        ):
            base.apt_update(cache_bust_arg=arg_name)

    def test_conditional_emitters_do_not_reject_unemitted_env_names(self) -> None:
        for spec in (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .nvm_install("22")
            .arg("PATH")
            .apt_update(cache_bust_arg="PATH"),
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .uvx_install("ruff")
            .arg("PATH")
            .apt_update(cache_bust_arg="PATH"),
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .arg("HOME")
            .apt_update(cache_bust_arg="HOME"),
        ):
            assert "ENV PATH=" not in spec.to_dockerfile()
            assert "ENV HOME=" not in spec.to_dockerfile()

    def test_from_stage_inherits_renderer_emitted_env_names(self) -> None:
        parent = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .uv_pip_install("httpx")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(parent).arg("UV_LINK_MODE")

        with pytest.raises(
            SpecValidationError,
            match="cache_bust_arg 'UV_LINK_MODE' is shadowed by an active ENV",
        ):
            child.apt_update(cache_bust_arg="UV_LINK_MODE")

    @pytest.mark.parametrize(
        ("emitter_layer", "arg_name"),
        [
            pytest.param(UvPipInstall(("httpx",)), "UV_LINK_MODE", id="uv-pip-install"),
            pytest.param(AddPython("3.12"), "PATH", id="add-python"),
            pytest.param(PnpmSetup(), "PNPM_HOME", id="pnpm-setup"),
        ],
    )
    def test_direct_layer_rejects_cache_bust_arg_shadowed_by_renderer_env(
        self,
        emitter_layer: UvPipInstall | AddPython | PnpmSetup,
        arg_name: str,
    ) -> None:
        spec = replace(
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False),
            layers=(
                emitter_layer,
                Arg(arg_name),
                SystemUpdate(manager="apt", cache_bust_arg=arg_name),
            ),
        )

        with pytest.raises(
            SpecValidationError,
            match=f"cache_bust_arg '{arg_name}' is shadowed by an active ENV",
        ):
            spec.to_dockerfile()


class TestRenderContextChownSandwich:
    def test_chown_after_user_has_root_sandwich(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .chown("/data")
        )
        df = spec.to_dockerfile()
        assert "USER root" in df
        assert "RUN mkdir -p /data && chown -R 1000:1000 /data" in df
        assert "USER 1000:1000" in df

    def test_chown_without_user_no_sandwich(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).chown("/data", uid=0, gid=0)
        df = spec.to_dockerfile()
        assert "USER root" not in df
        assert "RUN mkdir -p /data && chown -R 0:0 /data" in df

    def test_chown_before_user_no_sandwich(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .chown("/data", uid=1000, gid=1000)
            .user(uid=1000, gid=1000, name="warden")
        )
        df = spec.to_dockerfile()
        chown_section = df.split("# user(")[0]
        assert "USER root" not in chown_section

    def test_chown_follows_switch_user_over_earlier_user(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .switch_user("2000:2000")
            .chown("/data")
        )
        df = spec.to_dockerfile()
        assert "USER root\nRUN mkdir -p /data && chown -R 2000:2000 /data\nUSER 2000:2000" in df
        assert "1000:1000 /data" not in df

    def test_chown_after_switch_user_without_user_layer(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("2000:2000")
            .chown("/data")
        )
        df = spec.to_dockerfile()
        assert "USER root\nRUN mkdir -p /data && chown -R 2000:2000 /data\nUSER 2000:2000" in df

    def test_chown_after_switch_user_root_has_no_sandwich(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).switch_user("root").chown("/data")
        chown_section = spec.to_dockerfile().split("# chown", 1)[1]
        assert "RUN mkdir -p /data && chown -R 0:0 /data" in chown_section
        assert "USER" not in chown_section

    def test_chown_resolves_named_user_created_by_earlier_layer(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .switch_user("app")
            .chown("/data")
        )

        df = spec.to_dockerfile()

        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER app" in df

    def test_chown_inherits_active_user_two_stages_up(self) -> None:
        grandparent = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .switch_user("2000:2000")
            .with_stage("grandparent")
        )
        parent = ImageSpec.from_stage(grandparent).workdir("/app").with_stage("parent")
        child = ImageSpec.from_stage(parent).chown("/data")
        after_child = child.to_dockerfile().split("FROM parent\n", 1)[1]
        assert "USER root\nRUN mkdir -p /data && chown -R 2000:2000 /data\nUSER 2000:2000" in (
            after_child
        )

    @pytest.mark.parametrize(
        ("user", "expected_unknown"),
        [
            pytest.param("nobody", "uid and gid", id="named-unknown"),
            pytest.param("2000", "gid", id="numeric-uid-only"),
            pytest.param("nobody:1000", "uid", id="named-user-numeric-gid"),
        ],
    )
    def test_chown_rejects_active_user_without_numeric_identity(
        self, user: str, expected_unknown: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).switch_user(user)
        with pytest.raises(
            ValueError, match=f"statically known numeric {expected_unknown}"
        ) as exc_info:
            base.chown("/data")
        assert repr(user) in str(exc_info.value)


class TestRenderContextToolPaths:
    def test_nvm_env_uses_opt_when_installed_as_root(self) -> None:
        """NVM_DIR is /opt/nvm when nvm_install() runs before any .user() call.

        Regression: nvm previously always installed into ctx.home (/root when
        still root). /root defaults to 0700, so a later non-root USER can't
        traverse into it and every node/npm/npx symlink under /usr/local/bin
        126s. /opt/nvm is world-readable+executable (0755) by default, so it
        survives a later user switch.
        """
        spec = (
            ImageSpec.from_registry("base", pin_digest=False).apt_install("curl").nvm_install("22")
        )
        df = spec.to_dockerfile()
        assert "ENV NVM_DIR=/opt/nvm" in df
        assert "/root/.nvm" not in df

    def test_nvm_env_uses_own_home_when_installed_as_non_root(self) -> None:
        """NVM_DIR stays $HOME/.nvm when nvm_install() runs after .user() — that
        home is owned by the active user, so it's already safe and writable."""
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .apt_install("curl")
            .user(uid=1000, gid=1000, name="warden")
            .nvm_install("22")
        )
        df = spec.to_dockerfile()
        assert "ENV NVM_DIR=/home/warden/.nvm" in df
        assert "/opt/nvm" not in df

    def test_rust_path_uses_opt_when_installed_as_root(self) -> None:
        """CARGO_HOME/RUSTUP_HOME/PATH use /opt when rust_install() runs before .user().

        Same class of bug as nvm: rustup defaults to installing under $HOME
        (/root while still root), which becomes unreadable to a later
        non-root user.
        """
        spec = ImageSpec.from_registry("base", pin_digest=False).rust_install()
        df = spec.to_dockerfile()
        assert "ENV CARGO_HOME=/opt/cargo" in df
        assert "ENV RUSTUP_HOME=/opt/rustup" in df
        assert "ENV PATH=/opt/cargo/bin:$PATH" in df
        assert "/root/.cargo" not in df

    def test_rust_path_uses_own_home_when_installed_as_non_root(self) -> None:
        """CARGO_HOME/PATH stay $HOME/.cargo when rust_install() runs after .user()."""
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .rust_install()
        )
        df = spec.to_dockerfile()
        assert "ENV PATH=/home/warden/.cargo/bin:$PATH" in df
        assert "/opt/cargo" not in df

    def test_nvm_sets_npm_prefix(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).nvm_install("22")
        df = spec.to_dockerfile()
        assert "npm config set prefix /usr/local" in df

    def test_virtual_env_set(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).add_python("3.12")
        df = spec.to_dockerfile()
        assert "ENV VIRTUAL_ENV=/opt/venv" in df

    def test_pnpm_mount_on_run_line(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).pnpm_install("react")
        df = spec.to_dockerfile()
        # pnpm_install splits into a bootstrap RUN and an "add" RUN. The npm
        # bootstrap mounts the shared npm cache, and the "pnpm add" line mounts
        # the pnpm store it names explicitly.
        bootstrap_line = next(line for line in df.split("\n") if '"npm", "install", "-g"' in line)
        assert bootstrap_line == (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]'
        )
        pnpm_add_line = next(line for line in df.split("\n") if '"pnpm", "add"' in line)
        assert pnpm_add_line.startswith(
            "RUN --mount=type=cache,target=/root/.local/share/pnpm/store,sharing=locked "
        )
        assert (
            '"--store-dir", "/root/.local/share/pnpm/store", '
            '"--config.enable-global-virtual-store=false"' in pnpm_add_line
        )
        assert "ENV PNPM_HOME=/opt/pnpm" in df

    @pytest.mark.parametrize("method", ["pnpm_setup", "pnpm_install", "yarn_install"])
    def test_npm_bootstrap_cache_uses_the_known_non_root_owner(self, method: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1001, name="warden"
        )
        spec = (
            getattr(base, method)() if method == "pnpm_setup" else getattr(base, method)("eslint")
        )

        df = spec.to_dockerfile()

        bootstrap_line = next(line for line in df.splitlines() if '"npm", "install", "-g"' in line)
        assert bootstrap_line.startswith(
            "RUN --mount=type=cache,target=/home/warden/.npm,sharing=locked,uid=1000,gid=1001 "
        )

    @pytest.mark.parametrize("method", ["pnpm_setup", "pnpm_install", "yarn_install"])
    def test_npm_bootstrap_cache_is_omitted_for_an_unknown_non_root_owner(
        self, method: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).switch_user(
            "nobody", home="/home/nobody"
        )
        spec = (
            getattr(base, method)() if method == "pnpm_setup" else getattr(base, method)("eslint")
        )

        df = spec.to_dockerfile()

        bootstrap_line = next(line for line in df.splitlines() if '"npm", "install", "-g"' in line)
        assert bootstrap_line.startswith('RUN ["npm", "install", "-g",')
        assert "--mount" not in bootstrap_line
        assert "target=/home/nobody/.npm" not in df

    def test_pnpm_install_non_root_uses_user_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .pnpm_install("react")
        )
        df = spec.to_dockerfile()
        assert "ENV PNPM_HOME=/home/warden/.local/share/pnpm" in df
        assert "ENV PATH=/home/warden/.local/share/pnpm/bin:$PATH" in df
        assert "/opt/pnpm" not in df
        mkdir_line = 'RUN ["mkdir", "-p", "/home/warden/.local/share/pnpm/bin"]'
        mount_str = (
            "--mount=type=cache,target=/home/warden/.local/share/pnpm/store,"
            "sharing=locked,uid=1000,gid=1000"
        )
        assert mkdir_line in df
        assert mount_str in df
        assert (
            '"--store-dir", "/home/warden/.local/share/pnpm/store", '
            '"--config.enable-global-virtual-store=false"' in df
        )
        assert df.index(mkdir_line) < df.index(mount_str)
        portable = spec.to_dockerfile(buildkit=False)
        assert mkdir_line not in portable
        assert "--store-dir" not in portable
        assert "--config.enable-global-virtual-store" not in portable

    def test_pinned_pnpm_install_non_root_uses_user_home_bin_dir(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .pnpm_install("react", pnpm_version="9.12.3")
        )
        df = spec.to_dockerfile()
        assert (
            '"pnpm", "add", "-g", "--config.global-bin-dir=/home/warden/.local/share/pnpm/bin"'
            in df
        )
        assert "ENV PATH=/home/warden/.local/share/pnpm/bin:$PATH" in df
        assert "/opt/pnpm" not in df

    def test_brew_writes_shellenv_to_user_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .brew_install("jq")
        )
        df = spec.to_dockerfile()
        assert "/home/warden/.bashrc" in df


class TestAlpineUserRendering:
    def test_user_alpine_explicit_flag(self) -> None:
        """user(alpine=True) renders addgroup/adduser even without preceding apk_install."""
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).user(
            uid=1000, gid=1000, name="warden", alpine=True
        )
        df = spec.to_dockerfile()
        assert "addgroup -g 1000" in df
        assert "adduser -u 1000" in df
        assert "groupadd" not in df
        assert "useradd" not in df

    def test_user_alpine_from_distro_param(self) -> None:
        """from_registry(distro='alpine') makes .user() render Alpine commands."""
        spec = ImageSpec.from_registry(
            "custom/alpine-based:latest", pin_digest=False, distro="alpine"
        ).user(uid=1000, gid=1000, name="warden")
        df = spec.to_dockerfile()
        assert "addgroup -g 1000" in df
        assert "adduser -u 1000" in df

    def test_user_debian_default(self) -> None:
        """Without alpine flag or distro='alpine', .user() renders Debian commands."""
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="warden"
        )
        df = spec.to_dockerfile()
        assert "groupadd -g 1000" in df
        assert "useradd -u 1000" in df

    def test_user_alpine_auto_detected_from_apk(self) -> None:
        """apk_install before user() auto-detects Alpine."""
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("openrc")
            .user(uid=1000, gid=1000, name="warden")
        )
        df = spec.to_dockerfile()
        assert "addgroup" in df
        assert "adduser" in df


class TestDeferredUserCreation:
    """``user(..., switch=False)`` registers an account without activating it."""

    def test_deferred_creation_omits_user_directive_and_names_switch_in_comment(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="warden", switch=False
        )
        df = spec.to_dockerfile()
        assert '# user(uid=1000, gid=1000, name="warden", switch=False)' in df
        assert "then groupadd -g 1000 warden; fi &&" in df
        assert "then useradd -u 1000 -g 1000 -m -d /home/warden warden; fi" in df
        assert "USER" not in df

    def test_deferred_creation_keeps_root_active(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch=False)
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert "/root/.cache/uv" in df
        assert "/home/warden/.cache" not in df

    def test_deferred_creation_keeps_an_earlier_user_active(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .user(uid=2000, gid=2000, name="svc", switch=False)
            .chown("/data")
        )
        df = spec.to_dockerfile()
        assert '# user(uid=2000, gid=2000, name="svc", switch=False)' in df
        assert "RUN mkdir -p /data && chown -R 1000:1000 /data" in df
        assert "USER 1000:1000" in df
        assert "USER 2000:2000" not in df

    def test_bare_chown_after_deferred_creation_fails_eagerly(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="warden", switch=False
        )
        with pytest.raises(
            ValueError,
            match=r'chown\("/data"\): root is still active.*switch=False.*\.switch_user\(',
        ) as excinfo:
            spec.chown("/data")
        assert 'on_conflict="reuse"' not in str(excinfo.value)

    def test_switch_user_activates_the_registered_deferred_account(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch=False)
            .switch_user("warden")
            .uv_pip_install("httpx")
            .chown("/data")
        )
        df = spec.to_dockerfile()
        assert (
            "--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert "RUN mkdir -p /data && chown -R 1000:1000 /data" in df
        assert "USER warden" in df

    def test_numeric_switch_user_activates_the_registered_deferred_account(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch=False)
            .switch_user("1000")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert (
            "--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )

    @pytest.mark.parametrize(
        ("create_home", "home", "expected_home"),
        [
            pytest.param(True, "/var/lib/warden", "/var/lib/warden", id="custom-home"),
            pytest.param(False, None, None, id="disabled-home"),
        ],
    )
    def test_deferred_account_activation_respects_home_options(
        self, create_home: bool, home: str | None, expected_home: str | None
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="warden",
                create_home=create_home,
                home=home,
                switch=False,
            )
            .switch_user("warden")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        if expected_home is None:
            assert "--mount=type=cache" not in df
            assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in df
        else:
            assert (
                f"--mount=type=cache,target={expected_home}/.cache/uv,"
                "sharing=locked,uid=1000,gid=1000" in df
            )
        expected_hf_home = None if expected_home is None else f"{expected_home}/.cache/huggingface"
        assert spec._resolve_hf_home() == expected_hf_home

    def test_deferred_account_activates_across_stage_inheritance(self) -> None:
        parent = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch=False)
            .with_stage("builder")
        )
        spec = ImageSpec.from_stage(parent).switch_user("warden").uv_pip_install("httpx")
        df = spec.to_dockerfile()
        assert (
            "--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )

    def test_bare_chown_still_resolves_after_an_explicit_root_switch(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch=False)
            .switch_user("root")
            .chown("/data")
        )
        chown_section = spec.to_dockerfile().split("# chown", 1)[1]
        assert "RUN mkdir -p /data && chown -R 0:0 /data" in chown_section
        assert "USER" not in chown_section


class TestNamedUserRenderContext:
    """A named ``USER`` spelling changes the directive only, never numeric ownership."""

    def test_cache_and_secret_mounts_keep_numeric_ownership(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1001, name="warden", switch="name")
            .run_commands(
                "make",
                mounts=[CacheMount("/var/cache/app"), SecretMount("build_token")],
            )
        )

        df = spec.to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,uid=1000,gid=1001"
            " --mount=type=secret,id=build_token,uid=1000,gid=1001 make" in df
        )

    def test_context_reports_the_named_directive_until_root_is_switched_to(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", switch="name"
        )

        assert build_render_context(spec).user_directive == "app"
        assert build_render_context(spec.switch_user("root")).user_directive == "root"

    def test_from_stage_restores_the_name_in_the_chown_sandwich(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden", switch="name")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).uv_pip_install("httpx").chown("/data")

        after_child = child.to_dockerfile().split("FROM base\n", 1)[1]

        assert (
            "--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in after_child
        )
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER warden" in (
            after_child
        )


class TestSwitchUserRenderContext:
    def test_unknown_named_user_keeps_conventional_tool_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("nobody")
            .nvm_install("22")
        )

        df = spec.to_dockerfile()

        assert "ENV NVM_DIR=/home/nobody/.nvm" in df

    def test_unknown_named_user_disables_uv_cache_and_allows_explicit_chown(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("cennan")
            .uv_pip_install("httpx")
            .chown("/data", uid=1000, gid=1000)
        )
        df = spec.to_dockerfile()
        uv_line = next(line for line in df.splitlines() if '"uv", "pip"' in line)
        assert uv_line == 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]'
        assert "--mount=type=cache" not in uv_line
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER cennan" in df

    def test_switch_user_known_named_user_restores_uid_gid_and_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .switch_user("root")
            .switch_user("app")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert (
            "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=1000" in df
        )

    def test_switch_user_numeric_uid_gid_with_home_sets_cache_owner_and_restores_user(
        self,
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000", home="/home/app")
            .uv_pip_install("httpx")
            .chown("/data", uid=1000, gid=1000)
        )
        df = spec.to_dockerfile()
        assert (
            "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=1000" in df
        )
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER 1000:1000" in df

    def test_switch_user_numeric_uid_only_with_home_sets_uid_without_gid(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000", home="/home/app")
            .uv_pip_install("httpx")
            .chown("/data", uid=1000, gid=1000)
        )
        df = spec.to_dockerfile()
        assert "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000 [" in df
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER 1000" in df

    def test_switch_user_numeric_without_home_omits_cache_mount_and_raises_when_home_required(
        self,
    ) -> None:
        # Package installs with optional home cache mounts degrade cleanly under
        # buildkit=True: the cache mount is omitted and uv skips its $HOME cache.
        install_spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000")
            .uv_pip_install("httpx")
            .pip_install("rich")
            .npm_install("typescript")
            .yarn_install("eslint")
            .go_install("github.com/junegunn/fzf@latest")
        )
        install_df = install_spec.to_dockerfile(buildkit=True)
        assert "--mount=type=cache" not in install_df
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in install_df
        assert 'RUN ["pip", "install", "--no-cache-dir", "rich"]' in install_df

        # Layers that actually install into $HOME still fail closed without home=.
        for spec in (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000")
            .add_python("3.12"),
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000")
            .nvm_install("22"),
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000")
            .pnpm_install("react"),
        ):
            with pytest.raises(ValueError, match="Cannot determine home directory"):
                spec.to_dockerfile()

        # Layers that do not need home still render cleanly
        chown_spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("1000:1000")
            .chown("/data", uid=1000, gid=1000)
        )
        df = chown_spec.to_dockerfile()
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER 1000:1000" in df

    def test_switch_user_numeric_matches_earlier_user_uid_gid_and_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1001, name="app")
            .switch_user("root")
            .switch_user("1000")
            .chown("/data")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1001 /data\nUSER 1000" in df
        assert (
            "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=1001" in df
        )

    def test_switch_user_numeric_explicit_gid_overrides_earlier_user_gid(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1001, name="app")
            .switch_user("root")
            .switch_user("1000:2000")
            .chown("/data")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile()
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:2000 /data\nUSER 1000:2000" in df
        assert (
            "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=2000" in df
        )

    def test_switch_user_back_to_root_resets_context(self) -> None:
        for root_spec in ("root", "0", "0:0", "00", "00:00"):
            spec = (
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="warden")
                .switch_user(root_spec)
                .uv_pip_install("httpx")
                .chown("/data", uid=1000, gid=1000)
            )
            df = spec.to_dockerfile()
            after_switch = df.split(f"USER {root_spec}\n", 1)[1]
            assert "--mount=type=cache,target=/root/.cache/uv,sharing=locked [" in after_switch
            assert "USER root" not in after_switch
            assert "USER 1000:1000" not in after_switch

    def test_switch_user_zero_uid_with_non_zero_gid_is_still_root(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("00:1000")
            .uv_pip_install("httpx")
            .chown("/data", uid=1000, gid=1000)
        )
        df = spec.to_dockerfile()
        after_switch = df.split("USER 00:1000\n", 1)[1]
        assert "--mount=type=cache,target=/root/.cache/uv,sharing=locked [" in after_switch
        assert "USER root" not in after_switch

    def test_from_stage_inherits_non_root_user_context(self) -> None:
        base_stage = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .with_stage("base")
        )
        child = ImageSpec.from_stage(base_stage).uv_pip_install("httpx").chown("/data")
        df = child.to_dockerfile()
        after_child = df.split("FROM base\n", 1)[1]
        assert (
            "--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in after_child
        )
        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER 1000:1000" in (
            after_child
        )


class TestCustomHomePropagation:
    def test_uv_cache_mount_uses_custom_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert "/home/app/" not in df

    def test_home_dependent_installers_use_custom_home(self) -> None:
        spec = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", home="/srv/app")
            .add_python("3.12")
            .nvm_install("22")
            .pnpm_install("react")
            .rust_install()
            .brew_install("jq")
            .uvx_install("ruff")
        )

        df = spec.to_dockerfile()

        for expected in (
            "ENV UV_PYTHON_INSTALL_DIR=/srv/app/.local/share/uv/python",
            "uv venv --python 3.12 /srv/app/.venv",
            "ENV NVM_DIR=/srv/app/.nvm",
            "ENV PNPM_HOME=/srv/app/.local/share/pnpm",
            "ENV CARGO_HOME=/srv/app/.cargo",
            ">> /srv/app/.bashrc",
            "ENV UV_TOOL_DIR=/srv/app/.local/share/uv/tools",
        ):
            assert expected in df
        assert "/home/app/" not in df

    @pytest.mark.parametrize("switched", ["app", "1000"], ids=["named", "numeric"])
    def test_switch_user_restores_custom_home(self, switched: str) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
            .switch_user("root")
            .switch_user(switched)
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )


class TestCreateHomeDisabledUser:
    @pytest.mark.parametrize("home", [None, "/nonexistent"], ids=["default-home", "explicit-home"])
    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_optional_home_cache_mounts_are_omitted_and_installs_avoid_the_home(
        self, home: str | None, buildkit: bool
    ) -> None:
        """A home-less account drops the optional cache mount, and uv renders
        ``--no-cache`` so its default ``$HOME/.cache/uv`` is never touched."""
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, home=home)
            .uv_pip_install("httpx")
            .pip_install("rich")
            .npm_install("left-pad")
            .yarn_install("eslint")
            .go_install("example.com/x@latest")
        )

        df = spec.to_dockerfile(buildkit=buildkit)

        assert "--mount=type=cache" not in df
        uv_line = next(line for line in df.splitlines() if '"uv", "pip"' in line)
        assert uv_line == 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]'
        pip_line = next(line for line in df.splitlines() if line.startswith('RUN ["pip"'))
        assert pip_line == 'RUN ["pip", "install", "--no-cache-dir", "rich"]'
        # npm/yarn/go render no home path, only an optional home cache mount, so
        # they keep rendering and resolve $HOME inside the container instead.
        assert 'RUN ["npm", "install", "-g", "left-pad"]' in df
        assert 'RUN ["yarn", "global", "add", "eslint"]' in df
        assert 'RUN ["go", "install", "example.com/x@latest"]' in df

    @pytest.mark.parametrize(
        "install",
        [
            pytest.param(lambda base: base.add_python("3.12"), id="add-python"),
            pytest.param(lambda base: base.nvm_install("22"), id="nvm"),
            pytest.param(lambda base: base.pnpm_install("react"), id="pnpm"),
            pytest.param(lambda base: base.pnpm_setup(), id="pnpm-setup"),
            pytest.param(lambda base: base.rust_install(), id="rust"),
            pytest.param(lambda base: base.brew_install("jq"), id="brew"),
            pytest.param(lambda base: base.uvx_install("ruff"), id="uvx"),
        ],
    )
    @pytest.mark.parametrize("home", [None, "/nonexistent"], ids=["default-home", "explicit-home"])
    def test_home_dependent_installers_fail_fast(
        self, install: Callable[[ImageSpec], ImageSpec], home: str | None
    ) -> None:
        spec = install(
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid=1000, gid=1000, name="app", create_home=False, home=home
            )
        )

        with pytest.raises(ValueError, match="create_home=False"):
            spec.to_dockerfile()

    @pytest.mark.parametrize(
        "switched", [None, "app", "1000"], ids=["direct", "named-switch", "numeric-switch"]
    )
    @pytest.mark.parametrize("home", [None, "/nonexistent"], ids=["default-home", "explicit-home"])
    def test_home_is_unknown_directly_and_after_switch_user(
        self, switched: str | None, home: str | None
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=False, home=home
        )
        if switched is not None:
            spec = spec.switch_user(switched)

        with pytest.raises(ValueError, match="create_home=False"):
            spec.add_python("3.12").to_dockerfile()

    def test_switch_to_unknown_named_user_keeps_legacy_home_fallback(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .switch_user("nobody")
            .nvm_install("22")
        )

        df = spec.to_dockerfile()

        assert "ENV NVM_DIR=/home/nobody/.nvm" in df

    def test_chown_and_numeric_identity_survive_create_home_false(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .chown("/data")
        )

        df = spec.to_dockerfile()

        assert "USER root\nRUN mkdir -p /data && chown -R 1000:1000 /data\nUSER 1000:1000" in df

    @pytest.mark.parametrize(
        ("spec", "expect_env_home"),
        [
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
                .chown("/var/lib/app")
                .switch_user("app", home="/var/lib/app")
                .uv_pip_install("httpx")
                .add_python("3.12"),
                False,
                id="matching-passwd-home",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .env({"HOME": "/var/lib/app"})
                .chown("/var/lib/app")
                .switch_user("app", home="/var/lib/app")
                .uv_pip_install("httpx")
                .add_python("3.12"),
                True,
                id="explicit-env-home",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
                .chown("/var/lib/app")
                .switch_user("1000", home="/var/lib/app")
                .uv_pip_install("httpx")
                .add_python("3.12"),
                False,
                id="numeric-matching-passwd-home",
            ),
        ],
    )
    def test_explicit_switch_user_home_restores_home_operations(
        self, spec: ImageSpec, expect_env_home: bool
    ) -> None:
        df = spec.to_dockerfile()

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert "--no-cache" not in df
        assert "ENV VIRTUAL_ENV=/var/lib/app/.venv" in df
        if expect_env_home:
            assert "ENV HOME=/var/lib/app" in df
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"
        assert len(spec.content_hash()) == 64

    @pytest.mark.parametrize(
        ("spec", "expected_uv_target", "expected_hf_home"),
        [
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app/")
                .switch_user("app", home="/var/lib/app")
                .uv_pip_install("httpx"),
                "/var/lib/app/.cache/uv",
                "/var/lib/app/.cache/huggingface",
                id="passwd-home-trailing-slash",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
                .switch_user("app", home="/var/lib/app/")
                .uv_pip_install("httpx"),
                "/var/lib/app/.cache/uv",
                "/var/lib/app/.cache/huggingface",
                id="switch-home-trailing-slash-vs-passwd",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .env({"HOME": "/var/lib/app/"})
                .switch_user("app", home="/var/lib/app")
                .uv_pip_install("httpx"),
                "/var/lib/app/.cache/uv",
                "/var/lib/app/.cache/huggingface",
                id="env-home-trailing-slash",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .env({"HOME": "/var/lib/app"})
                .switch_user("app", home="/var/lib/app/")
                .uv_pip_install("httpx"),
                "/var/lib/app/.cache/uv",
                "/var/lib/app/.cache/huggingface",
                id="switch-home-trailing-slash-vs-env",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="//")
                .switch_user("app", home="/")
                .uv_pip_install("httpx"),
                "/.cache/uv",
                "/.cache/huggingface",
                id="passwd-home-double-root-slash",
            ),
        ],
    )
    def test_switch_user_home_matches_across_trailing_slashes(
        self, spec: ImageSpec, expected_uv_target: str, expected_hf_home: str
    ) -> None:
        df = spec.to_dockerfile()

        assert (
            f"--mount=type=cache,target={expected_uv_target},sharing=locked,uid=1000,gid=1000" in df
        )
        assert "--no-cache" not in df
        assert spec._resolve_hf_home() == expected_hf_home
        assert len(spec.content_hash()) == 64

    @pytest.mark.parametrize(
        ("spec", "expected_match"),
        [
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .switch_user("app", home="/var/lib/app"),
                "/etc/passwd home '/nonexistent'",
                id="explicit-passwd-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False)
                .switch_user("app", home="/var/lib/app"),
                "/etc/passwd home '/home/app'",
                id="default-passwd-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .switch_user("1000", home="/var/lib/app"),
                "/etc/passwd home '/nonexistent'",
                id="numeric-uid-passwd-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_stage(
                    ImageSpec.from_registry("base", pin_digest=False)
                    .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                    .with_stage("base_stage")
                ).switch_user("app", home="/var/lib/app"),
                "/etc/passwd home '/nonexistent'",
                id="cross-stage-inherited-user-mismatch",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
                .env({"HOME": "/srv/other"})
                .switch_user("app", home="/var/lib/app"),
                "ENV HOME='/srv/other'",
                id="literal-env-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_stage(
                    ImageSpec.from_registry("base", pin_digest=False)
                    .env({"HOME": "/srv/other"})
                    .with_stage("env_stage")
                ).switch_user("1000:1000", home="/var/lib/app"),
                "ENV HOME='/srv/other'",
                id="cross-stage-env-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .env({"HOME": ""}, expand=False)
                .switch_user("app", home="/var/lib/app"),
                "ENV HOME=''",
                id="empty-env-home-mismatch",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
                .env({"HOME": "$BASE_HOME/app"}, expand=True)
                .switch_user("app", home="/var/lib/app"),
                "expand=True",
                id="expanded-env-home-mismatch",
            ),
        ],
    )
    def test_switch_user_home_mismatch_raises_consistently(
        self, spec: ImageSpec, expected_match: str
    ) -> None:
        with pytest.raises(ValueError, match=expected_match):
            spec.to_dockerfile()
        with pytest.raises(ValueError, match=expected_match):
            spec.content_hash()
        with pytest.raises(ValueError, match=expected_match):
            spec._resolve_hf_home()


class TestReusedUserContext:
    """Home, cache, chown, and switch semantics for ``on_conflict="reuse"`` accounts."""

    def test_direct_reuse_drives_home_cache_and_hf_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/var/lib/app",
                on_conflict="reuse",
            )
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert "ENV HOME=/var/lib/app" in df
        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"
        assert spec._resolve_uid() == 1000

    def test_direct_reuse_keeps_an_active_env_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HOME": "/srv/app"})
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert df.count("ENV HOME=") == 1
        assert "--mount=type=cache,target=/srv/app/.cache/uv" in df
        assert spec._resolve_hf_home() == "/srv/app/.cache/huggingface"

    def test_direct_reuse_create_home_false_keeps_home_operations_disabled(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, on_conflict="reuse")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert "ENV HOME=/home/app" in df
        assert "--mount=type=cache" not in df
        assert '"uv", "pip", "install", "--no-cache", "httpx"' in df
        assert spec._resolve_hf_home() is None
        assert spec._resolve_uid() == 1000

    def test_reuse_home_persists_after_switching_to_root(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .switch_user("root")
        )

        df = spec.to_dockerfile()

        # Standard Dockerfile ENV persistence: no hidden ENV HOME reset is emitted.
        assert "USER root" in df
        assert "ENV HOME=/home/app" in df
        assert spec._resolve_uid() == 0
        assert spec._resolve_hf_home() == "/home/app/.cache/huggingface"

    def test_direct_reuse_numeric_switch_keeps_create_home_false_state(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, on_conflict="reuse")
            .switch_user("1000:1000")
        )

        assert spec._resolve_hf_home() is None
        with pytest.raises(ValueError, match="create_home=False"):
            spec.add_python("3.12").to_dockerfile()

    def test_deferred_reuse_keeps_root_active_and_rejects_name_switch(self) -> None:
        deferred = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False
        )

        df = deferred.to_dockerfile()

        assert "USER 1000:1000" not in df
        assert "ENV HOME" not in df
        assert deferred._resolve_uid() == 0

        with pytest.raises(ValueError, match=r'.switch_user\("1000:1000"\)') as excinfo:
            deferred.switch_user("app").to_dockerfile()
        assert "switch_user('app') is ambiguous" in str(excinfo.value)
        with pytest.raises(ValueError, match="is ambiguous"):
            deferred.switch_user("app:app").to_dockerfile()
        with pytest.raises(ValueError, match="is ambiguous"):
            deferred.switch_user("1000:app").to_dockerfile()

    def test_deferred_reuse_preserves_an_active_nonroot_account(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=2000, gid=2000, name="builder", home="/srv/builder")
            .env({"HOME": "/srv/builder"})
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert "USER 1000:1000" not in df
        assert df.count("ENV HOME=") == 1
        assert "ENV HOME=/srv/builder" in df
        assert (
            "--mount=type=cache,target=/srv/builder/.cache/uv,sharing=locked,uid=2000,gid=2000"
            in df
        )
        assert spec._resolve_uid() == 2000
        assert spec._resolve_hf_home() == "/srv/builder/.cache/huggingface"

    def test_deferred_reuse_chown_names_switch_false_and_resolves_after_activation(
        self,
    ) -> None:
        deferred = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False
        )

        with pytest.raises(ValueError, match="switch=False") as excinfo:
            deferred.chown("/data")
        assert 'on_conflict="reuse"' in str(excinfo.value)

        df = deferred.switch_user("1000:1000").chown("/data").to_dockerfile()

        assert "RUN mkdir -p /data && chown -R 1000:1000 /data" in df

    @pytest.mark.parametrize(
        "activation",
        [
            pytest.param(lambda spec: spec.switch_user("1000:1000"), id="numeric-switch"),
            pytest.param(
                lambda spec: spec.switch_user("1000:1000", home="/var/lib/app"),
                id="numeric-switch-with-home",
            ),
            pytest.param(lambda spec: spec.switch_user("1000"), id="numeric-uid-only"),
        ],
    )
    def test_deferred_reuse_opts_in_to_home_operations_via_env_home(
        self, activation: Callable[[ImageSpec], ImageSpec]
    ) -> None:
        spec = activation(
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .env({"HOME": "/var/lib/app"})
        ).uv_pip_install("httpx")

        df = spec.to_dockerfile()

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert spec._resolve_uid() == 1000
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    def test_deferred_reuse_home_without_env_home_fails_closed(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .switch_user("1000:1000", home="/var/lib/app")
        )

        with pytest.raises(ValueError, match="does not know the reused account"):
            spec.to_dockerfile()

    def test_deferred_reuse_home_dependent_layer_names_the_env_home_opt_in(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .switch_user("1000:1000")
            .add_python("3.12")
        )

        with pytest.raises(ValueError, match="does not know its /etc/passwd home"):
            spec.to_dockerfile()

    def test_deferred_reuse_create_home_false_stays_disabled_after_activation(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                create_home=False,
                on_conflict="reuse",
                switch=False,
            )
            .switch_user("1000:1000")
        )

        assert spec._resolve_uid() == 1000
        assert spec._resolve_hf_home() is None
        with pytest.raises(ValueError, match="create_home=False"):
            spec.add_python("3.12").to_dockerfile()

    def test_reuse_keeps_the_identity_of_an_account_the_spec_already_created(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .switch_user("1000:1000")
            .uv_pip_install("httpx")
        )

        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    def test_later_reuse_updates_an_earlier_reused_identity(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="first",
                create_home=False,
                on_conflict="reuse",
                switch=False,
            )
            .user(
                uid=1000,
                gid=1000,
                name="second",
                home="/var/lib/app",
                on_conflict="reuse",
            )
            .switch_user("root")
            .switch_user("1000:1000")
        )

        df = spec.uv_pip_install("httpx").to_dockerfile()

        assert "--mount=type=cache,target=/var/lib/app/.cache/uv" in df
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    @pytest.mark.parametrize("activation", ["1000:1000", "app"], ids=["numeric", "named"])
    def test_reuse_updates_home_state_for_an_account_the_spec_created(
        self, activation: str
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, switch=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/var/lib/app",
                on_conflict="reuse",
            )
            .switch_user("root")
            .switch_user(activation)
        )

        df = spec.uv_pip_install("httpx").to_dockerfile()

        assert "--mount=type=cache,target=/var/lib/app/.cache/uv" in df
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    def test_deferred_reuse_reenables_home_for_an_account_created_without_one(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, switch=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .switch_user("1000:1000")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert "--mount=type=cache,target=/home/app/.cache/uv" in df
        assert spec._resolve_hf_home() == "/home/app/.cache/huggingface"

    def test_deferred_reuse_creating_a_different_home_leaves_passwd_home_disabled(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/srv/original",
                create_home=False,
                switch=False,
            )
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/srv/replacement",
                on_conflict="reuse",
                switch=False,
            )
            .switch_user("1000:1000")
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        # Reuse creates /srv/replacement but leaves the original passwd home untouched.
        assert "mkdir -p /srv/replacement" in df
        assert "ENV HOME" not in df
        assert "--mount=type=cache" not in df
        assert '"uv", "pip", "install", "--no-cache", "httpx"' in df
        assert spec._resolve_hf_home() is None

    def test_reuse_create_home_false_disables_a_previously_created_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", switch=False)
            .user(
                uid=1000,
                gid=1000,
                name="app",
                home="/var/lib/app",
                create_home=False,
                on_conflict="reuse",
            )
            .switch_user("root")
            .switch_user("1000:1000")
        )

        df = spec.uv_pip_install("httpx").to_dockerfile()

        assert "--mount=type=cache" not in df
        assert spec._resolve_hf_home() is None


class TestEnvHomeRenderContext:
    def test_root_env_home_drives_cache_mount_and_hf_home(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HOME": "/srv/app"})
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert "--mount=type=cache,target=/srv/app/.cache/uv,sharing=locked [" in df
        assert "/root/.cache/uv" not in df
        assert spec._resolve_hf_home() == "/srv/app/.cache/huggingface"

    def test_expanded_hf_home_is_not_statically_known(self) -> None:
        """The winning expanded HF_HOME cannot be resolved and must not fall through."""
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HF_HOME": "/old/hf"})
            .env({"HF_HOME": "$HOME/.cache/hf"}, expand=True)
        )

        assert spec._resolve_hf_home() is None

    def test_expand_true_with_a_literal_hf_home_stays_usable(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).env(
            {"HF_HOME": "/data/hf"}, expand=True
        )

        assert spec._resolve_hf_home() == "/data/hf"

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .env({"HOME": "/srv/app"})
                .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
                .uv_pip_install("httpx")
                .add_python("3.12"),
                id="env-before-user",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
                .env({"HOME": "/srv/app"})
                .uv_pip_install("httpx")
                .add_python("3.12"),
                id="env-after-user",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
                .switch_user("root")
                .switch_user("app")
                .env({"HOME": "/srv/app"})
                .uv_pip_install("httpx")
                .add_python("3.12"),
                id="env-after-bare-switch-user",
            ),
            pytest.param(
                ImageSpec.from_registry("base", pin_digest=False)
                .user(uid=1000, gid=1000, name="app", home="/var/lib/app")
                .switch_user("root")
                .switch_user("app", home="/var/lib/app")
                .env({"HOME": "/srv/app"})
                .uv_pip_install("httpx")
                .add_python("3.12"),
                id="env-after-explicit-switch-user",
            ),
        ],
    )
    def test_env_home_overrides_passwd_home_for_active_user(self, spec: ImageSpec) -> None:
        df = spec.to_dockerfile()

        assert "--mount=type=cache,target=/srv/app/.cache/uv,sharing=locked,uid=1000,gid=1000" in df
        assert "ENV UV_PYTHON_INSTALL_DIR=/srv/app/.local/share/uv/python" in df
        assert "ENV VIRTUAL_ENV=/srv/app/.venv" in df
        assert "/var/lib/app/.cache/uv" not in df
        assert spec._resolve_hf_home() == "/srv/app/.cache/huggingface"

    def test_create_home_false_with_env_home_stays_disabled_until_switch_user_opt_in(
        self,
    ) -> None:
        base = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
            .env({"HOME": "/srv/app"})
        )
        uv_df = base.uv_pip_install("httpx").to_dockerfile()

        assert "--mount=type=cache" not in uv_df
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in uv_df
        assert base._resolve_hf_home() is None
        with pytest.raises(ValueError, match="create_home=False"):
            base.add_python("3.12").to_dockerfile()

    def test_expand_true_with_literal_home_and_expanded_sibling_remains_usable(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")
            .env({"HOME": "/var/lib/app", "PYTHONPATH": "$APP_HOME/lib"}, expand=True)
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .uv_pip_install("httpx")
            .add_python("3.12")
        )

        df = spec.to_dockerfile()

        assert (
            "--mount=type=cache,target=/var/lib/app/.cache/uv,sharing=locked,uid=1000,gid=1000"
            in df
        )
        assert "ENV VIRTUAL_ENV=/var/lib/app/.venv" in df
        assert spec._resolve_hf_home() == "/var/lib/app/.cache/huggingface"

    @pytest.mark.parametrize(
        ("env_vars", "expand", "error_match"),
        [
            pytest.param({"HOME": "$BASE/app"}, True, "expand=True", id="expanded-var"),
            pytest.param({"HOME": ""}, False, "ENV HOME=''", id="empty"),
            pytest.param({"HOME": "rel/path"}, False, "ENV HOME='rel/path'", id="relative"),
            pytest.param({"HOME": "/a b"}, False, "ENV HOME='/a b'", id="whitespace"),
            pytest.param({"HOME": "/a,readonly"}, False, "ENV HOME='/a,readonly'", id="comma"),
        ],
    )
    def test_unresolvable_or_unsafe_env_home_disables_caches_and_fails_installers(
        self, env_vars: dict[str, str], expand: bool, error_match: str
    ) -> None:
        base = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .env(env_vars, expand=expand)
        )
        uv_df = base.uv_pip_install("httpx").to_dockerfile()
        yarn_df = base.yarn_install("eslint").to_dockerfile()

        assert "--mount=type=cache" not in uv_df
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in uv_df
        # yarn_install() renders without a home path, so an unknown home only
        # drops its optional cache mounts, including the npm bootstrap cache.
        assert 'RUN ["npm", "install", "-g", "yarn"]' in yarn_df
        assert "--mount" not in yarn_df
        assert base._resolve_hf_home() is None
        with pytest.raises(ValueError, match=error_match):
            base.add_python("3.12").to_dockerfile()

    @pytest.mark.parametrize(
        ("env_home", "expected_uv_target", "expected_hf_home"),
        [
            pytest.param("/", "/.cache/uv", "/.cache/huggingface", id="root-slash"),
            pytest.param(
                "/srv/app/",
                "/srv/app/.cache/uv",
                "/srv/app/.cache/huggingface",
                id="trailing-slash",
            ),
        ],
    )
    def test_trailing_slash_env_home_avoids_double_slashes(
        self, env_home: str, expected_uv_target: str, expected_hf_home: str
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HOME": env_home})
            .uv_pip_install("httpx")
        )

        df = spec.to_dockerfile()

        assert f"--mount=type=cache,target={expected_uv_target},sharing=locked [" in df
        assert "//.cache" not in df
        assert spec._resolve_hf_home() == expected_hf_home


class TestEnvXdgCacheHomeRenderContext:
    """``ENV XDG_CACHE_HOME`` selects pnpm's metadata cache across layers and stages."""

    @staticmethod
    def _base() -> ImageSpec:
        return ImageSpec.from_registry("node:22-slim", pin_digest=False)

    def test_literal_value_survives_user_changes_and_reaches_the_install(self) -> None:
        df = (
            self._base()
            .env({"XDG_CACHE_HOME": "/cache/xdg"})
            .user(uid=1000, gid=1000, name="app")
            .switch_user("1000:1000")
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "target=/cache/xdg/pnpm,sharing=locked,uid=1000,gid=1000" in df
        assert "/home/app/.cache/pnpm" not in df

    def test_later_literal_value_replaces_an_earlier_one(self) -> None:
        df = (
            self._base()
            .env({"XDG_CACHE_HOME": "/cache/old"})
            .env({"XDG_CACHE_HOME": "/cache/new"})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "target=/cache/new/pnpm,sharing=locked" in df
        assert "target=/cache/old/pnpm" not in df

    def test_empty_value_resets_to_the_home_cache(self) -> None:
        df = (
            self._base()
            .user(uid=1000, gid=1000, name="app")
            .env({"XDG_CACHE_HOME": "/cache/xdg"})
            .env({"XDG_CACHE_HOME": ""})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "target=/home/app/.cache/pnpm,sharing=locked,uid=1000,gid=1000" in df
        assert "/cache/xdg/pnpm" not in df

    @pytest.mark.parametrize(
        ("value", "expand"),
        [
            pytest.param("$CACHE_VAR", True, id="expanded-variable"),
            pytest.param("relative/cache", False, id="relative"),
            pytest.param("/cache/../other", False, id="parent-segment"),
        ],
    )
    def test_unusable_value_fails_closed_without_a_home_fallback(
        self, value: str, expand: bool
    ) -> None:
        df = (
            self._base()
            .user(uid=1000, gid=1000, name="app")
            .env({"XDG_CACHE_HOME": value}, expand=expand)
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert ".cache/pnpm" not in df
        assert "target=/home/app/.local/share/pnpm/store,sharing=locked,uid=1000,gid=1000" in df

    def test_value_inherits_from_a_parent_stage(self) -> None:
        parent = self._base().env({"XDG_CACHE_HOME": "/cache/xdg"}).with_stage("deps")
        df = (
            ImageSpec.from_stage(parent, pin_digest=False)
            .pnpm_install_lockfile(store_dir="/pnpm/store")
            .to_dockerfile()
        )
        child = df.split("FROM deps\n", 1)[1]

        assert "target=/cache/xdg/pnpm,sharing=locked" in child
        assert "/root/.cache/pnpm" not in child


class TestCustomShellTracking:
    def test_context_has_no_shell_by_default(self) -> None:
        assert RenderContext().shell is None

    def test_shell_layer_updates_the_context(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).shell(
            ["/bin/bash", "-euo", "pipefail", "-c"]
        )

        assert build_render_context(spec).shell == ("/bin/bash", "-euo", "pipefail", "-c")

    def test_child_stage_inherits_the_parent_shell(self) -> None:
        parent = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["cmd.exe", "/S", "/C"])
            .with_stage("parent")
        )
        child = ImageSpec.from_stage(parent).workdir("/app")

        assert build_render_context(child).shell == ("cmd.exe", "/S", "/C")

    def test_shell_inherits_across_two_stage_levels(self) -> None:
        grandparent = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/ash", "-c"])
            .with_stage("grandparent")
        )
        parent = ImageSpec.from_stage(grandparent).workdir("/app").with_stage("parent")
        child = ImageSpec.from_stage(parent).workdir("/srv")

        assert build_render_context(child).shell == ("/bin/ash", "-c")

    def test_child_shell_does_not_leak_into_the_parent_context(self) -> None:
        parent = ImageSpec.from_registry("base", pin_digest=False).with_stage("parent")
        child = ImageSpec.from_stage(parent).shell(["cmd.exe", "/S", "/C"])

        assert build_render_context(parent.spec).shell is None
        assert build_render_context(child).shell == ("cmd.exe", "/S", "/C")

    def test_latest_shell_wins_within_a_child_and_overrides_its_parent(self) -> None:
        parent = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/false"])
            .with_stage("parent")
        )
        child = ImageSpec.from_stage(parent).shell(["/bin/bash", "-ec"]).shell(["/bin/ash", "-c"])

        assert build_render_context(child).shell == ("/bin/ash", "-c")
        assert build_render_context(parent.spec).shell == ("/bin/false",)

    def test_layers_before_the_shell_keep_their_legacy_shell_form(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .shell(["cmd.exe", "/S", "/C"])
            .chown("/data")
            .to_dockerfile()
        )

        before_shell, after_shell = df.split('# shell(["cmd.exe", "/S", "/C"])', 1)
        assert "useradd -u 1000 -g 1000" in before_shell
        assert 'RUN ["/bin/sh"' not in before_shell
        assert 'RUN ["/bin/sh", "-c", "mkdir -p /data && chown -R 1000:1000 /data"]' in after_shell

    def test_run_script_uses_the_active_shell_in_portable_output(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-ec"])
            .run_script("echo $0")
            .to_dockerfile(buildkit=False)
        )

        assert 'RUN ["/bin/bash", "-ec", "echo $0\\n"]' in df

    def test_explicit_run_script_shell_wins_over_the_active_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)  # noqa: S604  # interpreter argv, not a subprocess shell
            .shell(["/bin/bash", "-ec"])
            .run_script("print(1)", shell="python3")
            .to_dockerfile()
        )

        assert "RUN <<'EOF' python3\nprint(1)\nEOF" in df

    def test_buildkit_heredoc_leaves_the_active_shell_implicit(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-ec"])
            .run_script("echo $0")
            .to_dockerfile()
        )

        assert "RUN <<'EOF'\necho $0\nEOF" in df
