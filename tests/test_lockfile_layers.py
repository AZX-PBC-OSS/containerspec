"""Dockerfile rendering tests for lockfile-driven ``uv`` and ``pnpm`` layers."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from containerspec import (
    BindMount,
    CacheMount,
    ImageSpec,
    SecretMount,
    SpecValidationError,
)
from containerspec.layers import RunMount
from tests.conftest import exec_run_argv, single_run


class TestUvSyncRendering:
    """``uv_sync()`` renders one exec-form sync with the cache mode it can use."""

    _ROOT_CACHE = "/root/.cache/uv"

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

    def test_renders_one_exec_form_sync_mounted_on_the_root_uv_cache(self) -> None:
        df = self._spec().uv_sync().to_dockerfile()

        assert "# uv_sync()" in df
        assert (
            f"RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            f'["uv", "sync", "--link-mode=copy", "--cache-dir", "{self._ROOT_CACHE}", "--locked"]'
        ) in df
        assert df.count('"uv", "sync"') == 1

    def test_renders_every_selected_option_in_a_deterministic_order(self) -> None:
        df = (
            self._spec()
            .uv_sync(
                frozen=True,
                no_dev=True,
                no_install_project=True,
                no_install_workspace=True,
                no_editable=True,
                compile_bytecode=True,
                active=True,
                group=("test", "dev"),
                no_group=("docs",),
                extra=("cli",),
            )
            .to_dockerfile()
        )

        assert single_run(df) == [
            "uv",
            "sync",
            "--link-mode=copy",
            "--cache-dir",
            self._ROOT_CACHE,
            "--frozen",
            "--no-dev",
            "--no-install-project",
            "--no-install-workspace",
            "--no-editable",
            "--compile-bytecode",
            "--active",
            "--group",
            "dev",
            "--group",
            "test",
            "--no-group",
            "docs",
            "--extra",
            "cli",
        ]

    def test_only_group_and_all_extras_select_the_groups_and_extras(self) -> None:
        df = (
            self._spec()
            .uv_sync(locked=False, only_group=("docs",), all_extras=True)
            .to_dockerfile()
        )

        assert single_run(df) == [
            "uv",
            "sync",
            "--link-mode=copy",
            "--cache-dir",
            self._ROOT_CACHE,
            "--no-locked",
            "--no-frozen",
            "--only-group",
            "docs",
            "--all-extras",
        ]
        assert '# uv_sync(locked=False, only_group=["docs"], all_extras=True)' in df

    def test_workspace_packages_render_after_all_extras(self) -> None:
        df = self._spec().uv_sync(all_extras=True, package=("member-b", "member-a")).to_dockerfile()

        assert single_run(df)[-5:] == [
            "--all-extras",
            "--package",
            "member-a",
            "--package",
            "member-b",
        ]
        assert '# uv_sync(all_extras=True, package=["member-a", "member-b"])' in df

    def test_all_packages_selects_every_workspace_member(self) -> None:
        df = self._spec().uv_sync(all_extras=True, all_packages=True).to_dockerfile()

        assert single_run(df)[-2:] == ["--all-extras", "--all-packages"]
        assert "# uv_sync(all_extras=True, all_packages=True)" in df

    def test_a_two_stage_workspace_build_selects_the_member_in_both_syncs(self) -> None:
        df = (
            self._spec()
            .workdir("/app")
            .uv_sync(no_install_workspace=True, package="member-a")
            .uv_sync(no_editable=True, no_cache=True, package="member-a")
            .to_dockerfile()
        )

        runs = [exec_run_argv(line) for line in df.splitlines() if line.startswith("RUN ")]
        assert runs[0][-3:] == ["--no-install-workspace", "--package", "member-a"]
        assert runs[1][-3:] == ["--no-editable", "--package", "member-a"]
        assert '# uv_sync(no_install_workspace=True, package=["member-a"])' in df
        assert '# uv_sync(no_editable=True, no_cache=True, package=["member-a"])' in df

    def test_never_sets_the_link_mode_as_an_environment_variable(self) -> None:
        df = self._spec().uv_sync().to_dockerfile()

        assert "ENV UV_LINK_MODE" not in df

    def test_mounts_the_active_user_cache_and_syncs_as_that_user(self) -> None:
        df = self._spec().user(uid=1000, gid=1001, name="app").uv_sync().to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=1001 "
            '["uv", "sync", "--link-mode=copy", "--cache-dir", "/home/app/.cache/uv", "--locked"]'
        ) in df

    def test_custom_env_home_moves_the_cache_mount(self) -> None:
        df = self._spec().env({"HOME": "/var/lib/app"}).uv_sync().to_dockerfile()

        assert "--mount=type=cache,target=/var/lib/app/.cache/uv" in df
        assert '"--cache-dir", "/var/lib/app/.cache/uv"' in df

    def test_a_callers_cache_mount_on_the_uv_cache_replaces_the_derived_mount(self) -> None:
        df = (
            self._spec()
            .uv_sync(mounts=[CacheMount(self._ROOT_CACHE, sharing="shared", id="team/uv")])
            .to_dockerfile()
        )

        assert (
            f"RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=shared,id=team/uv "
            f'["uv", "sync", "--link-mode=copy", "--cache-dir", "{self._ROOT_CACHE}", "--locked"]'
        ) in df
        assert df.count(f"target={self._ROOT_CACHE}") == 1

    def test_cache_override_deduplicates_a_normalized_home_target(self) -> None:
        df = (
            self._spec()
            .env({"HOME": "/var/lib/app/./"})
            .uv_sync(mounts=[CacheMount("/var/lib/app/.cache/uv", sharing="shared")])
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert "target=/var/lib/app/.cache/uv,sharing=shared" in df
        assert '"--cache-dir", "/var/lib/app/.cache/uv"' in df

    def test_caller_mounts_follow_the_derived_cache_mount(self) -> None:
        df = (
            self._spec()
            .uv_sync(
                mounts=[
                    CacheMount("/var/cache/build"),
                    SecretMount("build_token"),
                ]
            )
            .to_dockerfile()
        )

        assert (
            f"RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            "--mount=type=cache,target=/var/cache/build,sharing=locked "
            "--mount=type=secret,id=build_token "
            f'["uv", "sync", "--link-mode=copy", "--cache-dir", "{self._ROOT_CACHE}", "--locked"]'
        ) in df
        assert (
            '# uv_sync() mounts=[CacheMount(target="/var/cache/build", sharing="locked"), '
            'SecretMount(id="build_token")]'
        ) in df

    @pytest.mark.parametrize(
        "context",
        [
            pytest.param("portable", id="portable"),
            pytest.param("unknown-user", id="unknown-user"),
            pytest.param("no-home-account", id="no-home-account"),
        ],
    )
    def test_syncs_without_a_cache_when_no_cache_mount_can_be_created(self, context: str) -> None:
        spec = self._spec()
        if context == "portable":
            df = spec.uv_sync().to_dockerfile(buildkit=False)
        elif context == "unknown-user":
            df = spec.switch_user("nobody").uv_sync().to_dockerfile()
        else:
            df = (
                spec.user(uid=1000, gid=1000, name="app", create_home=False)
                .uv_sync()
                .to_dockerfile()
            )

        assert '["uv", "sync", "--no-cache", "--locked"]' in df
        assert "--link-mode=copy" not in df
        assert "--cache-dir" not in df
        assert "type=cache" not in df

    def test_unrelated_cache_does_not_enable_uv_cache_for_an_unknown_user(self) -> None:
        df = (
            self._spec()
            .switch_user("nobody")
            .uv_sync(mounts=[CacheMount("/var/cache/build", uid=65534)])
            .to_dockerfile()
        )

        assert "--mount=type=cache,target=/var/cache/build,sharing=locked,uid=65534" in df
        assert '["uv", "sync", "--no-cache", "--locked"]' in df
        assert "--link-mode=copy" not in df
        assert "--cache-dir" not in df

    @pytest.mark.parametrize(
        ("uid", "expected_cache_args", "mount_count"),
        [
            pytest.param(None, '"--no-cache"', 0, id="owner-unavailable"),
            pytest.param(
                65534,
                '"--link-mode=copy", "--cache-dir", "/home/nobody/.cache/uv"',
                1,
                id="explicit-owner",
            ),
        ],
    )
    def test_same_target_cache_override_requires_a_renderable_mount(
        self, uid: int | None, expected_cache_args: str, mount_count: int
    ) -> None:
        target = "/home/nobody/.cache/uv"
        df = (
            self._spec()
            .switch_user("nobody", home="/home/nobody")
            .uv_sync(mounts=[CacheMount(target, uid=uid, gid=uid)])
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == mount_count
        assert f'["uv", "sync", {expected_cache_args}, "--locked"]' in df

    def test_an_active_shell_does_not_change_the_command(self) -> None:
        df = (
            self._spec()
            .shell(["/bin/bash", "-euo", "pipefail", "-c"])
            .uv_sync(frozen=True)
            .to_dockerfile()
        )

        assert (
            f"RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            f'["uv", "sync", "--link-mode=copy", "--cache-dir", "{self._ROOT_CACHE}", "--frozen"]'
        ) in df

    def test_comments_false_drops_only_the_annotation(self) -> None:
        df = self._spec().uv_sync().to_dockerfile(comments=False)

        assert "# uv_sync" not in df
        assert (
            f'RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=locked ["uv", "sync"' in df
        )

    @pytest.mark.parametrize(
        "configure",
        [
            pytest.param(lambda spec: spec, id="root"),
            pytest.param(lambda spec: spec.user(uid=1000, gid=1001, name="app"), id="user"),
            pytest.param(lambda spec: spec.env({"HOME": "/var/lib/app"}), id="custom-home"),
        ],
    )
    def test_no_cache_omits_the_derived_mount_and_syncs_uncached(
        self, configure: Callable[[ImageSpec], ImageSpec]
    ) -> None:
        df = configure(self._spec()).uv_sync(no_cache=True).to_dockerfile()

        assert 'RUN ["uv", "sync", "--no-cache", "--locked"]' in df
        assert "--mount=type=cache" not in df
        assert "# uv_sync(no_cache=True)" in df

    def test_no_cache_combines_with_the_other_options_in_a_deterministic_order(self) -> None:
        df = (
            self._spec()
            .uv_sync(
                frozen=True,
                no_dev=True,
                no_install_workspace=True,
                no_editable=True,
                no_cache=True,
                compile_bytecode=True,
            )
            .to_dockerfile()
        )

        assert single_run(df) == [
            "uv",
            "sync",
            "--no-cache",
            "--frozen",
            "--no-dev",
            "--no-install-workspace",
            "--no-editable",
            "--compile-bytecode",
        ]
        assert (
            "# uv_sync(frozen=True, no_dev=True, no_install_workspace=True, "
            "no_editable=True, no_cache=True, compile_bytecode=True)" in df
        )

    def test_no_cache_preserves_unrelated_mounts_in_caller_order(self) -> None:
        df = (
            self._spec()
            .uv_sync(
                no_cache=True,
                mounts=[
                    CacheMount("/var/cache/ccache"),
                    BindMount("/app/uv.lock", source="uv.lock", content_hash="sha256:abc"),
                    SecretMount("build_token"),
                ],
            )
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/var/cache/ccache,sharing=locked "
            "--mount=type=bind,source=uv.lock,target=/app/uv.lock "
            '--mount=type=secret,id=build_token ["uv", "sync", "--no-cache", "--locked"]'
        ) in df
        assert "target=/root/.cache/uv" not in df

    @pytest.mark.parametrize(
        "context",
        [
            pytest.param("portable", id="portable"),
            pytest.param("unknown-user", id="unknown-user"),
            pytest.param("no-home-account", id="no-home-account"),
        ],
    )
    def test_no_cache_adds_no_duplicate_flag_without_a_derived_mount(self, context: str) -> None:
        spec = self._spec()
        if context == "portable":
            df = spec.uv_sync(no_cache=True).to_dockerfile(buildkit=False, comments=False)
            plain = spec.uv_sync().to_dockerfile(buildkit=False, comments=False)
        elif context == "unknown-user":
            df = spec.switch_user("nobody").uv_sync(no_cache=True).to_dockerfile(comments=False)
            plain = spec.switch_user("nobody").uv_sync().to_dockerfile(comments=False)
        else:
            df = (
                spec.user(uid=1000, gid=1000, name="app", create_home=False)
                .uv_sync(no_cache=True)
                .to_dockerfile(comments=False)
            )
            plain = (
                spec.user(uid=1000, gid=1000, name="app", create_home=False)
                .uv_sync()
                .to_dockerfile(comments=False)
            )

        assert df.count('["uv", "sync", "--no-cache", "--locked"]') == 1
        assert df == plain

    @pytest.mark.parametrize(
        ("configure", "target"),
        [
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1000, name="app", create_home=False),
                "/home/app/.cache/uv",
                id="default-effective-home",
            ),
            pytest.param(
                lambda spec: spec.user(
                    uid=1000, gid=1000, name="app", create_home=False, home="/srv/app"
                ),
                "/srv/app/.cache/uv",
                id="custom-effective-home",
            ),
            pytest.param(
                lambda spec: spec.user(
                    uid=1000, gid=1000, name="app", create_home=False, switch=False
                ).switch_user("app"),
                "/home/app/.cache/uv",
                id="switched-create-home-false",
            ),
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1000, name="app", create_home=False).env(
                    {"HOME": "/var/lib/app"}
                ),
                "/var/lib/app/.cache/uv",
                id="env-home-override",
            ),
        ],
    )
    def test_explicit_cache_mount_is_honored_for_create_home_false_accounts(
        self, configure: Callable[[ImageSpec], ImageSpec], target: str
    ) -> None:
        df = (
            configure(self._spec())
            .uv_sync(mounts=[CacheMount(target, sharing="shared")])
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert (
            f"RUN --mount=type=cache,target={target},sharing=shared,uid=1000,gid=1000 "
            f'["uv", "sync", "--link-mode=copy", "--cache-dir", "{target}", "--locked"]'
        ) in df

    @pytest.mark.parametrize(
        ("configure", "buildkit", "target"),
        [
            pytest.param(lambda spec: spec, True, "/root/.cache/uv", id="root-buildkit"),
            pytest.param(lambda spec: spec, False, "/root/.cache/uv", id="root-portable"),
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1001, name="app"),
                True,
                "/home/app/.cache/uv",
                id="named-user",
            ),
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1000, name="app", create_home=False),
                True,
                "/home/app/.cache/uv",
                id="create-home-false-buildkit",
            ),
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1000, name="app", create_home=False),
                False,
                "/home/app/.cache/uv",
                id="create-home-false-portable",
            ),
            pytest.param(
                lambda spec: spec.user(
                    uid=1000, gid=1000, name="app", create_home=False, home="/srv/app"
                ),
                True,
                "/srv/app/.cache/uv",
                id="create-home-false-custom-home",
            ),
            pytest.param(
                lambda spec: spec.user(
                    uid=1000, gid=1000, name="app", create_home=False, switch=False
                ).switch_user("app"),
                True,
                "/home/app/.cache/uv",
                id="switched-create-home-false",
            ),
            pytest.param(
                lambda spec: spec.switch_user("nobody", home="/home/nobody"),
                True,
                "/home/nobody/.cache/uv",
                id="unrenderable-cache-mount",
            ),
            pytest.param(
                lambda spec: spec.env({"HOME": "/var/lib/app/./"}),
                True,
                "/var/lib/app/.cache/uv",
                id="normalized-custom-home",
            ),
        ],
    )
    def test_no_cache_rejects_a_cache_mount_on_the_uv_cache(
        self,
        configure: Callable[[ImageSpec], ImageSpec],
        buildkit: bool,
        target: str,
    ) -> None:
        spec = configure(self._spec()).uv_sync(
            no_cache=True, mounts=[CacheMount(target, sharing="shared")]
        )
        match = r"uv_sync\(no_cache=True\).*CacheMount.*persistent cache"

        with pytest.raises(SpecValidationError, match=match):
            spec.to_dockerfile(buildkit=buildkit)
        with pytest.raises(SpecValidationError, match=match):
            spec.content_hash(client=None, buildkit=buildkit)
        with pytest.raises(SpecValidationError, match=match):
            spec.tag("app", client=None, buildkit=buildkit)

    @pytest.mark.parametrize(
        ("configure", "mount", "expected_flag"),
        [
            pytest.param(
                lambda spec: spec.switch_user("nobody"),
                CacheMount("/root/.cache/uv", uid=65534, gid=65534),
                "--mount=type=cache,target=/root/.cache/uv,sharing=locked,uid=65534,gid=65534",
                id="unknown-user",
            ),
            pytest.param(
                lambda spec: spec.user(uid=1000, gid=1000, name="app", create_home=False).env(
                    {"HOME": "$CUSTOM"}, expand=True
                ),
                CacheMount("/home/app/.cache/uv"),
                "--mount=type=cache,target=/home/app/.cache/uv,sharing=locked,uid=1000,gid=1000",
                id="expanded-env-home",
            ),
        ],
    )
    def test_no_cache_allows_a_cache_mount_when_the_uv_cache_is_unknown(
        self,
        configure: Callable[[ImageSpec], ImageSpec],
        mount: CacheMount,
        expected_flag: str,
    ) -> None:
        df = configure(self._spec()).uv_sync(no_cache=True, mounts=[mount]).to_dockerfile()

        assert f'RUN {expected_flag} ["uv", "sync", "--no-cache", "--locked"]' in df

    @pytest.mark.parametrize(
        ("mount", "match"),
        [
            pytest.param(
                BindMount("/app/uv.lock", source="uv.lock", content_hash="sha256:abc"),
                r"uv_sync\(mounts=\[BindMount.*requires BuildKit",
                id="bind",
            ),
            pytest.param(
                SecretMount("build_token"),
                r"uv_sync\(mounts=\[SecretMount.*requires BuildKit",
                id="secret",
            ),
        ],
    )
    @pytest.mark.parametrize("no_cache", [False, True], ids=["cached", "uncached"])
    def test_portable_rendering_rejects_mounts_it_cannot_express(
        self, mount: RunMount, match: str, no_cache: bool
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            self._spec().uv_sync(no_cache=no_cache, mounts=[mount]).to_dockerfile(buildkit=False)


class TestPnpmSetupRendering:
    """``pnpm_setup()`` bootstraps pnpm where the active user can write."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("node:22-slim", pin_digest=False)

    def test_installs_into_the_root_global_prefix(self) -> None:
        df = self._spec().pnpm_setup().to_dockerfile()

        assert "# pnpm_setup()" in df
        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]'
        ) in df
        assert "ENV PNPM_HOME=/opt/pnpm\nENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH" in df

    def test_pins_the_bootstrap_release(self) -> None:
        df = self._spec().pnpm_setup("9.12.3").to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]'
        ) in df
        assert '# pnpm_setup("9.12.3")' in df

    def test_non_root_installs_under_its_own_home(self) -> None:
        df = self._spec().user(uid=1000, gid=1001, name="app").pnpm_setup().to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/home/app/.npm,sharing=locked,uid=1000,gid=1001 "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/home/app/.local", "pnpm"]'
        ) in df
        assert (
            "ENV PNPM_HOME=/home/app/.local/share/pnpm\n"
            "ENV PATH=/home/app/.local/share/pnpm/bin:/home/app/.local/share/pnpm:"
            "/home/app/.local/bin:$PATH"
        ) in df
        assert "/opt/pnpm" not in df

    def test_reused_account_installs_under_the_home_it_reports(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app", home="/srv/app", on_conflict="reuse")
            .pnpm_setup()
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/srv/app/.npm,sharing=locked,uid=1000,gid=1000 "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/srv/app/.local", "pnpm"]'
        ) in df
        assert "ENV PNPM_HOME=/srv/app/.local/share/pnpm" in df
        assert (
            "ENV PATH=/srv/app/.local/share/pnpm/bin:/srv/app/.local/share/pnpm:"
            "/srv/app/.local/bin:$PATH"
        ) in df

    def test_custom_env_home_moves_the_install(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app")
            .env({"HOME": "/var/lib/app"})
            .pnpm_setup()
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/var/lib/app/.npm,sharing=locked,uid=1000,gid=1000 "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/var/lib/app/.local", "pnpm"]'
        ) in df
        assert "ENV PNPM_HOME=/var/lib/app/.local/share/pnpm" in df

    def test_create_home_false_accepts_a_provisioned_home_opt_in(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app", create_home=False, home="/var/lib/app")
            .chown("/var/lib/app")
            .switch_user("app", home="/var/lib/app")
            .pnpm_setup()
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/var/lib/app/.npm,sharing=locked,uid=1000,gid=1000 "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/var/lib/app/.local", "pnpm"]'
        ) in df
        assert "ENV PNPM_HOME=/var/lib/app/.local/share/pnpm" in df

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_renders_the_npm_mount_only_when_buildkit_is_enabled(self, buildkit: bool) -> None:
        df = self._spec().pnpm_setup().to_dockerfile(buildkit=buildkit)

        if buildkit:
            assert (
                "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
                '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]'
            ) in df
        else:
            assert df == (
                "FROM node:22-slim\n\n"
                "# pnpm_setup()\n"
                'RUN ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]\n'
                "ENV PNPM_HOME=/opt/pnpm\n"
                "ENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH\n"
            )

    @pytest.mark.parametrize(
        "configure",
        [
            pytest.param(lambda spec: spec.switch_user("nobody"), id="unknown-user"),
            pytest.param(
                lambda spec: spec.switch_user("nobody", home="/home/nobody"),
                id="unknown-owner-known-home",
            ),
        ],
    )
    def test_omits_the_npm_mount_when_the_owner_is_not_statically_known(
        self, configure: Callable[[ImageSpec], ImageSpec]
    ) -> None:
        df = configure(self._spec()).pnpm_setup().to_dockerfile()

        assert (
            'RUN ["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/home/nobody/.local", "pnpm"]'
        ) in df
        assert "--mount" not in df

    def test_numeric_non_root_user_with_a_known_home_mounts_the_npm_cache(self) -> None:
        df = self._spec().switch_user("1000:1000", home="/home/app").pnpm_setup().to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/home/app/.npm,sharing=locked,uid=1000,gid=1000 "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", '
            '"/home/app/.local", "pnpm"]'
        ) in df

    def test_omits_the_npm_mount_when_env_home_expansion_is_unresolved(self) -> None:
        # Root installs into the npm global prefix without reading the home, so
        # only the optional npm cache mount depends on the expanded ENV HOME.
        df = self._spec().env({"HOME": "$CUSTOM"}, expand=True).pnpm_setup().to_dockerfile()

        assert 'RUN ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]' in df
        assert "--mount" not in df

    def test_an_active_shell_does_not_change_the_command(self) -> None:
        df = (
            self._spec()
            .shell(["/bin/bash", "-euo", "pipefail", "-c"])
            .pnpm_setup("9.12.3")
            .to_dockerfile()
        )

        assert single_run(df) == [
            "npm",
            "install",
            "-g",
            "--no-fund",
            "--no-audit",
            "pnpm@9.12.3",
        ]

    def test_derives_the_release_from_a_container_manifest_in_one_exec_form_run(self) -> None:
        df = self._spec().pnpm_setup(package_json="/app/package.json").to_dockerfile()

        assert '# pnpm_setup(package_json="/app/package.json")' in df
        assert 'RUN --mount=type=cache,target=/root/.npm,sharing=locked ["node", "-e"' in df
        args = single_run(df)
        assert args[:2] == ["node", "-e"]
        assert args[3:] == ["--", "/app/package.json"]
        assert "--no-fund" in args[2]
        assert "--no-audit" in args[2]
        assert "ENV PNPM_HOME=/opt/pnpm\nENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH" in df

    def test_non_root_manifest_derivation_installs_under_its_own_home(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_setup(package_json="/app/package.json")
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/home/app/.npm,sharing=locked,uid=1000,gid=1001 " in df
        )
        bootstrap_line = next(line for line in df.splitlines() if '"node", "-e"' in line)
        assert exec_run_argv(bootstrap_line)[3:] == [
            "--",
            "/app/package.json",
            "/home/app/.local",
        ]
        assert "ENV PNPM_HOME=/home/app/.local/share/pnpm" in df
        assert (
            "ENV PATH=/home/app/.local/share/pnpm/bin:/home/app/.local/share/pnpm:"
            "/home/app/.local/bin:$PATH"
        ) in df

    def test_the_manifest_path_renders_normalized(self) -> None:
        normalized = self._spec().pnpm_setup(package_json="//app/./package.json").to_dockerfile()

        assert (
            normalized == self._spec().pnpm_setup(package_json="/app/package.json").to_dockerfile()
        )
        assert single_run(normalized)[3:] == ["--", "/app/package.json"]

    def test_portable_manifest_derivation_omits_the_mount(self) -> None:
        df = self._spec().pnpm_setup(package_json="/app/package.json").to_dockerfile(buildkit=False)

        assert "--mount" not in df
        assert single_run(df)[3:] == ["--", "/app/package.json"]

    def test_the_manifest_comment_is_omitted_without_comments(self) -> None:
        df = self._spec().pnpm_setup(package_json="/app/package.json").to_dockerfile(comments=False)

        assert "# pnpm_setup" not in df
        assert single_run(df)[3:] == ["--", "/app/package.json"]

    def test_manifest_derivation_fails_closed_when_a_non_root_home_cannot_be_resolved(
        self,
    ) -> None:
        spec = (
            self._spec()
            .user(uid=1000, gid=1000, name="app")
            .env({"HOME": "$APP_HOME"}, expand=True)
        )

        with pytest.raises(SpecValidationError, match="variable expansion"):
            spec.pnpm_setup(package_json="/app/package.json").to_dockerfile()

    @pytest.mark.parametrize(
        ("context", "match"),
        [
            pytest.param("numeric", "numeric USER", id="unknown-numeric-user"),
            pytest.param("expanded-home", "variable expansion", id="expanded-env-home"),
            pytest.param("unsafe-home", "not a safe absolute", id="unsafe-env-home"),
        ],
    )
    def test_fails_closed_when_a_non_root_home_cannot_be_resolved(
        self, context: str, match: str
    ) -> None:
        spec = self._spec()
        if context == "numeric":
            spec = spec.switch_user("1000")
        elif context == "expanded-home":
            spec = spec.user(uid=1000, gid=1000, name="app").env({"HOME": "$APP_HOME"}, expand=True)
        else:
            spec = spec.user(uid=1000, gid=1000, name="app").env({"HOME": "relative/home"})

        with pytest.raises(SpecValidationError, match=match):
            spec.pnpm_setup().to_dockerfile()


class TestPnpmInstallLockfileRendering:
    """``pnpm_install_lockfile()`` installs the lockfile into its cache mounts."""

    _ROOT_STORE = "/root/.local/share/pnpm/store"
    _ROOT_CACHE = "/root/.cache/pnpm"
    _DISABLE_GVS = "--config.enable-global-virtual-store=false"

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("node:22-slim", pin_digest=False)

    def test_installs_the_frozen_lockfile_into_the_store_and_metadata_caches(self) -> None:
        df = self._spec().pnpm_install_lockfile().to_dockerfile()

        assert "# pnpm_install_lockfile()" in df
        assert (
            f"RUN --mount=type=cache,target={self._ROOT_STORE},sharing=locked "
            f"--mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{self._ROOT_STORE}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df
        assert df.count('"pnpm", "install"') == 1

    def test_renders_every_selected_option_in_a_deterministic_order(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                frozen_lockfile=False, prod=True, offline=True, ignore_scripts=True
            )
            .to_dockerfile()
        )

        assert single_run(df) == [
            "pnpm",
            "install",
            "--no-frozen-lockfile",
            "--prod",
            "--offline",
            "--ignore-scripts",
            "--store-dir",
            self._ROOT_STORE,
            self._DISABLE_GVS,
        ]
        assert (
            "# pnpm_install_lockfile(frozen_lockfile=False, prod=True, offline=True, "
            "ignore_scripts=True)"
        ) in df

    def test_non_root_creates_each_cache_parent_before_mounting_it(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        guard = 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm", "/home/app/.cache"]'
        mounted = (
            "RUN --mount=type=cache,target=/home/app/.local/share/pnpm/store,"
            "sharing=locked,uid=1000,gid=1001 "
            "--mount=type=cache,target=/home/app/.cache/pnpm,sharing=locked,uid=1000,gid=1001 "
            '["pnpm", "install", "--frozen-lockfile", '
            '"--store-dir", "/home/app/.local/share/pnpm/store", '
            f'"{self._DISABLE_GVS}"]'
        )
        assert f"{guard}\n{mounted}" in df

    def test_root_never_creates_a_store_parent(self) -> None:
        df = self._spec().pnpm_install_lockfile().to_dockerfile()

        assert '"mkdir"' not in df

    def test_a_callers_cache_mount_on_the_store_replaces_the_derived_mount(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                mounts=[CacheMount(self._ROOT_STORE, sharing="shared", id="pnpm-store")]
            )
            .to_dockerfile()
        )

        assert (
            f"RUN --mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            f"--mount=type=cache,target={self._ROOT_STORE},sharing=shared,id=pnpm-store "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{self._ROOT_STORE}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df
        assert df.count("--mount=type=cache") == 2

    @pytest.mark.parametrize(
        ("mount", "expected_flag"),
        [
            pytest.param(
                BindMount(_ROOT_STORE, source="store", content_hash=""),
                f"--mount=type=bind,source=store,target={_ROOT_STORE}",
                id="bind-mount",
            ),
            pytest.param(
                SecretMount("store", target=_ROOT_STORE),
                f"--mount=type=secret,id=store,target={_ROOT_STORE}",
                id="secret-mount",
            ),
        ],
    )
    def test_a_caller_non_cache_mount_on_the_store_suppresses_the_derived_mount(
        self, mount: RunMount, expected_flag: str
    ) -> None:
        df = self._spec().pnpm_install_lockfile(mounts=[mount]).to_dockerfile()

        assert expected_flag in df
        assert df.count(f"target={self._ROOT_STORE}") == 1
        assert f"type=cache,target={self._ROOT_STORE}" not in df
        assert f'"--store-dir", "{self._ROOT_STORE}", "{self._DISABLE_GVS}"' in df

    def test_non_root_caller_store_mount_keeps_the_parent_guard(self) -> None:
        store = "/home/app/.local/share/pnpm/store"
        cache = "/home/app/.cache/pnpm"
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(mounts=[CacheMount(store, sharing="shared", id="team/pnpm")])
            .to_dockerfile()
        )

        assert 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm", "/home/app/.cache"]' in df
        assert (
            f"RUN --mount=type=cache,target={cache},sharing=locked,uid=1000,gid=1001 "
            f"--mount=type=cache,target={store},sharing=shared,id=team/pnpm,uid=1000,gid=1001 "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df
        assert df.count("--mount=type=cache") == 2

    @pytest.mark.parametrize(
        ("uid", "expect_store"),
        [
            pytest.param(None, False, id="owner-unavailable"),
            pytest.param(65534, True, id="explicit-owner"),
        ],
    )
    def test_same_target_store_override_requires_a_renderable_mount(
        self, uid: int | None, expect_store: bool
    ) -> None:
        store = "/home/nobody/.local/share/pnpm/store"
        df = (
            self._spec()
            .switch_user("nobody", home="/home/nobody")
            .pnpm_install_lockfile(mounts=[CacheMount(store, uid=uid, gid=uid)])
            .to_dockerfile()
        )

        # Without a statically known owner neither mount is renderable, and a
        # caller-owned store mount does not make the derived metadata cache one.
        assert df.count("--mount=type=cache") == int(expect_store)
        assert ('"--store-dir"' in df) is expect_store
        assert (f'"{self._DISABLE_GVS}"' in df) is expect_store
        assert ('RUN ["mkdir"' in df) is expect_store

    def test_cache_override_deduplicates_a_normalized_home_target(self) -> None:
        store = "/var/lib/app/.local/share/pnpm/store"
        cache = "/var/lib/app/.cache/pnpm"
        df = (
            self._spec()
            .env({"HOME": "/var/lib/app/./"})
            .pnpm_install_lockfile(mounts=[CacheMount(store, sharing="shared")])
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 2
        assert f"target={store},sharing=shared" in df
        assert f"target={cache},sharing=locked" in df
        assert f'"--store-dir", "{store}", "{self._DISABLE_GVS}"' in df

    def test_caller_mounts_follow_the_derived_cache_mounts(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                mounts=[CacheMount("/var/cache/build"), SecretMount("npm_token")]
            )
            .to_dockerfile()
        )

        assert (
            f"RUN --mount=type=cache,target={self._ROOT_STORE},sharing=locked "
            f"--mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            "--mount=type=cache,target=/var/cache/build,sharing=locked "
            "--mount=type=secret,id=npm_token "
            '["pnpm", "install", "--frozen-lockfile", '
            f'"--store-dir", "{self._ROOT_STORE}", "{self._DISABLE_GVS}"]'
        ) in df
        assert (
            '# pnpm_install_lockfile() mounts=[CacheMount(target="/var/cache/build", '
            'sharing="locked"), SecretMount(id="npm_token")]'
        ) in df

    @pytest.mark.parametrize(
        "context",
        [
            pytest.param("portable", id="portable"),
            pytest.param("unknown-user", id="unknown-user"),
            pytest.param("no-home-account", id="no-home-account"),
        ],
    )
    def test_installs_without_a_store_override_when_no_cache_mount_can_be_created(
        self, context: str
    ) -> None:
        spec = self._spec()
        if context == "portable":
            df = spec.pnpm_install_lockfile().to_dockerfile(buildkit=False)
        elif context == "unknown-user":
            df = spec.switch_user("nobody").pnpm_install_lockfile().to_dockerfile()
        else:
            df = (
                spec.user(uid=1000, gid=1000, name="app", create_home=False)
                .pnpm_install_lockfile()
                .to_dockerfile()
            )

        assert 'RUN ["pnpm", "install", "--frozen-lockfile"]' in df
        assert "--store-dir" not in df
        assert "--config.enable-global-virtual-store" not in df
        assert "type=cache" not in df
        assert '"mkdir"' not in df

    def test_explicit_store_mount_is_honored_for_create_home_false_accounts(self) -> None:
        store = "/home/app/.local/share/pnpm/store"
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .pnpm_install_lockfile(mounts=[CacheMount(store, sharing="shared")])
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert 'RUN ["mkdir"' not in df
        assert (
            f"RUN --mount=type=cache,target={store},sharing=shared,uid=1000,gid=1000 "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_a_legacy_unnormalized_home_keeps_the_derived_mount_spelling(self) -> None:
        df = (
            self._spec()
            .env({"HOME": "/var/lib/app/./"})
            .switch_user("1000:1000")
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        # The derived store mount keeps the raw home spelling, while the metadata
        # mount, the argument, and the parent guard name canonical targets.
        assert 'RUN ["mkdir", "-p", "/var/lib/app/.local/share/pnpm", "/var/lib/app/.cache"]' in df
        assert (
            "RUN --mount=type=cache,target=/var/lib/app/./.local/share/pnpm/store,"
            "sharing=locked,uid=1000,gid=1000 "
            "--mount=type=cache,target=/var/lib/app/.cache/pnpm,sharing=locked,uid=1000,gid=1000 "
            '["pnpm", "install", "--frozen-lockfile", '
            '"--store-dir", "/var/lib/app/.local/share/pnpm/store", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_an_active_shell_does_not_change_the_command(self) -> None:
        df = (
            self._spec()
            .shell(["/bin/bash", "-euo", "pipefail", "-c"])
            .pnpm_install_lockfile(frozen_lockfile=False)
            .to_dockerfile()
        )

        assert '"pnpm", "install", "--no-frozen-lockfile"' in df

    def test_comments_false_drops_only_the_annotation(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                mounts=[CacheMount("/var/cache/build"), SecretMount("npm_token")]
            )
            .to_dockerfile(comments=False)
        )

        assert "# pnpm_install_lockfile" not in df
        assert (
            f"RUN --mount=type=cache,target={self._ROOT_STORE},sharing=locked "
            f"--mount=type=cache,target={self._ROOT_CACHE},sharing=locked "
            "--mount=type=cache,target=/var/cache/build,sharing=locked "
            "--mount=type=secret,id=npm_token "
            '["pnpm", "install"' in df
        )

    @pytest.mark.parametrize(
        ("mount", "match"),
        [
            pytest.param(
                BindMount(
                    "/app/pnpm-lock.yaml", source="pnpm-lock.yaml", content_hash="sha256:abc"
                ),
                r"pnpm_install_lockfile\(mounts=\[BindMount.*requires BuildKit",
                id="bind",
            ),
            pytest.param(
                SecretMount("npm_token"),
                r"pnpm_install_lockfile\(mounts=\[SecretMount.*requires BuildKit",
                id="secret",
            ),
        ],
    )
    def test_portable_rendering_rejects_mounts_it_cannot_express(
        self, mount: RunMount, match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            self._spec().pnpm_install_lockfile(mounts=[mount]).to_dockerfile(buildkit=False)

    @pytest.mark.parametrize(
        ("xdg_cache_home", "expected_target"),
        [
            pytest.param("/cache/xdg", "/cache/xdg/pnpm", id="absolute"),
            pytest.param("/cache/xdg/", "/cache/xdg/pnpm", id="trailing-slash"),
            pytest.param("//cache/./xdg", "/cache/xdg/pnpm", id="redundant-segments"),
            pytest.param("/", "/pnpm", id="filesystem-root"),
        ],
    )
    def test_metadata_cache_follows_a_literal_xdg_cache_home(
        self, xdg_cache_home: str, expected_target: str
    ) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env({"XDG_CACHE_HOME": xdg_cache_home})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert f"--mount=type=cache,target={expected_target},sharing=locked,uid=1000,gid=1001" in df
        assert "/home/app/.cache/pnpm" not in df

    def test_xdg_cache_home_inside_the_home_prepares_its_parent(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env({"XDG_CACHE_HOME": "/home/app/xdg"})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm", "/home/app/xdg"]' in df
        assert "target=/home/app/xdg/pnpm,sharing=locked,uid=1000,gid=1001" in df

    @pytest.mark.parametrize(
        "xdg_cache_home",
        [
            pytest.param("/home/app", id="home-itself"),
            pytest.param("/home/app-other", id="sibling-prefix"),
        ],
    )
    def test_xdg_cache_home_never_creates_a_parent_outside_its_home(
        self, xdg_cache_home: str
    ) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env({"XDG_CACHE_HOME": xdg_cache_home})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm"]' in df
        assert f"target={xdg_cache_home}/pnpm" in df

    @pytest.mark.parametrize(
        ("env_vars", "expand"),
        [
            pytest.param({"XDG_CACHE_HOME": "$CACHE_VAR"}, True, id="expanded-variable"),
            pytest.param({"XDG_CACHE_HOME": "$CACHE_VAR"}, False, id="literal-dollar"),
            pytest.param({"XDG_CACHE_HOME": "relative/cache"}, False, id="relative"),
            pytest.param({"XDG_CACHE_HOME": "/cache/../other"}, False, id="parent-segment"),
            pytest.param({"XDG_CACHE_HOME": "/cache/a,b"}, False, id="comma"),
            pytest.param({"XDG_CACHE_HOME": "   "}, False, id="whitespace-only"),
        ],
    )
    def test_unsafe_xdg_cache_home_fails_closed_without_a_home_fallback(
        self, env_vars: dict[str, str], expand: bool
    ) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env(env_vars, expand=expand)
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "/home/app/.cache/pnpm" not in df
        assert "target=/home/app/.local/share/pnpm/store,sharing=locked,uid=1000,gid=1001" in df
        assert df.count("--mount=type=cache") == 1

    def test_an_unsafe_xdg_cache_home_never_falls_back_to_an_earlier_literal(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env({"XDG_CACHE_HOME": "/cache/xdg"})
            .env({"XDG_CACHE_HOME": "relative/cache"})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "/cache/xdg/pnpm" not in df
        assert "/home/app/.cache/pnpm" not in df
        assert df.count("--mount=type=cache") == 1

    def test_xdg_cache_home_is_independent_of_pnpm_home(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .env({"PNPM_HOME": "/opt/pnpm", "XDG_CACHE_HOME": "/cache/xdg"})
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "target=/cache/xdg/pnpm,sharing=locked,uid=1000,gid=1001" in df
        assert "/opt/pnpm/pnpm" not in df

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param(
                ImageSpec.from_registry("node:22-slim", pin_digest=False).switch_user("1000:1000"),
                id="numeric-user",
            ),
            pytest.param(
                ImageSpec.from_registry("node:22-slim", pin_digest=False).user(
                    uid=1000, gid=1000, name="app", create_home=False
                ),
                id="create-home-false",
            ),
        ],
    )
    def test_xdg_cache_home_mounts_without_a_known_home(self, spec: ImageSpec) -> None:
        df = spec.env({"XDG_CACHE_HOME": "/cache/xdg"}).pnpm_install_lockfile().to_dockerfile()

        assert "--mount=type=cache,target=/cache/xdg/pnpm,sharing=locked,uid=1000,gid=1000" in df
        assert '"mkdir"' not in df

    @pytest.mark.parametrize(
        ("mount", "expected_flag"),
        [
            pytest.param(
                CacheMount("/root/.cache/pnpm", sharing="shared", id="pnpm-metadata"),
                "--mount=type=cache,target=/root/.cache/pnpm,sharing=shared,id=pnpm-metadata",
                id="cache-mount",
            ),
            pytest.param(
                BindMount("/root/.cache/pnpm", source="cache", content_hash=""),
                "--mount=type=bind,source=cache,target=/root/.cache/pnpm",
                id="bind-mount",
            ),
            pytest.param(
                SecretMount("token", target="/root/.cache/pnpm"),
                "--mount=type=secret,id=token,target=/root/.cache/pnpm",
                id="secret-target",
            ),
        ],
    )
    def test_a_caller_mount_on_the_metadata_cache_suppresses_the_derived_mount(
        self, mount: RunMount, expected_flag: str
    ) -> None:
        df = self._spec().pnpm_install_lockfile(mounts=[mount]).to_dockerfile()

        assert expected_flag in df
        assert df.count("target=/root/.cache/pnpm") == 1

    def test_a_derived_mount_never_duplicates_a_default_secret_target(self) -> None:
        df = (
            self._spec()
            .env({"XDG_CACHE_HOME": "/run/secrets"})
            .pnpm_install_lockfile(mounts=[SecretMount("pnpm")])
            .to_dockerfile()
        )

        assert "--mount=type=secret,id=pnpm " in df
        assert df.count("target=/run/secrets/pnpm") == 0
        assert "type=cache,target=/run/secrets/pnpm" not in df

    def test_an_equivalent_caller_spelling_still_deduplicates_the_metadata_cache(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(mounts=[CacheMount("//root/./.cache/pnpm", sharing="shared")])
            .to_dockerfile()
        )

        assert df.count("target=/root/.cache/pnpm") == 1
        assert "target=/root/.cache/pnpm,sharing=shared" in df

    def test_a_non_root_caller_metadata_mount_keeps_the_parent_guard(self) -> None:
        cache = "/home/app/.cache/pnpm"
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app")
            .pnpm_install_lockfile(mounts=[CacheMount(cache, sharing="shared")])
            .to_dockerfile()
        )

        assert 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm", "/home/app/.cache"]' in df
        assert f"target={cache},sharing=shared,uid=1000,gid=1000" in df

    def test_a_create_home_false_account_can_own_the_metadata_cache_mount(self) -> None:
        cache = "/home/app/.cache/pnpm"
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .pnpm_install_lockfile(mounts=[CacheMount(cache, sharing="shared")])
            .to_dockerfile()
        )

        # The caller-owned mount opts the metadata cache back in without asking
        # the non-root user to create a home its account deliberately does not own.
        assert df.count("--mount=type=cache") == 1
        assert f"target={cache},sharing=shared,uid=1000,gid=1000" in df
        assert '"--store-dir"' not in df
        assert 'RUN ["mkdir"' not in df

    def test_a_caller_bind_mount_on_the_metadata_cache_adds_no_parent_guard(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(
                mounts=[BindMount("/home/app/.cache/pnpm", source="cache", content_hash="")]
            )
            .to_dockerfile()
        )

        assert 'RUN ["mkdir", "-p", "/home/app/.local/share/pnpm"]' in df
        assert df.count('RUN ["mkdir"') == 1

    @pytest.mark.parametrize(
        ("env_home", "expected_store", "expected_metadata"),
        [
            pytest.param(
                "/var/lib/app/./",
                "target=/var/lib/app/./.local/share/pnpm/store,sharing=locked,uid=1000,gid=1000",
                "target=/var/lib/app/.cache/pnpm,sharing=locked,uid=1000,gid=1000",
                id="legacy-spelling",
            ),
            pytest.param(
                "/var/lib/app/../other",
                "target=/var/lib/app/../other/.local/share/pnpm/store,"
                "sharing=locked,uid=1000,gid=1000",
                None,
                id="parent-segment-fails-closed",
            ),
        ],
    )
    def test_home_edge_cases_resolve_the_store_and_metadata_consistently(
        self, env_home: str, expected_store: str, expected_metadata: str | None
    ) -> None:
        df = (
            self._spec()
            .env({"HOME": env_home})
            .switch_user("1000:1000")
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert expected_store in df
        if expected_metadata is None:
            assert ".cache/pnpm" not in df
        else:
            assert expected_metadata in df

    def test_a_rooted_home_prepares_no_cache_parent(self) -> None:
        df = (
            self._spec()
            .env({"HOME": "/"})
            .switch_user("1000:1000")
            .pnpm_install_lockfile()
            .to_dockerfile()
        )

        assert "target=/.local/share/pnpm/store,sharing=locked,uid=1000,gid=1000" in df
        assert "target=/.cache/pnpm,sharing=locked,uid=1000,gid=1000" in df
        assert '"mkdir"' not in df

    @pytest.mark.parametrize(
        "spec",
        [
            pytest.param(ImageSpec.from_registry("node:22-slim", pin_digest=False), id="root"),
            pytest.param(
                ImageSpec.from_registry("node:22-slim", pin_digest=False).user(
                    uid=1000, gid=1001, name="app"
                ),
                id="non-root",
            ),
            pytest.param(
                ImageSpec.from_registry("node:22-slim", pin_digest=False)
                .user(uid=1000, gid=1001, name="app")
                .env({"XDG_CACHE_HOME": "/cache/xdg"}),
                id="xdg-cache-home",
            ),
        ],
    )
    def test_portable_rendering_omits_every_pnpm_cache(self, spec: ImageSpec) -> None:
        df = spec.pnpm_install_lockfile().to_dockerfile(buildkit=False)

        assert 'RUN ["pnpm", "install", "--frozen-lockfile"]' in df
        assert "type=cache" not in df
        assert '"mkdir"' not in df


class TestPnpmInstallLockfileStoreDir:
    """``store_dir`` names one pnpm store for the mount and ``--store-dir`` alike."""

    _STORE = "/pnpm/store"
    _DISABLE_GVS = "--config.enable-global-virtual-store=false"

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("node:22-slim", pin_digest=False)

    def test_root_mounts_and_names_a_derived_store(self) -> None:
        df = self._spec().pnpm_install_lockfile(store_dir=self._STORE).to_dockerfile()

        assert '# pnpm_install_lockfile(store_dir="/pnpm/store")' in df
        assert (
            "RUN --mount=type=cache,target=/pnpm/store,sharing=locked "
            "--mount=type=cache,target=/root/.cache/pnpm,sharing=locked "
            '["pnpm", "install", "--frozen-lockfile", "--store-dir", "/pnpm/store", '
            f'"{self._DISABLE_GVS}"]'
        ) in df
        assert '"mkdir"' not in df

    def test_renders_a_canonical_store_dir_for_an_equivalent_spelling(self) -> None:
        df = self._spec().pnpm_install_lockfile(store_dir="//pnpm/./store/").to_dockerfile()

        assert '# pnpm_install_lockfile(store_dir="/pnpm/store")' in df
        assert "target=/pnpm/store,sharing=locked" in df
        assert f'"--store-dir", "/pnpm/store", "{self._DISABLE_GVS}"' in df

    def test_store_dir_follows_the_other_options_in_the_comment_and_command(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                frozen_lockfile=False,
                prod=True,
                offline=True,
                ignore_scripts=True,
                store_dir=self._STORE,
            )
            .to_dockerfile()
        )

        assert (
            "# pnpm_install_lockfile(frozen_lockfile=False, prod=True, offline=True, "
            'ignore_scripts=True, store_dir="/pnpm/store")'
        ) in df
        assert single_run(df) == [
            "pnpm",
            "install",
            "--no-frozen-lockfile",
            "--prod",
            "--offline",
            "--ignore-scripts",
            "--store-dir",
            self._STORE,
            self._DISABLE_GVS,
        ]

    def test_a_caller_cache_mount_on_the_store_replaces_the_derived_mount(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                store_dir=self._STORE,
                mounts=[
                    CacheMount("/var/cache/build"),
                    CacheMount(self._STORE, sharing="shared", id="team/pnpm", uid=1000, gid=1000),
                ],
            )
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 3
        assert (
            "RUN --mount=type=cache,target=/root/.cache/pnpm,sharing=locked "
            "--mount=type=cache,target=/var/cache/build,sharing=locked "
            "--mount=type=cache,target=/pnpm/store,sharing=shared,id=team/pnpm,"
            "uid=1000,gid=1000 "
            '["pnpm", "install", "--frozen-lockfile", "--store-dir", "/pnpm/store", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_an_equivalent_caller_spelling_still_deduplicates_the_store(self) -> None:
        df = (
            self._spec()
            .pnpm_install_lockfile(
                store_dir=self._STORE,
                mounts=[CacheMount("//pnpm/./store", sharing="shared")],
            )
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 2
        assert "target=/pnpm/store,sharing=shared" in df
        assert "target=/root/.cache/pnpm" in df
        assert f'"{self._DISABLE_GVS}"' in df

    @pytest.mark.parametrize(
        "store",
        [
            pytest.param("/pnpm/store", id="shared"),
            pytest.param("/store", id="top-level"),
            pytest.param("/var/cache/pnpm/store", id="system-cache"),
        ],
    )
    def test_non_root_leaves_a_store_outside_its_home_to_the_caller(self, store: str) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir=store)
            .to_dockerfile()
        )

        # The metadata cache lives inside the home, so only its parent is prepared.
        assert 'RUN ["mkdir", "-p", "/home/app/.cache"]' in df
        assert (
            f"RUN --mount=type=cache,target={store},sharing=locked,uid=1000,gid=1001 "
            "--mount=type=cache,target=/home/app/.cache/pnpm,sharing=locked,uid=1000,gid=1001 "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_non_root_prepares_a_store_parent_inside_its_home(self) -> None:
        store = "/home/app/.pnpm/store"
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir=store)
            .to_dockerfile()
        )

        guard = 'RUN ["mkdir", "-p", "/home/app/.pnpm", "/home/app/.cache"]'
        mounted = (
            f"RUN --mount=type=cache,target={store},sharing=locked,uid=1000,gid=1001 "
            "--mount=type=cache,target=/home/app/.cache/pnpm,sharing=locked,uid=1000,gid=1001 "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}", '
            f'"{self._DISABLE_GVS}"]'
        )
        assert f"{guard}\n{mounted}" in df

    @pytest.mark.parametrize(
        "store",
        [
            pytest.param("/home/app/store", id="home-itself"),
            pytest.param("/home/app-other/store", id="sibling-prefix"),
        ],
    )
    def test_non_root_never_prepares_its_home_or_a_sibling(self, store: str) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir=store)
            .to_dockerfile()
        )

        # Only the metadata cache's parent is inside the home and gets prepared.
        assert 'RUN ["mkdir", "-p", "/home/app/.cache"]' in df
        assert df.count('RUN ["mkdir"') == 1
        assert f"--mount=type=cache,target={store}" in df

    def test_non_root_never_prepares_a_rooted_home(self) -> None:
        df = (
            self._spec()
            .env({"HOME": "/"})
            .switch_user("1000:1000")
            .pnpm_install_lockfile(store_dir="/store")
            .to_dockerfile()
        )

        assert '"mkdir"' not in df
        assert "--mount=type=cache,target=/store,sharing=locked,uid=1000,gid=1000" in df

    @pytest.mark.parametrize(
        "context",
        [
            pytest.param("create-home-false", id="create-home-false"),
            pytest.param("numeric-uid", id="numeric-uid"),
        ],
    )
    @pytest.mark.parametrize(
        "store",
        [
            pytest.param("/pnpm/store", id="external"),
            pytest.param("/home/app/.pnpm/store", id="inside-passwd-home"),
        ],
    )
    def test_derives_the_mount_and_argument_without_a_known_home(
        self, context: str, store: str
    ) -> None:
        spec = self._spec()
        if context == "create-home-false":
            spec = spec.user(uid=1000, gid=1000, name="app", create_home=False)
        else:
            spec = spec.switch_user("1000:1000")

        df = spec.pnpm_install_lockfile(store_dir=store).to_dockerfile()

        assert '"mkdir"' not in df
        assert (
            f"RUN --mount=type=cache,target={store},sharing=locked,uid=1000,gid=1000 "
            f'["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_unknown_user_keeps_the_argument_without_a_derived_mount(self) -> None:
        df = (
            self._spec()
            .switch_user("nobody")
            .pnpm_install_lockfile(store_dir=self._STORE)
            .to_dockerfile()
        )

        assert "type=cache" not in df
        assert '"mkdir"' not in df
        assert "--config.enable-global-virtual-store" not in df
        assert ('RUN ["pnpm", "install", "--frozen-lockfile", "--store-dir", "/pnpm/store"]') in df

    def test_unknown_user_renders_a_caller_owned_store_mount(self) -> None:
        df = (
            self._spec()
            .switch_user("nobody")
            .pnpm_install_lockfile(
                store_dir=self._STORE, mounts=[CacheMount(self._STORE, uid=65534, gid=65534)]
            )
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/pnpm/store,sharing=locked,uid=65534,gid=65534 "
            '["pnpm", "install", "--frozen-lockfile", "--store-dir", "/pnpm/store", '
            f'"{self._DISABLE_GVS}"]'
        ) in df

    def test_portable_rendering_keeps_the_explicit_store_argument(self) -> None:
        df = self._spec().pnpm_install_lockfile(store_dir=self._STORE).to_dockerfile(buildkit=False)

        assert "type=cache" not in df
        assert "--config.enable-global-virtual-store" not in df
        assert ('RUN ["pnpm", "install", "--frozen-lockfile", "--store-dir", "/pnpm/store"]') in df

    def test_portable_non_root_never_prepares_an_in_home_store_parent(self) -> None:
        store = "/home/app/.pnpm/store"
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir=store)
            .to_dockerfile(buildkit=False)
        )

        assert '"mkdir"' not in df
        assert "type=cache" not in df
        assert "--config.enable-global-virtual-store" not in df
        assert (f'RUN ["pnpm", "install", "--frozen-lockfile", "--store-dir", "{store}"]') in df

    def test_comments_false_drops_only_the_annotation(self) -> None:
        df = self._spec().pnpm_install_lockfile(store_dir=self._STORE).to_dockerfile(comments=False)

        assert "# pnpm_install_lockfile" not in df
        assert f'"--store-dir", "/pnpm/store", "{self._DISABLE_GVS}"' in df

    def test_a_store_on_the_metadata_cache_renders_one_mount(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir="/home/app/.cache/pnpm/")
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert df.count("target=/home/app/.cache/pnpm,") == 1
        assert '"mkdir"' in df

    def test_a_store_on_the_metadata_cache_keeps_parent_preparation_with_the_store(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir="/home/app/.cache/pnpm")
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert 'RUN ["mkdir", "-p", "/home/app/.cache"]' in df

    def test_a_store_on_the_metadata_cache_skips_parent_preparation_without_a_known_home(
        self,
    ) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1000, name="app", create_home=False)
            .pnpm_install_lockfile(store_dir="/home/app/.cache/pnpm")
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert '"mkdir"' not in df

    def test_a_non_cache_store_mount_also_covers_a_colliding_metadata_target(self) -> None:
        store = "/root/.cache/pnpm"
        df = (
            self._spec()
            .pnpm_install_lockfile(
                store_dir=store,
                mounts=[BindMount(store, source="cache", content_hash="")],
            )
            .to_dockerfile()
        )

        assert df.count(f"target={store}") == 1
        assert "type=cache" not in df
        assert f'"--store-dir", "{store}", "{self._DISABLE_GVS}"' in df

    def test_xdg_cache_home_matching_an_explicit_store_renders_one_mount(self) -> None:
        df = (
            self._spec()
            .env({"XDG_CACHE_HOME": "/cache"})
            .pnpm_install_lockfile(store_dir="/cache/pnpm")
            .to_dockerfile()
        )

        assert df.count("--mount=type=cache") == 1
        assert df.count("target=/cache/pnpm,") == 1

    def test_shared_store_and_metadata_parents_merge_into_one_guard(self) -> None:
        df = (
            self._spec()
            .user(uid=1000, gid=1001, name="app")
            .pnpm_install_lockfile(store_dir="/home/app/.cache/store")
            .to_dockerfile()
        )

        assert df.count('RUN ["mkdir"') == 1
        assert 'RUN ["mkdir", "-p", "/home/app/.cache"]' in df
        assert df.count("--mount=type=cache") == 2
