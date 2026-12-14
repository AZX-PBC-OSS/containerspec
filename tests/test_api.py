from __future__ import annotations

from collections.abc import Callable
from types import MappingProxyType
from typing import get_args

import pytest

from containerspec import (
    AddPython,
    ApkInstall,
    AptInstall,
    Arg,
    BrewInstall,
    CacheMount,
    Chown,
    Cmd,
    Copy,
    CopyFromImage,
    CopyFromStage,
    DnfInstall,
    Entrypoint,
    Env,
    Expose,
    Healthcheck,
    ImageSpec,
    Label,
    Layer,
    NpmInstall,
    NvmInstall,
    PipInstall,
    PnpmInstall,
    RunCommands,
    RunScript,
    Shell,
    Stopsignal,
    SwitchUser,
    SystemUpdate,
    User,
    UvPipInstall,
    Volume,
    Workdir,
    YarnInstall,
)
from containerspec.validation import MAX_UID_GID
from tests.conftest import rejected_sequence_shapes


class TestImageSpecFluentApi:
    def test_from_registry_creates_empty_spec(self) -> None:
        spec = ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04")
        assert spec.base == "nvidia/cuda:13.3.0-devel-ubuntu24.04"
        assert spec.layers == ()

    def test_pin_digest_default_true(self) -> None:
        assert ImageSpec.from_registry("base").pin_digest is True

    def test_pin_digest_false(self) -> None:
        assert ImageSpec.from_registry("base", pin_digest=False).pin_digest is False

    def test_add_python(self) -> None:
        spec = ImageSpec.from_registry("base").add_python("3.12")
        assert isinstance(spec.layers[0], AddPython)
        assert spec.layers[0].version == "3.12"

    def test_apt_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").apt_install("git", "build-essential")
        assert isinstance(spec.layers[0], AptInstall)
        assert spec.layers[0].packages == ("build-essential", "git")

    def test_apk_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20").apk_install("openrc", "util-linux")
        assert isinstance(spec.layers[0], ApkInstall)
        assert spec.layers[0].packages == ("openrc", "util-linux")

    def test_uv_pip_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").uv_pip_install("vllm", "flashinfer==0.2.0")
        assert isinstance(spec.layers[0], UvPipInstall)
        assert spec.layers[0].packages == ("flashinfer==0.2.0", "vllm")

    def test_pip_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").pip_install("httpx", "rich")
        assert isinstance(spec.layers[0], PipInstall)
        assert spec.layers[0].packages == ("httpx", "rich")

    def test_pip_install_sorts_pep508_requirements(self) -> None:
        spec = ImageSpec.from_registry("base").pip_install(
            "requests", "/app/wheels/pkg-1.0-py3-none-any.whl[extra]", ".[dev]"
        )
        assert isinstance(spec.layers[0], PipInstall)
        assert spec.layers[0].packages == (
            ".[dev]",
            "/app/wheels/pkg-1.0-py3-none-any.whl[extra]",
            "requests",
        )

    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"])
    def test_install_options_preserve_order_and_duplicates(self, installer: str) -> None:
        spec = getattr(ImageSpec.from_registry("base"), installer)(
            "httpx",
            index_url="https://pypi.internal/simple",
            extra_index_url="https://a/simple",
            find_links=["https://b/simple", "https://a/simple", "https://a/simple"],
            no_deps=True,
            no_build_isolation=True,
            pre=True,
        )
        layer = spec.layers[0]

        assert isinstance(layer, PipInstall | UvPipInstall)
        assert layer.index_url == "https://pypi.internal/simple"
        assert layer.extra_index_url == ("https://a/simple",)
        assert layer.find_links == ("https://b/simple", "https://a/simple", "https://a/simple")
        assert layer.no_deps is True
        assert layer.no_build_isolation is True
        assert layer.pre is True

    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"])
    @pytest.mark.parametrize("option", ["extra_index_url", "find_links"])
    @pytest.mark.parametrize("value", [*rejected_sequence_shapes(), pytest.param(3, id="int")])
    def test_install_options_reject_invalid_containers(
        self, installer: str, option: str, value: object
    ) -> None:
        base = ImageSpec.from_registry("base")

        with pytest.raises(TypeError, match=rf"{option} must be a str or a sequence"):
            getattr(base, installer)("httpx", **{option: value})
        assert base.layers == ()

    def test_env_sorted_by_key(self) -> None:
        spec = ImageSpec.from_registry("base").env({"B": "2", "A": "1"})
        assert isinstance(spec.layers[0], Env)
        assert dict(spec.layers[0].vars) == {"A": "1", "B": "2"}

    def test_env_allows_an_empty_mapping_and_freezes_it(self) -> None:
        spec = ImageSpec.from_registry("base").env({})
        layer = spec.layers[0]

        assert isinstance(layer, Env)
        assert isinstance(layer.vars, MappingProxyType)
        assert dict(layer.vars) == {}

    def test_label_sorted_and_immutable(self) -> None:
        spec = ImageSpec.from_registry("base").label(
            {
                "org.opencontainers.image.version": "1.2.3",
                "app.kubernetes.io/name": "assay",
                "a": "single-char",
                "com.example.custom": "ok",
            }
        )
        layer = spec.layers[0]
        assert isinstance(layer, Label)
        assert isinstance(layer.labels, MappingProxyType)
        assert list(layer.labels.keys()) == [
            "a",
            "app.kubernetes.io/name",
            "com.example.custom",
            "org.opencontainers.image.version",
        ]
        assert dict(layer.labels) == {
            "a": "single-char",
            "app.kubernetes.io/name": "assay",
            "com.example.custom": "ok",
            "org.opencontainers.image.version": "1.2.3",
        }

    def test_run_commands_preserves_order(self) -> None:
        spec = ImageSpec.from_registry("base").run_commands("echo a", "echo b")
        assert isinstance(spec.layers[0], RunCommands)
        assert spec.layers[0].commands == ("echo a", "echo b")

    def test_workdir(self) -> None:
        spec = ImageSpec.from_registry("base").workdir("/app")
        assert isinstance(spec.layers[0], Workdir)
        assert spec.layers[0].path == "/app"

    def test_chown_default(self) -> None:
        spec = ImageSpec.from_registry("base").user(uid=1000, gid=1000, name="app").chown("/foo")
        assert isinstance(spec.layers[1], Chown)
        assert spec.layers[1].uid is None
        assert spec.layers[1].gid is None

    def test_chown_explicit(self) -> None:
        spec = ImageSpec.from_registry("base").chown("/foo", uid=0, gid=0)
        assert isinstance(spec.layers[0], Chown)
        assert spec.layers[0].uid == 0
        assert spec.layers[0].gid == 0

    def test_label_expand_flag(self) -> None:
        spec = ImageSpec.from_registry("base").label(
            {"org.opencontainers.image.revision": "$GIT_SHA"}, expand=True
        )
        layer = spec.layers[0]
        assert isinstance(layer, Label)
        assert layer.expand is True

    def test_user_switch_false_flag(self) -> None:
        spec = ImageSpec.from_registry("base").user(uid=1000, gid=1000, name="app", switch=False)
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.switch is False

    def test_user_name_switch_flag(self) -> None:
        spec = ImageSpec.from_registry("base").user(uid=1000, gid=1000, name="app", switch="name")
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.switch == "name"
        assert layer.user_directive == "app"

    def test_user_numeric_switch_flag_canonicalizes_to_the_default(self) -> None:
        spec = ImageSpec.from_registry("base").user(
            uid=1000, gid=1000, name="app", switch="numeric"
        )
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.switch is True
        assert layer.user_directive == "1000:1000"

    def test_user_name_switch_rejects_ambiguous_combinations_eagerly(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(ValueError, match="all digits"):
            base.user(uid=1000, gid=1000, name="1000", switch="name")
        with pytest.raises(ValueError, match='on_conflict="reuse"'):
            base.user(uid=1000, gid=1000, name="app", switch="name", on_conflict="reuse")

    def test_user_system_flag(self) -> None:
        spec = ImageSpec.from_registry("base").user(uid=999, gid=999, name="app", system=True)
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.system is True

    def test_user_reuse_conflict_policy(self) -> None:
        spec = ImageSpec.from_registry("base").user(
            uid=1000, gid=1000, name="app", on_conflict="reuse"
        )
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.on_conflict == "reuse"

    def test_user(self) -> None:
        spec = ImageSpec.from_registry("base").user(uid=1000, gid=1000, name="warden")
        assert isinstance(spec.layers[0], User)
        assert spec.layers[0].uid == 1000

    def test_entrypoint_empty(self) -> None:
        spec = ImageSpec.from_registry("base").entrypoint([])
        assert isinstance(spec.layers[0], Entrypoint)
        assert spec.layers[0].commands == ()

    def test_entrypoint_none(self) -> None:
        spec = ImageSpec.from_registry("base").entrypoint(None)
        assert isinstance(spec.layers[0], Entrypoint)
        assert spec.layers[0].commands is None

    def test_immutability(self) -> None:
        spec = ImageSpec.from_registry("base")
        new = spec.add_python("3.12")
        assert spec.layers == ()
        assert len(new.layers) == 1

    def test_chaining(self) -> None:
        spec = (
            ImageSpec.from_registry("base")
            .add_python("3.12")
            .uv_pip_install("vllm")
            .workdir("/app")
            .user(uid=1000, gid=1000, name="warden")
            .entrypoint([])
        )
        assert len(spec.layers) == 5
        assert [type(layer).__name__ for layer in spec.layers] == [
            "AddPython",
            "UvPipInstall",
            "Workdir",
            "User",
            "Entrypoint",
        ]

    def test_repr(self) -> None:
        spec = ImageSpec.from_registry("base").add_python("3.12")
        assert repr(spec) == "ImageSpec(base='base', layers=1)"

    def test_expose_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").expose(8080, 8000, 22)
        assert isinstance(spec.layers[0], Expose)
        assert spec.layers[0].ports == (22, 8000, 8080)

    def test_cmd(self) -> None:
        spec = ImageSpec.from_registry("base").cmd(["vllm", "serve", "model"])
        assert isinstance(spec.layers[0], Cmd)
        assert spec.layers[0].commands == ("vllm", "serve", "model")

    def test_cmd_none(self) -> None:
        spec = ImageSpec.from_registry("base").cmd(None)
        assert isinstance(spec.layers[0], Cmd)
        assert spec.layers[0].commands is None

    def test_volume_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").volume("/data", "/cache")
        assert isinstance(spec.layers[0], Volume)
        assert spec.layers[0].paths == ("/cache", "/data")

    def test_copy(self, tmp_path) -> None:
        src = tmp_path / "init.sh"
        src.write_text("#!/bin/bash\necho hello")
        spec = ImageSpec.from_registry("base").copy(str(src), "/app/init.sh")
        assert isinstance(spec.layers[0], Copy)
        assert spec.layers[0].src == str(src)
        assert spec.layers[0].dest == "/app/init.sh"
        assert spec.layers[0].content_hash != ""

    def test_copy_content_hash_changes_with_file(self, tmp_path) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('v1')")
        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/app/app.py")
        src.write_text("print('v2')")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/app/app.py")
        assert isinstance(spec1.layers[0], Copy)
        assert isinstance(spec2.layers[0], Copy)
        assert spec1.layers[0].content_hash != spec2.layers[0].content_hash
        assert spec1.content_hash(client=None) != spec2.content_hash(client=None)

    def test_copy_nonexistent_file_raises(self) -> None:
        with pytest.raises(FileNotFoundError, match="does not exist"):
            ImageSpec.from_registry("base").copy("/nonexistent/file.py", "/app/file.py")

    def test_copy_from_stage(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage = builder.with_stage("builder")
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
        )
        assert isinstance(runtime.layers[0], CopyFromStage)
        assert runtime.layers[0].stage_name == "builder"

    def test_brew_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").brew_install("jq", "yq")
        assert isinstance(spec.layers[0], BrewInstall)
        assert spec.layers[0].packages == ("jq", "yq")

    def test_nvm_install(self) -> None:
        spec = ImageSpec.from_registry("base").nvm_install("20")
        assert isinstance(spec.layers[0], NvmInstall)
        assert spec.layers[0].version == "20"

    def test_npm_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").npm_install("typescript", "prettier")
        assert isinstance(spec.layers[0], NpmInstall)
        assert spec.layers[0].packages == ("prettier", "typescript")

    @pytest.mark.parametrize(
        ("method", "layer_cls", "version_field", "version"),
        [
            pytest.param("pnpm_install", PnpmInstall, "pnpm_version", "9.12.3", id="pnpm"),
            pytest.param("yarn_install", YarnInstall, "yarn_version", "1.22.22", id="yarn"),
        ],
    )
    def test_package_manager_install_forwards_the_optional_version_pin(
        self, method: str, layer_cls: type[Layer], version_field: str, version: str
    ) -> None:
        install = getattr(ImageSpec.from_registry("base"), method)

        pinned = install("typescript", **{version_field: version})
        unpinned = install("typescript")

        assert isinstance(pinned.layers[0], layer_cls)
        assert getattr(pinned.layers[0], version_field) == version
        assert getattr(unpinned.layers[0], version_field) is None

    @pytest.mark.parametrize(
        ("method", "version_field", "range"),
        [
            pytest.param("pnpm_install", "pnpm_version", "^9.12.0", id="pnpm"),
            pytest.param("yarn_install", "yarn_version", "^1.22.22", id="yarn"),
        ],
    )
    def test_package_manager_install_rejects_a_floating_version_pin(
        self, method: str, version_field: str, range: str
    ) -> None:
        install = getattr(ImageSpec.from_registry("base"), method)

        with pytest.raises(ValueError, match=version_field):
            install("typescript", **{version_field: range})

    def test_yarn_install_rejects_non_classic_version_pin(self) -> None:
        with pytest.raises(ValueError, match=r"yarn_install yarn_version.*Yarn Classic 1\.x"):
            ImageSpec.from_registry("base").yarn_install("typescript", yarn_version="2.4.3")

    def test_dnf_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").dnf_install("git", "curl")
        assert isinstance(spec.layers[0], DnfInstall)
        assert spec.layers[0].packages == ("curl", "git")

    def test_stopsignal_appends_a_canonical_layer(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).stopsignal("quit")

        assert isinstance(spec.layers[0], Stopsignal)
        assert spec.layers[0].signal == "SIGQUIT"

    def test_shell_appends_a_layer_and_keeps_argv_order(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).shell(
            ["/bin/bash", "-euo", "pipefail", "-c"]
        )

        assert isinstance(spec.layers[0], Shell)
        assert spec.layers[0].commands == ("/bin/bash", "-euo", "pipefail", "-c")

    def test_stopsignal_and_shell_chain_without_mutating_the_original(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        updated = base.stopsignal(9).shell(["/bin/sh", "-c"])

        assert base.layers == ()
        assert [type(layer) for layer in updated.layers] == [Stopsignal, Shell]

    def test_run_script_appends_a_layer_with_a_canonical_script(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi")

        layer = spec.layers[0]
        assert isinstance(layer, RunScript)
        assert layer.script == "echo hi\n"
        assert layer.shell is None
        assert layer.mounts == ()

    def test_run_script_normalizes_a_string_shell_and_keeps_mounts(self) -> None:
        mount = CacheMount("/var/cache/app")
        spec = ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
            "base", pin_digest=False
        ).run_script("print(1)\n", shell="python3", mounts=[mount])

        layer = spec.layers[0]
        assert isinstance(layer, RunScript)
        assert layer.shell == ("python3",)
        assert layer.mounts == (mount,)


class TestInputValidation:
    def test_apt_install_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one package"):
            ImageSpec.from_registry("base").apt_install()

    def test_apk_install_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one package"):
            ImageSpec.from_registry("base").apk_install()

    def test_pip_install_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one package"):
            ImageSpec.from_registry("base").pip_install()

    def test_from_registry_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="non-empty base"):
            ImageSpec.from_registry("")

    def test_from_registry_rejects_a_non_str_base(self) -> None:
        with pytest.raises(ValueError, match="base image must be a str"):
            ImageSpec.from_registry(123)  # type: ignore[arg-type]  # runtime type boundary

    def test_from_registry_rejects_an_unhashable_distro(self) -> None:
        with pytest.raises(ValueError, match="distro must be a str"):
            ImageSpec.from_registry(
                "base",
                distro=["debian"],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_run_commands_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one command"):
            ImageSpec.from_registry("base").run_commands()

    def test_run_script_blank_script_raises(self) -> None:
        with pytest.raises(ValueError, match="run_script script cannot be blank"):
            ImageSpec.from_registry("base").run_script(" \n\t")

    def test_run_script_rejects_a_non_sequence_shell(self) -> None:
        with pytest.raises(TypeError, match="run_script shell"):
            ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
                "base"
            ).run_script(
                "echo hi",
                shell=42,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_run_script_rejects_a_mount_that_is_not_a_run_mount(self) -> None:
        with pytest.raises(TypeError, match=r"run_script mounts\[0\]"):
            ImageSpec.from_registry("base").run_script(
                "echo hi",
                mounts=["--mount=type=cache"],  # type: ignore[list-item]  # runtime type boundary
            )

    def test_copy_empty_source_sequence_raises(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="cannot be empty"):
            base.copy([], "/app/")
        with pytest.raises(ValueError, match="cannot be empty"):
            base.copy_from_stage(stage, [], "/app/")
        with pytest.raises(ValueError, match="cannot be empty"):
            base.copy_from_image("img:latest", [], "/app/")

    @pytest.mark.parametrize("dest", ["/app", "."], ids=["file", "workdir-dot"])
    def test_copy_multi_source_dest_requires_trailing_slash(self, dest: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy dest"):
            base.copy(["a.txt", "b.txt"], dest, content_hash="sha256:abc")

    def test_copy_from_stage_multi_source_dest_requires_trailing_slash(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy_from_stage dest"):
            base.copy_from_stage(builder, ["/dist", "/assets"], "/srv")

    def test_copy_from_image_multi_source_dest_requires_trailing_slash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy_from_image dest"):
            base.copy_from_image("img:1", ["/uv", "/uvx"], "/bin")

    def test_copy_multi_source_dest_validated_before_disk_hashing(self, tmp_path) -> None:
        """The destination error must fire before a missing source becomes FileNotFoundError."""
        base = ImageSpec.from_registry("base", pin_digest=False)
        missing_a = str(tmp_path / "missing-a.txt")
        missing_b = str(tmp_path / "missing-b.txt")
        with pytest.raises(ValueError, match="copy dest"):
            base.copy([missing_a, missing_b], "/app")

    def test_copy_single_element_sequence_keeps_file_destination(self, tmp_path) -> None:
        """A one-element sequence collapses to a single source, so a file dest stays legal."""
        src = tmp_path / "a.txt"
        src.write_text("a")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy([str(src)], "/app/a.txt")
        assert isinstance(spec.layers[0], Copy)
        assert spec.layers[0].dest == "/app/a.txt"

    def test_fluent_arg_copy_and_switch_user_layers(self, tmp_path) -> None:
        f1 = tmp_path / "a.txt"
        f2 = tmp_path / "b.txt"
        f1.write_text("a")
        f2.write_text("b")
        spec = (
            ImageSpec.from_registry("base", pin_digest=False, stage_name="final")
            .arg("VER", "1.0")
            .copy([str(f1)], "/app/a.txt")
            .copy([str(f1), str(f2)], "/app/", chown="1000:1000")
            .copy_from_image("ghcr.io/astral-sh/uv:latest", ["/uv", "/uvx"], "/bin/")
            .switch_user("cennan")
        )
        assert spec.stage_name == "final"
        assert isinstance(spec.layers[0], Arg)
        assert isinstance(spec.layers[1], Copy)
        assert spec.layers[1].src == str(f1)
        assert spec.layers[1].src_paths == (str(f1),)
        assert isinstance(spec.layers[2], Copy)
        assert spec.layers[2].src == (str(f1), str(f2))
        assert spec.layers[2].src_paths == (str(f1), str(f2))
        assert spec.layers[2].chown == "1000:1000"
        assert isinstance(spec.layers[3], CopyFromImage)
        assert spec.layers[3].src_paths == ("/uv", "/uvx")
        assert isinstance(spec.layers[4], SwitchUser)
        assert spec.layers[4].user == "cennan"

    def test_expose_rejects_empty_and_out_of_range_ports(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="at least one port"):
            base.expose()
        with pytest.raises(ValueError, match="must be >= 1"):
            base.expose(0)
        with pytest.raises(ValueError, match="must be >= 1"):
            base.expose(-1)
        with pytest.raises(ValueError, match="must be <= 65535"):
            base.expose(65536)

    def test_volume_rejects_empty_paths(self) -> None:
        with pytest.raises(ValueError, match="at least one path"):
            ImageSpec.from_registry("base", pin_digest=False).volume()

    def test_user_and_chown_reject_negative_uid_gid(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="user uid must be >= 0"):
            base.user(uid=-1, gid=1000, name="app")
        with pytest.raises(ValueError, match="user gid must be >= 0"):
            base.user(uid=1000, gid=-1, name="app")
        with pytest.raises(ValueError, match="chown uid must be >= 0"):
            base.chown("/data", uid=-1, gid=0)
        with pytest.raises(ValueError, match="chown gid must be >= 0"):
            base.chown("/data", uid=0, gid=-1)

    def test_user_and_switch_user_reject_uid_gid_above_the_linux_maximum(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="user uid must be <="):
            base.user(uid=MAX_UID_GID + 1, gid=1000, name="app")
        with pytest.raises(ValueError, match="user gid must be <="):
            base.user(uid=1000, gid=MAX_UID_GID + 1, name="app")
        with pytest.raises(ValueError, match="switch_user user must be <="):
            base.switch_user(str(MAX_UID_GID + 1))
        with pytest.raises(ValueError, match="switch_user user group must be <="):
            base.switch_user(f"1000:{MAX_UID_GID + 1}")
        with pytest.raises(ValueError, match="copy chown"):
            base.copy("a.py", "/app/", content_hash="sha256:abc", chown=f"{MAX_UID_GID + 1}:0")

    @pytest.mark.parametrize(
        ("create_home", "home", "shell"),
        [
            pytest.param(True, None, None, id="all-default"),
            pytest.param(True, None, "/usr/sbin/nologin", id="default-home-nologin"),
            pytest.param(True, "/var/lib/app", None, id="custom-home"),
            pytest.param(True, "/var/lib/app", "/usr/sbin/nologin", id="custom-home-nologin"),
            pytest.param(False, None, None, id="no-home"),
            pytest.param(False, None, "/usr/sbin/nologin", id="no-home-nologin"),
            pytest.param(False, "/nonexistent", None, id="no-create-nonexistent-home"),
            pytest.param(False, "/nonexistent", "/usr/sbin/nologin", id="hardened"),
        ],
    )
    def test_user_accepts_all_option_combinations(
        self, create_home: bool, home: str | None, shell: str | None
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=create_home, home=home, shell=shell
        )

        assert spec.layers[0] == User(
            uid=1000, gid=1000, name="app", create_home=create_home, home=home, shell=shell
        )
        assert '# user(uid=1000, gid=1000, name="app"' in spec.to_dockerfile()

    @pytest.mark.parametrize(("uid", "gid"), [(999, 999), (1001, 1001)])
    def test_system_accounts_render_numeric_ids_verbatim(self, uid: int, gid: int) -> None:
        dockerfile = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .user(uid=uid, gid=gid, name="app", system=True)
            .to_dockerfile()
        )

        assert f"groupadd -r -g {gid} app" in dockerfile
        assert f"useradd -r -u {uid} -g {gid} -m -d /home/app app" in dockerfile

    @pytest.mark.parametrize(
        ("build", "match"),
        [
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", create_home=1),  # type: ignore[arg-type]  # runtime type boundary
                "user create_home must be a bool",
                id="create-home-int",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", create_home="yes"),  # type: ignore[arg-type]  # runtime type boundary
                "user create_home must be a bool",
                id="create-home-str",
            ),
            pytest.param(
                lambda base: base.user(uid=999, gid=999, name="app", system=1),  # type: ignore[arg-type]  # runtime type boundary
                "user system must be a bool",
                id="system-int",
            ),
            pytest.param(
                lambda base: base.user(uid=999, gid=999, name="app", system="true"),  # type: ignore[arg-type]  # runtime type boundary
                "user system must be a bool",
                id="system-str",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", on_conflict="overwrite"),  # type: ignore[arg-type]  # runtime type boundary
                "user on_conflict must be one of 'error', 'reuse'",
                id="on-conflict-unknown",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", on_conflict=1),  # type: ignore[arg-type]  # runtime type boundary
                "user on_conflict must be one of 'error', 'reuse'",
                id="on-conflict-int",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="home/app"),
                "Must be an absolute path",
                id="home-relative",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/home/app; id"),
                "Invalid user home",
                id="home-semicolon",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/home/$app"),
                "Invalid user home",
                id="home-variable",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/home/app\nUSER root"),
                "Invalid user home",
                id="home-newline-injection",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/home/*"),
                "Invalid user home",
                id="home-glob",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="~app"),
                "Invalid user home",
                id="home-tilde",
            ),
            pytest.param(
                lambda base: base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                    uid=1000, gid=1000, name="app", shell="usr/sbin/nologin"
                ),
                "Must be an absolute path",
                id="shell-relative",
            ),
            pytest.param(
                lambda base: base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                    uid=1000, gid=1000, name="app", shell="/usr/sbin/nologin:1000"
                ),
                "Invalid user shell",
                id="shell-colon",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/"),
                "cannot be used with create_home=True",
                id="home-root-with-create-home",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="//"),
                "cannot be used with create_home=True",
                id="home-double-slash-with-create-home",
            ),
            pytest.param(
                lambda base: base.user(uid=1000, gid=1000, name="app", home="/."),
                "cannot be used with create_home=True",
                id="home-root-dot-with-create-home",
            ),
            pytest.param(
                lambda base: base.user(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
                    uid=1000, gid=1000, name="app", shell="/bin/sh\nUSER root"
                ),
                "Invalid user shell",
                id="shell-newline-injection",
            ),
        ],
    )
    def test_user_rejects_invalid_options_at_construction(
        self, build: Callable[[ImageSpec], ImageSpec], match: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(ValueError, match=match):
            build(base)

    def test_user_accepts_root_home_when_create_home_is_false(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app", create_home=False, home="/"
        )
        layer = spec.layers[0]
        assert isinstance(layer, User)
        assert layer.create_home is False
        assert layer.home == "/"
        assert layer.effective_home == "/"

    def test_switch_user_home_validation(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        spec = base.switch_user("1000:1000", home="/home/app")
        layer = spec.layers[0]
        assert isinstance(layer, SwitchUser)
        assert layer.home == "/home/app"

        with pytest.raises(ValueError, match="Invalid switch_user home"):
            base.switch_user("1000:1000", home="/home/app\nUSER root")
        with pytest.raises(ValueError, match="Invalid switch_user home"):
            base.switch_user("1000:1000", home="/home/*")
        with pytest.raises(ValueError, match="Invalid switch_user home"):
            base.switch_user("1000:1000", home="var/lib/app")

    @pytest.mark.parametrize("user", ["root", "0", "00", "root:1000", "0:1000"])
    def test_switch_user_rejects_a_home_for_root(self, user: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="meaningless for root"):
            base.switch_user(user, home="/home/app")

    def test_healthcheck_fluent_api(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        shell_spec = base.healthcheck("curl -f http://localhost/ || exit 1")
        assert isinstance(shell_spec.layers[0], Healthcheck)
        assert shell_spec.layers[0].cmd == "curl -f http://localhost/ || exit 1"
        assert shell_spec.layers[0].interval is None

        exec_spec = base.healthcheck(
            ["curl", "-f", "http://localhost/health"],
            interval="30s",
            timeout="5s",
            start_period="10s",
            start_interval="2s",
            retries=3,
        )
        hc = exec_spec.layers[0]
        assert isinstance(hc, Healthcheck)
        assert hc.cmd == ("curl", "-f", "http://localhost/health")
        assert hc.interval == "30s"
        assert hc.timeout == "5s"
        assert hc.start_period == "10s"
        assert hc.start_interval == "2s"
        assert hc.retries == 3

        none_spec = base.healthcheck(None)
        assert isinstance(none_spec.layers[0], Healthcheck)
        assert none_spec.layers[0].cmd is None

    def test_healthcheck_validation_errors(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for bad_kwargs in (
            {"interval": "10s"},
            {"timeout": "5s"},
            {"start_period": "15s"},
            {"start_interval": "2s"},
            {"retries": 3},
        ):
            with pytest.raises(ValueError, match="does not accept timing/retry options"):
                base.healthcheck(None, **bad_kwargs)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match="cannot be empty"):
            base.healthcheck("")
        with pytest.raises(ValueError, match="cannot be empty"):
            base.healthcheck("   ")
        with pytest.raises(ValueError, match="cannot be empty"):
            base.healthcheck([])

    @pytest.mark.parametrize("cmd", rejected_sequence_shapes())
    def test_healthcheck_rejects_a_non_sequence_cmd(self, cmd: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(
            TypeError, match=r"healthcheck\(\) cmd must be a str or a sequence of str"
        ):
            base.healthcheck(cmd)  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    def test_copy_ignore_normalization_and_validation(self, tmp_path) -> None:
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "app.py").write_text("x = 1\n")
        base = ImageSpec.from_registry("base", pin_digest=False)

        spec = base.copy(
            str(src),
            "/app",
            ignore=["node_modules", "*.pyc", "__pycache__", "*.pyc"],
        )
        layer = spec.layers[0]
        assert isinstance(layer, Copy)
        assert layer.ignore == ("*.pyc", "__pycache__", "node_modules")

        spec_empty = base.copy(str(src), "/app", ignore=[])
        assert isinstance(spec_empty.layers[0], Copy)
        assert spec_empty.layers[0].ignore == ()

        spec_negated = base.copy(str(src), "/app", ignore=["*", "!app/", "*.pyc", "!app/"])
        assert isinstance(spec_negated.layers[0], Copy)
        assert spec_negated.layers[0].ignore == ("*", "!app/", "*.pyc", "!app/")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            base.copy(str(src), "/app", ignore=[""])
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            base.copy(str(src), "/app", ignore=["*.pyc", "   "])

    @pytest.mark.parametrize(
        "ignore",
        [pytest.param("*.pyc", id="str"), *rejected_sequence_shapes()],
    )
    def test_copy_ignore_rejects_text_binary_and_non_sequence_containers(
        self, ignore: object, tmp_path
    ) -> None:
        src = tmp_path / "pkg"
        src.mkdir()

        with pytest.raises(TypeError, match=r"copy\(\) ignore must be a sequence of patterns"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(src),
                "/app",
                ignore=ignore,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_newly_registered_distro_profile_is_accepted_automatically(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec.distros import DISTRO_PROFILES, DistroProfile

        custom_profile = DistroProfile(
            group_add="custom-groupadd {gid} {name}",
            user_add="custom-useradd {uid} {gid} {name}",
            ensure_curl="custom-pm install curl",
        )
        monkeypatch.setitem(DISTRO_PROFILES, "customos", custom_profile)

        base_spec = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        ).user(uid=1000, gid=1000, name="app")
        assert base_spec.distro == "customos"
        assert (
            "custom-groupadd 1000 app && custom-useradd 1000 1000 app" in base_spec.to_dockerfile()
        )

        portable_python_spec = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        ).add_python("3.12")
        assert "custom-pm install curl" in portable_python_spec.to_dockerfile(buildkit=False)

        parent_stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "parent"
        )
        derived_spec = ImageSpec.from_stage(
            parent_stage,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        ).user(uid=1000, gid=1000, name="app")
        assert derived_spec.distro == "customos"
        assert "custom-groupadd 1000 app" in derived_spec.to_dockerfile()

        with pytest.raises(ValueError, match="'customos'"):
            ImageSpec.from_registry(
                "base",
                pin_digest=False,
                distro="unknownos",  # type: ignore[arg-type]  # rejected at runtime
            )

    def test_custom_profile_rejects_custom_user_options_and_names_the_distro(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec.distros import DISTRO_PROFILES, DistroProfile

        monkeypatch.setitem(
            DISTRO_PROFILES,
            "customos",
            DistroProfile(
                group_add="custom-groupadd {gid} {name}",
                user_add="custom-useradd {uid} {gid} {name}",
                ensure_curl=None,
            ),
        )
        base = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        )

        # The legacy all-default account still renders through ``user_add``.
        legacy = base.user(uid=1000, gid=1000, name="app")
        assert "custom-useradd 1000 1000 app" in legacy.to_dockerfile()

        hardened = base.user(uid=1000, gid=1000, name="app", create_home=False)
        with pytest.raises(ValueError, match=r"'customos'.*does not support custom user options"):
            hardened.to_dockerfile()

    def test_distro_name_alias_mirrors_the_registered_profiles(self) -> None:
        """A built-in profile must be reachable through the ``DistroName`` annotation.

        The alias is the static form of ``DISTRO_PROFILES``; if a profile is added
        without the alias, callers declaring it get a type error for a supported distro.
        """
        from containerspec.distros import DISTRO_PROFILES, DistroName

        # ``DistroName`` is a PEP 695 alias, so the names it accepts live on ``__value__``.
        assert set(get_args(DistroName.__value__)) == set(DISTRO_PROFILES)

    def test_label_rejects_empty_and_non_mapping_inputs(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="at least one key-value pair"):
            base.label({})
        with pytest.raises(ValueError, match="at least one key-value pair"):
            Label(labels={})
        for bad in ("not-a-mapping", ["a", "b"], 42, None):
            with pytest.raises(TypeError, match="mapping"):
                base.label(bad)  # type: ignore[arg-type]
            with pytest.raises(TypeError, match="mapping"):
                Label(labels=bad)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_key",
        [
            pytest.param("", id="empty"),
            pytest.param("foo.", id="trailing-dot"),
            pytest.param("foo-", id="trailing-dash"),
            pytest.param("foo_", id="trailing-underscore"),
            pytest.param("foo/", id="trailing-slash"),
            pytest.param(".foo", id="leading-dot"),
            pytest.param("-foo", id="leading-dash"),
            pytest.param("_foo", id="leading-underscore"),
            pytest.param("/foo", id="leading-slash"),
            pytest.param("bad key", id="space"),
            pytest.param("a=b", id="equals"),
            pytest.param('a"b', id="double-quote"),
            pytest.param("a'b", id="single-quote"),
            pytest.param("a$b", id="dollar"),
            pytest.param("a\nUSER root", id="newline"),
            pytest.param("café", id="non-ascii"),
        ],
    )
    def test_label_rejects_invalid_keys(self, bad_key: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="label key"):
            base.label({bad_key: "val"})

    @pytest.mark.parametrize(
        "reserved_key",
        [
            "containerspec",
            "ContainerSpec",
            "CONTAINERSPEC",
            "containerspec.image_spec",
            "ContainerSpec.version",
            "CONTAINERSPEC.META",
        ],
    )
    def test_label_rejects_reserved_containerspec_namespace(self, reserved_key: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="reserved"):
            base.label({reserved_key: "val"})

    def test_label_rejects_non_string_keys_and_values(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="label key must be a str"):
            base.label({123: "val"})  # type: ignore[dict-item]
        with pytest.raises(ValueError, match="must be a str"):
            base.label({"org.example.port": 8080})  # type: ignore[dict-item]

    def test_label_and_user_reject_non_bool_flags(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="label expand must be a bool"):
            base.label({"org.example": "1"}, expand=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="user switch must be a bool"):
            base.user(uid=1000, gid=1000, name="app", switch=1)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("bad_value", "match"),
        [
            pytest.param("val\nUSER root", "control characters", id="newline"),
            pytest.param("val\rUSER root", "control characters", id="cr"),
            pytest.param("val\tother", "control characters", id="tab"),
            pytest.param("val\x00null", "control characters", id="nul"),
            pytest.param("val\x85nel", "control characters", id="c1-nel"),
            pytest.param("val\x9bcsi", "control characters", id="c1-csi"),
            pytest.param("val\u2028sep", "control characters", id="unicode-line-sep"),
            pytest.param("val\u2029sep", "control characters", id="unicode-para-sep"),
            pytest.param("trailing\\", "trailing backslash", id="trailing-backslash"),
            pytest.param("trailing\\   ", "trailing backslash", id="trailing-backslash-spaces"),
        ],
    )
    def test_label_rejects_invalid_values(self, bad_value: str, match: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match=match):
            base.label({"org.example.note": bad_value})


class TestImageSpecConstructionValidation:
    """Direct ``ImageSpec`` construction validates field-local state eagerly."""

    @pytest.mark.parametrize(
        ("overrides", "error", "match"),
        [
            pytest.param({"base": ""}, ValueError, "cannot be empty", id="empty-base"),
            pytest.param(
                {"base": "base\nUSER root"}, ValueError, "Invalid base image", id="base-injection"
            ),
            pytest.param(
                {"base": "app@sha256:no"},
                ValueError,
                "Invalid base image digest",
                id="malformed-base-digest",
            ),
            pytest.param(
                {"pin_digest": 1},
                ValueError,
                "pin_digest must be a bool",
                id="non-bool-pin",
            ),
            pytest.param(
                {"_base_is_stage": 1},
                ValueError,
                "base stage flag must be a bool",
                id="non-bool-base-is-stage",
            ),
            pytest.param(
                {"distro": ["debian"]},
                ValueError,
                "distro must be a str",
                id="unhashable-distro",
            ),
            pytest.param(
                {"distro": "solaris"}, ValueError, "distro must be one of", id="unknown-distro"
            ),
            pytest.param(
                {"stage_name": "bad\nUSER root"},
                ValueError,
                "Invalid stage name",
                id="invalid-stage-name",
            ),
            pytest.param(
                {"stage_name": "1runtime"},
                ValueError,
                "Invalid stage name",
                id="digit-prefixed-stage-name",
            ),
            pytest.param(
                {"layers": [AptInstall(("git",))]},
                TypeError,
                "layers must be a tuple",
                id="non-tuple-layers",
            ),
            pytest.param(
                {"stages": [ImageSpec.from_registry("node:22", pin_digest=False).with_stage("b")]},
                TypeError,
                "stages must be a tuple",
                id="non-tuple-stages",
            ),
        ],
    )
    def test_rejects_invalid_fields(
        self, overrides: dict[str, object], error: type[Exception], match: str
    ) -> None:
        kwargs: dict[str, object] = {"base": "base", **overrides}

        with pytest.raises(error, match=match):
            ImageSpec(**kwargs)  # type: ignore[arg-type]  # runtime type boundary


class TestFluentEagerValidation:
    @pytest.mark.parametrize("method", ["entrypoint", "cmd"], ids=["entrypoint", "cmd"])
    @pytest.mark.parametrize(
        "commands",
        [pytest.param("sh -c", id="str"), *rejected_sequence_shapes()],
    )
    def test_command_methods_reject_a_non_sequence_container(
        self, method: str, commands: object
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(TypeError, match="expects a sequence of command arguments"):
            getattr(base, method)(commands)
        assert base.layers == ()

    def test_env_rejects_a_non_mapping(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(TypeError, match="env vars must be a mapping"):
            base.env(["A=1"])  # type: ignore[arg-type]  # runtime type boundary

    def test_env_rejects_a_non_str_key_before_sorting(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="env key must be a str"):
            base.env({1: "value", "A": "value"})  # type: ignore[dict-item]  # runtime type boundary

    def test_package_installers_reject_a_non_str_package_before_sorting(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="package name must be a str"):
            base.apt_install("git", 1)  # type: ignore[arg-type]  # runtime type boundary

    def test_package_installers_reject_a_credentialed_url_without_echoing_it(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="a URL may not embed credentials") as exc_info:
            base.apt_install("curl", "https://deploy:s3cr3t-token@example.test/pkg.deb")

        message = str(exc_info.value)
        assert "deploy" not in message
        assert "s3cr3t-token" not in message

    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"])
    def test_python_installers_reject_a_non_str_package_before_sorting(
        self, installer: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="package must be a str"):
            getattr(base, installer)("httpx", 1)

    @pytest.mark.parametrize(
        "method", ["run_commands", "run_script"], ids=["run-commands", "run-script"]
    )
    @pytest.mark.parametrize(
        "mounts",
        [
            pytest.param("--mount=type=cache", id="str"),
            *rejected_sequence_shapes(),
            pytest.param(42, id="int"),
        ],
    )
    def test_run_mounts_reject_a_non_sequence_container(self, method: str, mounts: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(TypeError, match=rf"{method}\(\) mounts must be a sequence"):
            if method == "run_commands":
                base.run_commands("echo hi", mounts=mounts)  # type: ignore[arg-type]  # runtime type boundary
            else:
                base.run_script("echo hi", mounts=mounts)  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_cache_options_are_keyword_only(self, manager: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(TypeError):
            getattr(base, f"{manager}_update")(True)  # type: ignore[misc]  # keyword-only contract
        assert base.layers == ()

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_cache_bust_rejects_an_arg_missing_from_the_current_stage(
        self, manager: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(ValueError, match="cache_bust_arg 'SECURITY_UPDATE' is not declared"):
            getattr(base, f"{manager}_update")(cache_bust_arg="SECURITY_UPDATE")
        assert base.layers == ()

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_rejects_a_cache_bust_arg_shadowed_by_env(self, manager: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).arg("SECURITY_UPDATE")

        with pytest.raises(
            ValueError, match="cache_bust_arg 'SECURITY_UPDATE' is shadowed by an active ENV"
        ):
            getattr(base.env({"SECURITY_UPDATE": "daily"}), f"{manager}_update")(
                cache_bust_arg="SECURITY_UPDATE"
            )

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_forwards_cache_options_to_its_layer(self, manager: str) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False).arg("SECURITY_UPDATE"),
            f"{manager}_update",
        )(no_cache=True, cache_bust_arg="SECURITY_UPDATE")

        layer = spec.layers[-1]
        assert isinstance(layer, SystemUpdate)
        assert (layer.manager, layer.no_cache, layer.cache_bust_arg) == (
            manager,
            True,
            "SECURITY_UPDATE",
        )

    @pytest.mark.parametrize("no_cache", [1, "yes"], ids=repr)
    def test_update_rejects_a_non_bool_no_cache(self, no_cache: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="system_update no_cache must be a bool"):
            base.apt_update(no_cache=no_cache)  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    def test_update_rejects_an_invalid_cache_bust_arg_name(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="system_update cache_bust_arg"):
            base.apt_update(cache_bust_arg="SECURITY-UPDATE")
        assert base.layers == ()

    def test_volume_rejects_a_non_str_path_before_sorting(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="volume path must be a str"):
            base.volume("/data", 1)  # type: ignore[arg-type]  # runtime type boundary

    def test_expose_rejects_a_non_int_port_before_sorting(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="expose port must be an int"):
            base.expose(8080, "8000")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        "signal",
        [
            pytest.param(True, id="bool"),
            pytest.param(0, id="zero"),
            pytest.param(65, id="too-high"),
            pytest.param("SIG", id="sig-alone"),
            pytest.param("RTMIN+16", id="realtime-overflow"),
        ],
    )
    def test_stopsignal_rejects_invalid_input_before_appending(self, signal: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="stopsignal"):
            base.stopsignal(signal)  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    @pytest.mark.parametrize("commands", ["/bin/sh", b"/bin/sh"], ids=["str", "bytes"])
    def test_shell_rejects_a_bare_string(self, commands: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(TypeError, match="sequence of str"):
            base.shell(commands)  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    @pytest.mark.parametrize(
        "commands",
        [[], [""], ["/bin/sh", "a\nb"]],
        ids=["empty", "blank-executable", "newline"],
    )
    def test_shell_rejects_invalid_argv_before_appending(self, commands: list[str]) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="shell"):
            base.shell(commands)
        assert base.layers == ()

    @pytest.mark.parametrize("content_hash", [0, False], ids=["int", "bool"])
    def test_copy_rejects_a_non_str_content_hash_before_disk_access(
        self, content_hash: object
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy content_hash must be a str"):
            base.copy(
                "missing.py",
                "/app/app.py",
                content_hash=content_hash,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_copy_rejects_a_non_str_ignore_pattern_before_disk_access(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy ignore pattern must be a str"):
            base.copy(
                "missing.py",
                "/app/app.py",
                ignore=[1],  # type: ignore[list-item]  # runtime type boundary
            )

    def test_copy_rejects_an_invalid_source_before_disk_access(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="Invalid copy src"):
            base.copy("missing file.py", "/app/app.py")

    def test_copy_rejects_an_invalid_chown_before_disk_access(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="copy chown"):
            base.copy("missing.py", "/app/app.py", chown="root; evil")

    @pytest.mark.parametrize(
        "method",
        ["copy", "copy_from_stage", "copy_from_image"],
        ids=["copy", "copy-from-stage", "copy-from-image"],
    )
    @pytest.mark.parametrize("src", [*rejected_sequence_shapes(), pytest.param(1, id="int")])
    def test_copy_methods_reject_a_non_sequence_source(self, method: str, src: object) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")

        with pytest.raises(TypeError, match=rf"{method}\(\) src must be a str or sequence of str"):
            if method == "copy":
                base.copy(src, "/app/app.py")  # type: ignore[arg-type]  # runtime type boundary
            elif method == "copy_from_stage":
                base.copy_from_stage(stage, src, "/app/app.py")  # type: ignore[arg-type]  # runtime type boundary
            else:
                base.copy_from_image("img:latest", src, "/app/app.py")  # type: ignore[arg-type]  # runtime type boundary
        assert base.layers == ()

    @pytest.mark.parametrize(
        "method",
        ["copy", "copy_from_stage", "copy_from_image"],
        ids=["copy", "copy-from-stage", "copy-from-image"],
    )
    def test_copy_methods_reject_a_non_str_single_source_element(self, method: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")

        with pytest.raises(ValueError, match=rf"{method} src must be a str"):
            if method == "copy":
                base.copy(
                    [1],  # type: ignore[list-item]  # runtime type boundary
                    "/app/",
                )
            elif method == "copy_from_stage":
                base.copy_from_stage(
                    stage,
                    [1],  # type: ignore[list-item]  # runtime type boundary
                    "/app/",
                )
            else:
                base.copy_from_image(
                    "img:latest",
                    [1],  # type: ignore[list-item]  # runtime type boundary
                    "/app/",
                )

    def test_env_rejects_a_non_bool_expand_flag(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="env expand must be a bool"):
            base.env({"A": "1"}, expand=1)  # type: ignore[arg-type]  # runtime type boundary

    def test_user_rejects_a_non_bool_alpine_flag(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="user alpine must be a bool"):
            base.user(uid=1000, gid=1000, name="app", alpine=1)  # type: ignore[arg-type]  # runtime type boundary
