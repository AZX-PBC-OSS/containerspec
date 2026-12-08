from __future__ import annotations

import pytest

from containerspec import (
    AddPython,
    ApkInstall,
    AptInstall,
    Arg,
    BrewInstall,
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
    NpmInstall,
    NvmInstall,
    PipInstall,
    RunCommands,
    SwitchUser,
    User,
    UvPipInstall,
    Volume,
    Workdir,
)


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

    def test_env_sorted_by_key(self) -> None:
        spec = ImageSpec.from_registry("base").env({"B": "2", "A": "1"})
        assert isinstance(spec.layers[0], Env)
        assert dict(spec.layers[0].vars) == {"A": "1", "B": "2"}

    def test_run_commands_preserves_order(self) -> None:
        spec = ImageSpec.from_registry("base").run_commands("echo a", "echo b")
        assert isinstance(spec.layers[0], RunCommands)
        assert spec.layers[0].commands == ("echo a", "echo b")

    def test_workdir(self) -> None:
        spec = ImageSpec.from_registry("base").workdir("/app")
        assert isinstance(spec.layers[0], Workdir)
        assert spec.layers[0].path == "/app"

    def test_chown_default(self) -> None:
        spec = ImageSpec.from_registry("base").chown("/foo")
        assert isinstance(spec.layers[0], Chown)
        assert spec.layers[0].uid is None
        assert spec.layers[0].gid is None

    def test_chown_explicit(self) -> None:
        spec = ImageSpec.from_registry("base").chown("/foo", uid=0, gid=0)
        assert spec.layers[0].uid == 0
        assert spec.layers[0].gid == 0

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
        assert any(isinstance(layer, CopyFromStage) for layer in runtime.layers)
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

    def test_dnf_install_sorted(self) -> None:
        spec = ImageSpec.from_registry("base").dnf_install("git", "curl")
        assert isinstance(spec.layers[0], DnfInstall)
        assert spec.layers[0].packages == ("curl", "git")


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

    def test_run_commands_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one command"):
            ImageSpec.from_registry("base").run_commands()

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

    def test_new_fluent_layer_methods(self, tmp_path) -> None:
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

    def test_resolve_hf_home_last_env_wins(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HF_HOME": "/first"})
            .env({"HF_HOME": "/second"})
        )
        assert spec._resolve_hf_home() == "/second"

    def test_resolve_hf_home_derives_from_non_root_user_and_stage_inheritance(self) -> None:
        non_root = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        assert non_root._resolve_hf_home() == "/home/app/.cache/huggingface"

        explicit_home = ImageSpec.from_registry("base", pin_digest=False).switch_user(
            "1000:1000", home="/srv/app"
        )
        assert explicit_home._resolve_hf_home() == "/srv/app/.cache/huggingface"

        unknown_numeric = ImageSpec.from_registry("base", pin_digest=False).switch_user("1000:1000")
        assert unknown_numeric._resolve_hf_home() is None

        unknown_named = ImageSpec.from_registry("base", pin_digest=False).switch_user("nobody")
        assert unknown_named._resolve_hf_home() is None

        explicit_root = ImageSpec.from_registry("base", pin_digest=False).switch_user("root")
        assert explicit_root._resolve_hf_home() == "/root/.cache/huggingface"

        numeric_after_created_user = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .switch_user("1000:1000")
        )
        assert numeric_after_created_user._resolve_hf_home() == "/home/app/.cache/huggingface"

        parent_user_stage = non_root.with_stage("base_stage")
        child = ImageSpec.from_stage(parent_user_stage)
        assert child._resolve_hf_home() == "/home/app/.cache/huggingface"
        assert child._resolve_uid() == 1000

        parent_env_stage = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HF_HOME": "/stage/hf"})
            .with_stage("env_stage")
        )
        assert ImageSpec.from_stage(parent_env_stage)._resolve_hf_home() == "/stage/hf"
        assert (
            ImageSpec.from_stage(parent_env_stage).env({"HF_HOME": "/child/hf"})._resolve_hf_home()
            == "/child/hf"
        )

    def test_resolve_uid_handles_switch_user(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.switch_user("1000")._resolve_uid() == 1000
        assert base.switch_user("2000:2000")._resolve_uid() == 2000
        assert base.user(uid=1000, gid=1000, name="app").switch_user("root")._resolve_uid() == 0
        assert base.user(uid=1000, gid=1000, name="app").switch_user("0:0")._resolve_uid() == 0
        assert (
            base.user(uid=1000, gid=1000, name="app")
            .switch_user("root")
            .switch_user("app")
            ._resolve_uid()
            == 1000
        )
        assert base.user(uid=1000, gid=1000, name="app").switch_user("other")._resolve_uid() is None
        assert base.switch_user("nobody")._resolve_uid() is None

    def test_switch_user_home_validation(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        spec = base.switch_user("1000:1000", home="/home/app")
        layer = spec.layers[0]
        assert isinstance(layer, SwitchUser)
        assert layer.home == "/home/app"

        with pytest.raises(ValueError):
            base.switch_user("1000:1000", home="/home/app\nUSER root")
        with pytest.raises(ValueError):
            base.switch_user("1000:1000", home="/home/*")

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

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            base.copy(str(src), "/app", ignore=[""])
        with pytest.raises(ValueError, match="empty or whitespace-only"):
            base.copy(str(src), "/app", ignore=["*.pyc", "   "])
        with pytest.raises(ValueError, match="not a bare str"):
            base.copy(str(src), "/app", ignore="*.pyc")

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
            "customos:1.0", pin_digest=False, distro="customos"
        ).user(uid=1000, gid=1000, name="app")
        assert base_spec.distro == "customos"
        assert (
            "custom-groupadd 1000 app && custom-useradd 1000 1000 app" in base_spec.to_dockerfile()
        )

        portable_python_spec = ImageSpec.from_registry(
            "customos:1.0", pin_digest=False, distro="customos"
        ).add_python("3.12")
        assert "custom-pm install curl" in portable_python_spec.to_dockerfile(buildkit=False)

        parent_stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "parent"
        )
        derived_spec = ImageSpec.from_stage(parent_stage, distro="customos").user(
            uid=1000, gid=1000, name="app"
        )
        assert derived_spec.distro == "customos"
        assert "custom-groupadd 1000 app" in derived_spec.to_dockerfile()

        with pytest.raises(ValueError, match="'customos'"):
            ImageSpec.from_registry("base", pin_digest=False, distro="unknownos")
