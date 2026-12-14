from __future__ import annotations

import hashlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from containerspec import ImageSpec, SpecValidationError, StageSpec
from containerspec.layers import (
    AddPython,
    AnyLayer,
    ApkInstall,
    AptInstall,
    Arg,
    AurInstall,
    BindMount,
    BrewInstall,
    CacheMount,
    CargoInstall,
    Chown,
    Cmd,
    Copy,
    CopyFromImage,
    CopyFromStage,
    DnfInstall,
    Entrypoint,
    Env,
    Expose,
    GemInstall,
    GoInstall,
    Healthcheck,
    Label,
    Layer,
    NpmInstall,
    NvmInstall,
    PacmanInstall,
    PipInstall,
    PnpmInstall,
    PnpmInstallLockfile,
    PnpmSetup,
    RunCommands,
    RunScript,
    SecretMount,
    Shell,
    Stopsignal,
    SwitchUser,
    SystemUpdate,
    User,
    UvPipInstall,
    UvSync,
    UvxInstall,
    Volume,
    Workdir,
    YarnInstall,
    ZypperInstall,
    layer_payload,
    require_buildkit_for_layer,
)
from containerspec.validation import MAX_UID_GID
from tests.conftest import rejected_sequence_shapes


def _layer_payload(spec: ImageSpec, layer_type: str) -> dict[str, Any]:
    payload = spec._canonical_payload(client=None)
    return next(layer for layer in payload["layers"] if layer["type"] == layer_type)


_PYTHON_PACKAGE_INSTALL_LAYERS: list[tuple[type[Layer], str]] = [
    (UvPipInstall, "uv_pip_install"),
    (PipInstall, "pip_install"),
]
_PACKAGE_INSTALL_LAYERS: list[tuple[type[Layer], str]] = [
    (AptInstall, "apt_install"),
    (ApkInstall, "apk_install"),
    (DnfInstall, "dnf_install"),
    (PacmanInstall, "pacman_install"),
    (ZypperInstall, "zypper_install"),
    (AurInstall, "aur_install"),
    *_PYTHON_PACKAGE_INSTALL_LAYERS,
    (NpmInstall, "npm_install"),
    (PnpmInstall, "pnpm_install"),
    (BrewInstall, "brew_install"),
    (CargoInstall, "cargo_install"),
    (UvxInstall, "uvx_install"),
    (YarnInstall, "yarn_install"),
    (GemInstall, "gem_install"),
    (GoInstall, "go_install"),
]
# Non-Python managers shell-validate bare package names; the pip family accepts
# PEP 508 requirements and index options instead (see TestPythonPackageInstall).
_SHELL_PACKAGE_INSTALL_LAYERS = [
    entry for entry in _PACKAGE_INSTALL_LAYERS if entry not in _PYTHON_PACKAGE_INSTALL_LAYERS
]
_PACKAGE_INSTALL_IDS = [label for _, label in _PACKAGE_INSTALL_LAYERS]
_SHELL_PACKAGE_INSTALL_IDS = [label for _, label in _SHELL_PACKAGE_INSTALL_LAYERS]
_PYTHON_PACKAGE_INSTALL_IDS = [label for _, label in _PYTHON_PACKAGE_INSTALL_LAYERS]


class TestLayerPayload:
    @pytest.mark.parametrize(
        ("layer_cls", "layer_type"), _PACKAGE_INSTALL_LAYERS, ids=_PACKAGE_INSTALL_IDS
    )
    def test_package_install_payload_names_its_layer_type(
        self, layer_cls: Callable[..., AnyLayer], layer_type: str
    ) -> None:
        spec = ImageSpec(base="base", pin_digest=False, layers=(layer_cls(("git", "curl")),))

        assert _layer_payload(spec, layer_type) == {
            "type": layer_type,
            "packages": ["git", "curl"],
        }

    def test_rust_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).rust_install()

        assert _layer_payload(spec, "rust_install") == {"type": "rust_install"}

    def test_run_commands_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands("echo hi")
        assert _layer_payload(spec, "run_commands") == {
            "type": "run_commands",
            "commands": ["echo hi"],
        }

    def test_run_commands_mounts_payload_preserves_caller_order(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "echo hi",
            mounts=[
                SecretMount("build_token"),
                CacheMount("/var/cache/app", sharing="shared", id="team/app"),
            ],
        )

        assert _layer_payload(spec, "run_commands") == {
            "type": "run_commands",
            "commands": ["echo hi"],
            "mounts": [
                {"type": "secret", "id": "build_token", "required": False},
                {
                    "type": "cache",
                    "target": "/var/cache/app",
                    "sharing": "shared",
                    "id": "team/app",
                },
            ],
        }

    def test_run_commands_mount_payload_includes_canonical_options(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "echo hi",
            mounts=[
                CacheMount(
                    "/var//cache/./app",
                    sharing="private",
                    id="team/app",
                    uid=1000,
                    gid=1001,
                    mode="770",
                ),
                SecretMount(
                    "build_token",
                    target="/run//secrets/./token",
                    required=True,
                    mode="400",
                    uid=0,
                    gid=0,
                ),
            ],
        )

        assert _layer_payload(spec, "run_commands")["mounts"] == [
            {
                "type": "cache",
                "target": "/var/cache/app",
                "sharing": "private",
                "id": "team/app",
                "uid": 1000,
                "gid": 1001,
                "mode": "0770",
            },
            {
                "type": "secret",
                "id": "build_token",
                "required": True,
                "target": "/run/secrets/token",
                "uid": 0,
                "gid": 0,
                "mode": "0400",
            },
        ]

    def test_run_script_payload_records_the_canonical_script_only(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi")

        assert _layer_payload(spec, "run_script") == {
            "type": "run_script",
            "script": "echo hi\n",
        }

    def test_run_script_payload_records_shell_and_mounts_when_set(self) -> None:
        spec = ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
            "base", pin_digest=False
        ).run_script(
            "echo hi\n",
            shell=["/bin/bash", "-euo", "pipefail"],
            mounts=[SecretMount("build_token"), CacheMount("/var/cache/app")],
        )

        assert _layer_payload(spec, "run_script") == {
            "type": "run_script",
            "script": "echo hi\n",
            "shell": ["/bin/bash", "-euo", "pipefail"],
            "mounts": [
                {"type": "secret", "id": "build_token", "required": False},
                {"type": "cache", "target": "/var/cache/app", "sharing": "locked"},
            ],
        }

    def test_copy_chmod_payload_canonicalizes_and_omits_default(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")

        plain_copy = base.copy("a.py", "/app/", content_hash="sha256:1")
        chmod_copy = base.copy("a.py", "/app/", content_hash="sha256:1", chmod="755")
        chmod_stage = base.copy_from_stage(stage, "/dist", "/srv", chmod="0700")
        chmod_image = base.copy_from_image(
            "ghcr.io/astral-sh/uv:0.13.7", "/uv", "/bin/", chmod="644"
        )

        assert "chmod" not in _layer_payload(plain_copy, "copy")
        assert _layer_payload(chmod_copy, "copy")["chmod"] == "0755"
        assert _layer_payload(chmod_stage, "copy_from_stage")["chmod"] == "0700"
        assert _layer_payload(chmod_image, "copy_from_image")["chmod"] == "0644"
        assert chmod_copy.content_hash(client=None) != plain_copy.content_hash(client=None)

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_helpers_payload_names_their_manager(self, manager: str) -> None:
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), f"{manager}_update")()

        assert _layer_payload(spec, "system_update") == {
            "type": "system_update",
            "manager": manager,
        }

    @pytest.mark.parametrize("manager", ["apt", "dnf", "pacman", "zypper"])
    def test_update_cache_options_reach_the_payload(self, manager: str) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False).arg("SECURITY_UPDATE"),
            f"{manager}_update",
        )(no_cache=True, cache_bust_arg="SECURITY_UPDATE")

        assert _layer_payload(spec, "system_update") == {
            "type": "system_update",
            "manager": manager,
            "no_cache": True,
            "cache_bust_arg": "SECURITY_UPDATE",
        }

    def test_expose_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).expose(8000)
        assert _layer_payload(spec, "expose") == {"type": "expose", "ports": [8000]}

    def test_expose_sorts_ports(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).expose(8080, 8000)
        assert _layer_payload(spec, "expose") == {"type": "expose", "ports": [8000, 8080]}

    def test_cmd_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).cmd(["vllm"])
        assert _layer_payload(spec, "cmd") == {"type": "cmd", "commands": ["vllm"]}

    def test_cmd_none_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).cmd(None)
        assert _layer_payload(spec, "cmd") == {"type": "cmd", "commands": None}

    def test_volume_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).volume("/data")
        assert _layer_payload(spec, "volume") == {"type": "volume", "paths": ["/data"]}

    def test_add_python_payload_and_top_level_render_sha256(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).add_python("3.12")
        payload = spec._canonical_payload(client=None)
        assert _layer_payload(spec, "add_python") == {
            "type": "add_python",
            "version": "3.12",
        }
        assert (
            payload["render_sha256"]
            == hashlib.sha256(spec.to_dockerfile(buildkit=True).encode("utf-8")).hexdigest()
        )

    @pytest.mark.parametrize("non_root", [False, True], ids=["root", "non-root"])
    def test_add_python_portable_payload_records_render_sha256(self, non_root: bool) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
        if non_root:
            spec = spec.user(uid=1000, gid=1000, name="app")
        spec = spec.add_python("3.12")
        payload = spec._canonical_payload(client=None, buildkit=False)
        layer = next(entry for entry in payload["layers"] if entry["type"] == "add_python")

        assert layer == {"type": "add_python", "version": "3.12"}
        assert (
            payload["render_sha256"]
            == hashlib.sha256(spec.to_dockerfile(buildkit=False).encode("utf-8")).hexdigest()
        )

    def test_user_payload_and_top_level_render_sha256(self) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        payload = spec._canonical_payload(client=None)
        assert _layer_payload(spec, "user") == {
            "type": "user",
            "uid": 1000,
            "gid": 1000,
            "name": "app",
            "alpine": False,
        }
        assert (
            payload["render_sha256"]
            == hashlib.sha256(spec.to_dockerfile().encode("utf-8")).hexdigest()
        )

    def test_user_payload_records_only_non_default_options(self) -> None:
        default_layer = User(uid=1000, gid=1000, name="app")
        hardened_layer = User(  # noqa: S604  # User.shell is a login-shell path, not a subprocess shell
            uid=1000,
            gid=1000,
            name="app",
            create_home=False,
            home="/var/lib/app",
            shell="/usr/sbin/nologin",
        )

        default_payload = layer_payload(default_layer)
        hardened_payload = layer_payload(hardened_layer)

        assert "create_home" not in default_payload
        assert "home" not in default_payload
        assert "shell" not in default_payload
        assert hardened_payload["create_home"] is False
        assert hardened_payload["home"] == "/var/lib/app"
        assert hardened_payload["shell"] == "/usr/sbin/nologin"

    def test_copy_payload(self, tmp_path) -> None:
        from containerspec.layers import Copy

        src = tmp_path / "file.py"
        src.write_text("print('hello')")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/dest.py")
        layer = spec.layers[0]
        assert isinstance(layer, Copy)
        assert len(layer.src_hashes) == 1
        assert len(layer.src_hashes[0]) == 64
        payload = layer_payload(layer)
        assert payload["type"] == "copy"
        assert payload["src"] == "file.py"
        assert payload["dest"] == "/dest.py"
        assert payload["content_hash"] != ""
        assert "src_hashes" not in payload

        explicit_spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(src), "/dest.py", content_hash="sha256:explicit"
        )
        explicit_layer = explicit_spec.layers[0]
        assert isinstance(explicit_layer, Copy)
        assert explicit_layer.src_hashes == ()

    def test_label_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).label(
            {
                "org.opencontainers.image.version": "1.0.0",
                "app.kubernetes.io/name": "assay",
            }
        )
        assert _layer_payload(spec, "label") == {
            "type": "label",
            "labels": {
                "app.kubernetes.io/name": "assay",
                "org.opencontainers.image.version": "1.0.0",
            },
        }

    def test_label_expand_payload_omits_default_and_records_true(self) -> None:
        default_payload = layer_payload(Label(labels={"org.example": "1.0.0"}))
        assert "expand" not in default_payload

        expanded_payload = layer_payload(Label(labels={"org.example": "1.0.0"}, expand=True))
        assert expanded_payload == {
            "type": "label",
            "labels": {"org.example": "1.0.0"},
            "expand": True,
        }

    def test_user_switch_payload_omits_default_and_records_false(self) -> None:
        default_payload = layer_payload(User(uid=1000, gid=1000, name="app"))
        assert "switch" not in default_payload

        deferred_payload = layer_payload(User(uid=1000, gid=1000, name="app", switch=False))
        assert deferred_payload["switch"] is False

    def test_user_numeric_switch_is_the_default_for_payload_and_equality(self) -> None:
        default = User(uid=1000, gid=1000, name="app")
        numeric = User(uid=1000, gid=1000, name="app", switch="numeric")

        assert numeric == default
        assert numeric.switch is True
        assert layer_payload(numeric) == layer_payload(default)

    def test_user_name_switch_payload_records_the_name_spelling(self) -> None:
        payload = layer_payload(User(uid=1000, gid=1000, name="app", switch="name"))

        assert payload["switch"] == "name"

    def test_user_system_payload_omits_default_and_records_true(self) -> None:
        default_payload = layer_payload(User(uid=999, gid=999, name="app"))
        assert "system" not in default_payload

        system_payload = layer_payload(User(uid=999, gid=999, name="app", system=True))
        assert system_payload["system"] is True

    def test_user_on_conflict_payload_omits_default_and_records_reuse(self) -> None:
        default_payload = layer_payload(User(uid=1000, gid=1000, name="app"))
        assert "on_conflict" not in default_payload

        reuse_payload = layer_payload(User(uid=1000, gid=1000, name="app", on_conflict="reuse"))
        assert reuse_payload["on_conflict"] == "reuse"

    def test_copy_payload_uses_canonical_source_identity(self, tmp_path) -> None:
        """Directory sources copy their contents (``.``); files keep their basename."""
        tree = tmp_path / "run-1" / "pkg"
        tree.mkdir(parents=True)
        (tree / "mod.py").write_text("x = 1\n")
        readme = tmp_path / "run-1" / "README.md"
        readme.write_text("# docs\n")

        directory_payload = layer_payload(
            ImageSpec.from_registry("base", pin_digest=False).copy(str(tree), "/app").layers[0]
        )
        assert directory_payload["src"] == "."

        multi_payload = layer_payload(
            ImageSpec.from_registry("base", pin_digest=False)
            .copy([str(tree), str(readme)], "/app/")
            .layers[0]
        )
        assert multi_payload["src"] == [".", "README.md"]

    def test_copy_payload_explicit_hash_canonicalises_without_statting(self) -> None:
        """Globs stay verbatim; literal paths reduce to their basename with no disk access."""
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            ["dist/*.whl", "dist/app?.txt", "build/artifact.tar"],
            "/app/",
            content_hash="sha256:abc",
        )
        assert layer_payload(spec.layers[0])["src"] == [
            "dist/*.whl",
            "dist/app?.txt",
            "artifact.tar",
        ]

    def test_brew_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq", "yq")
        assert _layer_payload(spec, "brew_install") == {
            "type": "brew_install",
            "packages": ["jq", "yq"],
        }

    def test_nvm_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).nvm_install("20")
        assert _layer_payload(spec, "nvm_install") == {
            "type": "nvm_install",
            "version": "20",
        }

    def test_npm_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).npm_install(
            "typescript", "prettier"
        )
        assert _layer_payload(spec, "npm_install") == {
            "type": "npm_install",
            "packages": ["prettier", "typescript"],
        }

    def test_dnf_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).dnf_install("git", "curl")
        assert _layer_payload(spec, "dnf_install") == {
            "type": "dnf_install",
            "packages": ["curl", "git"],
        }

    def test_arg_payload_and_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        spec_no_default = base.arg("VERSION")
        spec_no_default_expand = base.arg("VERSION", expand=True)
        spec_with_default = base.arg("VERSION", "1.0")
        spec_literal_dollar = base.arg("TOKEN", "abc$def")
        spec_expanded_dollar = base.arg("TOKEN", "abc$def", expand=True)
        spec_expanded_plain = base.arg("VERSION", "1.0", expand=True)
        assert _layer_payload(spec_no_default, "arg") == {
            "type": "arg",
            "name": "VERSION",
        }
        assert _layer_payload(spec_no_default_expand, "arg") == {
            "type": "arg",
            "name": "VERSION",
        }
        assert _layer_payload(spec_with_default, "arg") == {
            "type": "arg",
            "name": "VERSION",
            "default": "1.0",
        }
        assert _layer_payload(spec_literal_dollar, "arg") == {
            "type": "arg",
            "name": "TOKEN",
            "default": "abc$def",
            "expand": False,
        }
        assert _layer_payload(spec_expanded_dollar, "arg") == {
            "type": "arg",
            "name": "TOKEN",
            "default": "abc$def",
            "expand": True,
        }
        assert _layer_payload(spec_expanded_plain, "arg") == {
            "type": "arg",
            "name": "VERSION",
            "default": "1.0",
            "expand": True,
        }
        assert spec_no_default.content_hash(client=None) != spec_with_default.content_hash(
            client=None
        )
        assert spec_literal_dollar.content_hash(client=None) != spec_expanded_dollar.content_hash(
            client=None
        )

    def test_switch_user_payload_and_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        spec = base.switch_user("cennan")
        spec_with_home = base.switch_user("1000:1000", home="/home/app")
        assert _layer_payload(spec, "switch_user") == {"type": "switch_user", "user": "cennan"}
        assert _layer_payload(spec_with_home, "switch_user") == {
            "type": "switch_user",
            "user": "1000:1000",
            "home": "/home/app",
        }
        assert base.content_hash(client=None) != spec.content_hash(client=None)
        assert base.switch_user("1000:1000").content_hash(
            client=None
        ) != spec_with_home.content_hash(client=None)

    def test_uvx_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uvx_install("ruff", "mypy")
        assert _layer_payload(spec, "uvx_install") == {
            "type": "uvx_install",
            "packages": ["mypy", "ruff"],
        }

    def test_copy_from_image_payload_and_chown_omission(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.copy_from_image("ghcr.io/astral-sh/uv:0.13.7", "/uv", "/bin/")
        with_chown = base.copy_from_image(
            "ghcr.io/astral-sh/uv:0.13.7", ["/uv", "/uvx"], "/bin/", chown="0:0"
        )
        assert _layer_payload(plain, "copy_from_image") == {
            "type": "copy_from_image",
            "image": "ghcr.io/astral-sh/uv:0.13.7",
            "src": "/uv",
            "dest": "/bin/",
        }
        assert _layer_payload(with_chown, "copy_from_image") == {
            "type": "copy_from_image",
            "image": "ghcr.io/astral-sh/uv:0.13.7",
            "src": ["/uv", "/uvx"],
            "dest": "/bin/",
            "chown": "0:0",
        }
        assert plain.content_hash(client=None) != with_chown.content_hash(client=None)

    def test_copy_chown_and_multi_source_payload(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.copy("a.py", "/app/", content_hash="sha256:1")
        with_chown = base.copy(["a.py", "b.py"], "/app/", content_hash="sha256:1", chown="app:app")
        plain_payload = _layer_payload(plain, "copy")
        assert "chown" not in plain_payload
        assert plain_payload["src"] == "a.py"
        chown_payload = _layer_payload(with_chown, "copy")
        assert chown_payload["chown"] == "app:app"
        assert chown_payload["src"] == ["a.py", "b.py"]

    def test_copy_from_stage_chown_omitted_when_none(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        plain = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage, "/dist", "/srv"
        )
        chowned = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage, ["/dist", "/assets"], "/srv/", chown="1000:1000"
        )
        plain_payload = _layer_payload(plain, "copy_from_stage")
        assert plain_payload == {
            "type": "copy_from_stage",
            "stage_name": "builder",
            "src": "/dist",
            "dest": "/srv",
        }
        chowned_payload = _layer_payload(chowned, "copy_from_stage")
        assert chowned_payload == {
            "type": "copy_from_stage",
            "stage_name": "builder",
            "src": ["/dist", "/assets"],
            "dest": "/srv/",
            "chown": "1000:1000",
        }

    def test_env_expand_flag_in_payload(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.env({"APP_ENV": "prod"})
        literal_dollar = base.env({"PATH": "/opt/bin:$PATH"})
        expanded = base.env({"PATH": "/opt/bin:$PATH"}, expand=True)
        assert _layer_payload(plain, "env") == {
            "type": "env",
            "vars": {"APP_ENV": "prod"},
        }
        assert _layer_payload(literal_dollar, "env") == {
            "type": "env",
            "vars": {"PATH": "/opt/bin:$PATH"},
            "expand": False,
        }
        assert _layer_payload(expanded, "env") == {
            "type": "env",
            "vars": {"PATH": "/opt/bin:$PATH"},
            "expand": True,
        }
        assert literal_dollar.content_hash(client=None) != expanded.content_hash(client=None)

    def test_healthcheck_payload_and_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        disabled = base.healthcheck(None)
        assert _layer_payload(disabled, "healthcheck") == {
            "type": "healthcheck",
            "cmd": None,
        }

        shell = base.healthcheck("curl -f http://localhost/ || exit 1")
        assert _layer_payload(shell, "healthcheck") == {
            "type": "healthcheck",
            "cmd": "curl -f http://localhost/ || exit 1",
        }

        full = base.healthcheck(
            ["curl", "-f", "http://localhost/health"],
            interval="30s",
            timeout="5s",
            start_period="10s",
            start_interval="2s",
            retries=3,
        )
        assert _layer_payload(full, "healthcheck") == {
            "type": "healthcheck",
            "cmd": ["curl", "-f", "http://localhost/health"],
            "interval": "30s",
            "timeout": "5s",
            "start_period": "10s",
            "start_interval": "2s",
            "retries": 3,
        }

        assert base.content_hash(client=None) != disabled.content_hash(client=None)
        assert disabled.content_hash(client=None) != shell.content_hash(client=None)
        assert shell.content_hash(client=None) != full.content_hash(client=None)
        assert full.content_hash(client=None) != base.healthcheck(
            ["curl", "-f", "http://localhost/health"],
            interval="60s",
            timeout="5s",
            start_period="10s",
            start_interval="2s",
            retries=3,
        ).content_hash(client=None)

    def test_copy_ignore_payload_omits_when_empty_and_includes_when_set(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.copy("app", "/app", content_hash="sha256:1")
        with_ignore = base.copy(
            "app",
            "/app",
            content_hash="sha256:1",
            ignore=["node_modules", "*.pyc", "*.pyc"],
        )

        plain_payload = _layer_payload(plain, "copy")
        assert "ignore" not in plain_payload

        ignore_payload = _layer_payload(with_ignore, "copy")
        assert ignore_payload["ignore"] == ["*.pyc", "node_modules"]
        assert plain.content_hash(client=None) != with_ignore.content_hash(client=None)

    def test_copy_negation_ignore_payload_preserves_order_and_duplicates(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        with_negation = base.copy(
            "app",
            "/app",
            content_hash="sha256:1",
            ignore=["*", "!app/", "*.pyc", "!app/"],
        )

        payload = _layer_payload(with_negation, "copy")
        assert payload["ignore"] == ["*", "!app/", "*.pyc", "!app/"]


class TestLayerAffectsHash:
    def test_run_commands_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.run_commands("echo hi").content_hash(
            client=None
        )

    def test_expose_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.expose(8000).content_hash(client=None)

    def test_cmd_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.cmd(["vllm"]).content_hash(client=None)

    def test_volume_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.volume("/data").content_hash(client=None)

    def test_copy_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.copy("./src", "/dest").content_hash(
            client=None
        )

    def test_brew_install_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.brew_install("jq").content_hash(client=None)

    def test_nvm_install_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.nvm_install("20").content_hash(client=None)

    def test_npm_install_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.npm_install("typescript").content_hash(
            client=None
        )

    def test_dnf_install_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.dnf_install("git").content_hash(client=None)

    def test_brew_different_packages_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq")
        b = ImageSpec.from_registry("base", pin_digest=False).brew_install("yq")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_npm_reordered_same_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).npm_install("typescript", "prettier")
        b = ImageSpec.from_registry("base", pin_digest=False).npm_install("prettier", "typescript")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_dnf_reordered_same_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).dnf_install("git", "curl")
        b = ImageSpec.from_registry("base", pin_digest=False).dnf_install("curl", "git")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_brew_vs_apt_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq")
        b = ImageSpec.from_registry("base", pin_digest=False).apt_install("jq")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_dnf_vs_apt_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).dnf_install("jq")
        b = ImageSpec.from_registry("base", pin_digest=False).apt_install("jq")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_npm_vs_pip_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).npm_install("jq")
        b = ImageSpec.from_registry("base", pin_digest=False).pip_install("jq")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_stopsignal_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.stopsignal("SIGQUIT").content_hash(
            client=None
        )

    def test_equivalent_stopsignal_spellings_share_one_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).stopsignal("term")
        b = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGTERM")
        c = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SigTerm")
        assert (
            a.content_hash(client=None)
            == b.content_hash(client=None)
            == c.content_hash(client=None)
        )

    def test_numeric_and_named_signals_do_not_share_a_hash(self) -> None:
        named = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGTERM")
        numbered = ImageSpec.from_registry("base", pin_digest=False).stopsignal(15)
        assert named.content_hash(client=None) != numbered.content_hash(client=None)

    def test_different_stopsignals_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGTERM")
        b = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGQUIT")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_shell_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.shell(["/bin/bash", "-c"]).content_hash(
            client=None
        )

    def test_different_shell_argv_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).shell(["/bin/bash", "-c"])
        b = ImageSpec.from_registry("base", pin_digest=False).shell(["/bin/bash", "-ec"])
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_run_script_affects_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        assert base.content_hash(client=None) != base.run_script("echo hi").content_hash(
            client=None
        )

    def test_run_script_trailing_newline_does_not_change_the_hash(self) -> None:
        without_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi")
        with_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi\n")

        assert without_newline.content_hash(client=None) == with_newline.content_hash(client=None)

    def test_run_script_body_shell_and_mounts_change_the_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi\n")
        other_body = ImageSpec.from_registry("base", pin_digest=False).run_script("echo ho\n")
        explicit_shell = ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
            "base", pin_digest=False
        ).run_script("echo hi\n", shell="bash")
        mounted = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "echo hi\n", mounts=[CacheMount("/var/cache/app")]
        )

        hashes = {
            spec.content_hash(client=None) for spec in (base, other_body, explicit_shell, mounted)
        }
        assert len(hashes) == 4

    def test_run_script_mount_order_is_semantic(self) -> None:
        cache = CacheMount("/var/cache/app")
        secret = SecretMount("build_token")
        base = ImageSpec.from_registry("base", pin_digest=False)

        cache_first = base.run_script("make\n", mounts=[cache, secret])
        secret_first = base.run_script("make\n", mounts=[secret, cache])

        assert cache_first.content_hash(client=None) != secret_first.content_hash(client=None)


class TestStopsignalLayer:
    def test_payload_records_the_canonical_signal(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).stopsignal("quit")
        assert _layer_payload(spec, "stopsignal") == {"type": "stopsignal", "signal": "SIGQUIT"}

    def test_numeric_signal_stays_numeric(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).stopsignal(9)
        assert _layer_payload(spec, "stopsignal") == {"type": "stopsignal", "signal": "9"}

    def test_direct_construction_canonicalizes(self) -> None:
        assert Stopsignal("term").signal == "SIGTERM"
        assert Stopsignal(9).signal == "9"  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_an_unknown_signal_name(self) -> None:
        with pytest.raises(ValueError, match="stopsignal"):
            Stopsignal("SIGNOPE")


class TestShellLayer:
    def test_payload_records_the_command_array_in_caller_order(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).shell(
            ["/bin/bash", "-euo", "pipefail", "-c"]
        )
        assert _layer_payload(spec, "shell") == {
            "type": "shell",
            "commands": ["/bin/bash", "-euo", "pipefail", "-c"],
        }

    def test_direct_construction_stores_a_tuple(self) -> None:
        assert Shell(["/bin/sh", "-c"]).commands == (  # type: ignore[arg-type]  # runtime type boundary
            "/bin/sh",
            "-c",
        )

    def test_rejects_a_bare_string(self) -> None:
        with pytest.raises(TypeError, match="sequence of str"):
            Shell("/bin/sh")  # type: ignore[arg-type]  # runtime type boundary


class TestRunScriptLayer:
    def test_direct_construction_canonicalizes_the_script_and_shell(self) -> None:
        layer = RunScript(  # noqa: S604  # interpreter argv, not a subprocess shell
            "echo hi",
            shell="python3",  # type: ignore[arg-type]  # runtime type boundary
        )

        assert layer.script == "echo hi\n"
        assert layer.shell == ("python3",)
        assert layer.mounts == ()

    @pytest.mark.parametrize(
        "script",
        [
            pytest.param("", id="empty"),
            pytest.param(" \n\t", id="blank"),
            pytest.param("echo hi\r\n", id="carriage-return"),
        ],
    )
    def test_rejects_a_script_the_heredoc_cannot_carry(self, script: str) -> None:
        with pytest.raises(ValueError, match="run_script script"):
            RunScript(script)

    @pytest.mark.parametrize(
        "mounts",
        [
            pytest.param([CacheMount("/var/cache/app")], id="list"),
            pytest.param(("not-a-mount",), id="not-a-mount"),
        ],
    )
    def test_rejects_mount_containers_the_run_layer_does_not_accept(self, mounts: object) -> None:
        with pytest.raises(TypeError, match=r"run_script mounts"):
            RunScript("echo hi", mounts=mounts)  # type: ignore[arg-type]  # runtime type boundary


_UV_SYNC_INSTALL_SCOPE_FLAGS = [
    pytest.param({"no_install_workspace": True}, id="no-install-workspace"),
    pytest.param({"no_install_project": True}, id="no-install-project"),
]


class TestUvSyncLayer:
    def test_locked_defaults_to_the_lockfile_check(self) -> None:
        assert UvSync().locked is True

    def test_frozen_implies_the_lockfile_is_not_checked(self) -> None:
        layer = UvSync(frozen=True)

        assert layer.frozen is True
        assert layer.locked is False

    def test_frozen_accepts_an_explicit_unlocked_state(self) -> None:
        assert UvSync(frozen=True, locked=False) == UvSync(frozen=True)

    def test_locked_false_keeps_the_lockfile_editable(self) -> None:
        assert UvSync(locked=False).locked is False

    def test_options_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            UvSync(True)  # type: ignore[misc]  # keyword-only contract

    def test_no_cache_defaults_to_reusing_the_uv_cache(self) -> None:
        assert UvSync().no_cache is False

    def test_no_cache_is_recorded_on_the_layer(self) -> None:
        assert UvSync(no_cache=True).no_cache is True

    def test_group_and_extra_canonicalize_order_and_duplicates(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            group=("test", "dev", "test"),
            only_group=[],
            no_group="docs",
            extra=["Uv", "cli", "Uv"],
        )

        assert spec.layers == (
            UvSync(group=("dev", "test"), no_group=("docs",), extra=("Uv", "cli")),
        )

    def test_workspace_selection_defaults_to_no_selection(self) -> None:
        layer = UvSync()

        assert layer.package == ()
        assert layer.all_packages is False

    def test_workspace_packages_canonicalize_order_and_duplicates(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            package=("member-b", "member-a", "member-b")
        )

        assert spec.layers == (UvSync(package=("member-a", "member-b")),)

    def test_workspace_package_spellings_are_not_pep_503_folded(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            package=["member.a", "Member_A", "member-a", "Member_A"]
        )

        layer = spec.layers[0]
        assert isinstance(layer, UvSync)
        assert layer.package == ("Member_A", "member-a", "member.a")

    @pytest.mark.parametrize("package", [(), None, []], ids=["tuple", "none", "list"])
    def test_an_empty_package_selection_combines_with_all_packages(
        self, package: tuple[str, ...] | list[str] | None
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            package=package, all_packages=True
        )

        assert spec.layers == (UvSync(all_packages=True),)

    def test_the_layer_accepts_an_empty_package_with_all_packages(self) -> None:
        assert UvSync(package=(), all_packages=True) == UvSync(all_packages=True)

    @pytest.mark.parametrize("scope", _UV_SYNC_INSTALL_SCOPE_FLAGS)
    def test_selected_packages_combine_with_the_install_scope_flags(
        self, scope: dict[str, Any]
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            **scope, package="member-a"
        )

        assert spec.layers == (UvSync(**scope, package=("member-a",)),)

    @pytest.mark.parametrize("scope", _UV_SYNC_INSTALL_SCOPE_FLAGS)
    def test_all_packages_combines_with_the_install_scope_flags(
        self, scope: dict[str, Any]
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(**scope, all_packages=True)

        assert spec.layers == (UvSync(**scope, all_packages=True),)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param(
                {"locked": True, "frozen": True},
                r"locked=True, frozen=True.*uv conflict",
                id="locked-and-frozen",
            ),
            pytest.param(
                {"group": "dev", "only_group": "docs"},
                r"group=.*only_group=.*uv conflict",
                id="group-and-only-group",
            ),
            pytest.param(
                {"extra": "test", "all_extras": True},
                r"extra=.*all_extras=True.*uv conflict",
                id="extra-and-all-extras",
            ),
            pytest.param(
                {"package": ("member-a",), "all_packages": True},
                r"package=.*all_packages=True.*uv conflict",
                id="package-and-all-packages",
            ),
        ],
    )
    def test_rejects_the_uv_flag_conflicts(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(SpecValidationError, match=match):
            UvSync(**kwargs)

    @pytest.mark.parametrize(
        "field",
        [
            "frozen",
            "no_dev",
            "no_install_project",
            "no_install_workspace",
            "no_editable",
            "no_cache",
            "compile_bytecode",
            "active",
            "all_extras",
            "all_packages",
        ],
    )
    def test_rejects_a_non_bool_flag(self, field: str) -> None:
        invalid: dict[str, Any] = {field: 1}

        with pytest.raises(SpecValidationError, match=f"uv_sync {field} must be a bool"):
            UvSync(**invalid)

    def test_rejects_a_non_bool_locked_flag(self) -> None:
        with pytest.raises(SpecValidationError, match="uv_sync locked must be a bool"):
            UvSync(locked="yes")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("option", "value"),
        [
            pytest.param("group", "dev group", id="group-space"),
            pytest.param("only_group", "dev;rm", id="only-group-semicolon"),
            pytest.param("no_group", "-dev", id="no-group-leading-dash"),
            pytest.param("extra", "cli[all]", id="extra-bracket"),
            pytest.param("package", "member a", id="package-space"),
        ],
    )
    def test_rejects_an_invalid_python_name(self, option: str, value: str) -> None:
        invalid: dict[str, Any] = {option: value}

        with pytest.raises(SpecValidationError, match=f"Invalid uv_sync {option}"):
            UvSync(**invalid)

    @pytest.mark.parametrize("option", ["group", "only_group", "no_group", "extra", "package"])
    def test_rejects_a_bare_bytes_selection(self, option: str) -> None:
        invalid: dict[str, Any] = {option: b"dev"}

        with pytest.raises(TypeError, match=f"uv_sync {option} must be a str or a sequence"):
            UvSync(**invalid)

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            pytest.param({"package": "bad name"}, "Invalid uv_sync package", id="name"),
            pytest.param({"all_packages": 1}, "uv_sync all_packages must be a bool", id="bool"),
            pytest.param(
                {"package": "member-a", "all_packages": True},
                "uv conflict",
                id="conflict",
            ),
        ],
    )
    def test_workspace_selection_validation_precedes_host_bind_hashing(
        self, tmp_path: Path, options: dict[str, Any], match: str
    ) -> None:
        mount = BindMount("/app/uv.lock", source=str(tmp_path / "missing.lock"))

        with pytest.raises(SpecValidationError, match=match):
            ImageSpec.from_registry("base", pin_digest=False).uv_sync(mounts=[mount], **options)

    def test_rejects_mounts_the_run_layer_does_not_accept(self) -> None:
        with pytest.raises(TypeError, match="uv_sync mounts"):
            UvSync(mounts=("not-a-mount",))  # type: ignore[arg-type]  # runtime type boundary

    def test_direct_construction_matches_the_fluent_method(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            frozen=True, no_dev=True, group=("test", "dev"), extra="cli"
        )
        direct = UvSync(frozen=True, no_dev=True, group=("test", "dev"), extra=("cli",))

        assert spec.layers == (direct,)

    def test_payload_records_only_the_options_that_change_the_command(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            frozen=True,
            no_install_workspace=True,
            group=("test", "dev"),
            extra=("cli",),
        )

        assert _layer_payload(spec, "uv_sync") == {
            "type": "uv_sync",
            "frozen": True,
            "no_install_workspace": True,
            "group": ["dev", "test"],
            "extra": ["cli"],
        }

    def test_payload_records_an_editable_lockfile(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(locked=False)

        assert _layer_payload(spec, "uv_sync") == {"type": "uv_sync", "locked": False}

    def test_payload_records_an_uncached_sync(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(no_cache=True)

        assert _layer_payload(spec, "uv_sync") == {"type": "uv_sync", "no_cache": True}

    def test_direct_construction_matches_the_fluent_uncached_sync(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync(no_cache=True)

        assert spec.layers == (UvSync(no_cache=True),)

    def test_payload_omits_defaults(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync()

        assert _layer_payload(spec, "uv_sync") == {"type": "uv_sync"}

    def test_payload_records_the_workspace_selection(self) -> None:
        selected = ImageSpec.from_registry("base", pin_digest=False).uv_sync(
            package=("member-b", "member-a"), all_packages=False
        )
        every = ImageSpec.from_registry("base", pin_digest=False).uv_sync(all_packages=True)

        assert _layer_payload(selected, "uv_sync") == {
            "type": "uv_sync",
            "package": ["member-a", "member-b"],
        }
        assert _layer_payload(every, "uv_sync") == {"type": "uv_sync", "all_packages": True}


class TestPnpmSetupLayer:
    def test_defaults_to_the_latest_release(self) -> None:
        assert PnpmSetup().pnpm_version is None

    def test_direct_construction_matches_the_fluent_method(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup("9.12.3")

        assert spec.layers == (PnpmSetup("9.12.3"),)

    def test_rejects_a_floating_release_pin(self) -> None:
        with pytest.raises(SpecValidationError, match="pnpm_setup pnpm_version"):
            PnpmSetup("latest")

    def test_takes_no_mounts(self) -> None:
        with pytest.raises(TypeError):
            PnpmSetup(mounts=())  # type: ignore[call-arg]  # the layer carries no mounts

    def test_payload_omits_the_default_release(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup()

        assert _layer_payload(spec, "pnpm_setup") == {"type": "pnpm_setup"}

    def test_payload_records_the_pinned_release(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup("9.12.3")

        assert _layer_payload(spec, "pnpm_setup") == {
            "type": "pnpm_setup",
            "pnpm_version": "9.12.3",
        }

    def test_derives_the_release_from_a_container_manifest(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup(
            package_json="/app/package.json"
        )

        assert spec.layers == (PnpmSetup(package_json="/app/package.json"),)
        assert _layer_payload(spec, "pnpm_setup") == {
            "type": "pnpm_setup",
            "package_json": "/app/package.json",
        }

    @pytest.mark.parametrize(
        ("spelling", "expected"),
        [
            pytest.param("/app/package.json", "/app/package.json", id="absolute"),
            pytest.param("//app/./package.json", "/app/package.json", id="normalized"),
            pytest.param("package.json", "package.json", id="workdir-relative"),
            pytest.param("./package.json", "package.json", id="dot-relative"),
        ],
    )
    def test_normalizes_the_manifest_path_at_construction(
        self, spelling: str, expected: str
    ) -> None:
        assert PnpmSetup(package_json=spelling).package_json == expected

    @pytest.mark.parametrize(
        "spelling",
        [
            pytest.param("/app/", id="trailing-slash"),
            pytest.param("/app/.", id="trailing-dot-segment"),
            pytest.param("../package.json", id="parent-escape"),
            pytest.param(".", id="current-directory"),
        ],
    )
    def test_rejects_a_manifest_path_that_names_no_file(self, spelling: str) -> None:
        with pytest.raises(SpecValidationError, match="pnpm_setup package_json"):
            PnpmSetup(package_json=spelling)

    def test_rejects_combining_a_release_pin_with_a_manifest(self) -> None:
        with pytest.raises(SpecValidationError, match="either pnpm_version or package_json"):
            PnpmSetup("9.12.3", package_json="/app/package.json")


class TestPnpmInstallLockfileLayer:
    def test_defaults_to_a_frozen_lockfile_without_extra_options(self) -> None:
        layer = PnpmInstallLockfile()

        assert layer.frozen_lockfile is True
        assert layer.prod is False
        assert layer.offline is False
        assert layer.ignore_scripts is False
        assert layer.store_dir is None
        assert layer.mounts == ()

    def test_options_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            PnpmInstallLockfile(False)  # type: ignore[misc]  # keyword-only contract

    def test_direct_construction_matches_the_fluent_method(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            frozen_lockfile=False, prod=True, store_dir="/pnpm/store"
        )

        assert spec.layers == (
            PnpmInstallLockfile(frozen_lockfile=False, prod=True, store_dir="/pnpm/store"),
        )

    def test_canonicalizes_a_store_dir_spelling(self) -> None:
        layer = PnpmInstallLockfile(store_dir="//pnpm/./store/")

        assert layer.store_dir == "/pnpm/store"

    @pytest.mark.parametrize(
        "store_dir",
        [
            pytest.param("", id="empty"),
            pytest.param("pnpm/store", id="relative"),
            pytest.param("/", id="root"),
            pytest.param("/pnpm/../store", id="parent-segment"),
            pytest.param(42, id="not-a-string"),
        ],
    )
    def test_rejects_an_invalid_store_dir(self, store_dir: object) -> None:
        with pytest.raises(SpecValidationError, match="pnpm_install_lockfile store_dir"):
            PnpmInstallLockfile(store_dir=store_dir)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("field", ["frozen_lockfile", "prod", "offline", "ignore_scripts"])
    def test_rejects_a_non_bool_flag(self, field: str) -> None:
        invalid: dict[str, Any] = {field: 1}

        with pytest.raises(
            SpecValidationError, match=f"pnpm_install_lockfile {field} must be a bool"
        ):
            PnpmInstallLockfile(**invalid)

    def test_rejects_mounts_the_run_layer_does_not_accept(self) -> None:
        with pytest.raises(TypeError, match="pnpm_install_lockfile mounts"):
            PnpmInstallLockfile(mounts=("not-a-mount",))  # type: ignore[arg-type]  # runtime type boundary

    def test_payload_omits_defaults(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile()

        assert _layer_payload(spec, "pnpm_install_lockfile") == {"type": "pnpm_install_lockfile"}

    def test_payload_records_every_selected_option(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            frozen_lockfile=False, prod=True, offline=True, ignore_scripts=True
        )

        assert _layer_payload(spec, "pnpm_install_lockfile") == {
            "type": "pnpm_install_lockfile",
            "frozen_lockfile": False,
            "prod": True,
            "offline": True,
            "ignore_scripts": True,
        }

    def test_payload_records_mounts_in_caller_order(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            mounts=[CacheMount("/var/cache/build")]
        )

        assert _layer_payload(spec, "pnpm_install_lockfile")["mounts"] == [
            {"type": "cache", "target": "/var/cache/build", "sharing": "locked"}
        ]

    def test_payload_records_a_canonical_store_dir(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            store_dir="//pnpm/./store"
        )

        assert _layer_payload(spec, "pnpm_install_lockfile") == {
            "type": "pnpm_install_lockfile",
            "store_dir": "/pnpm/store",
        }


class TestLayerPayloadUnknown:
    def test_unknown_layer_type_fails_exhaustive_match(self) -> None:
        @dataclass(frozen=True)
        class Unknown(Layer):
            pass

        with pytest.raises(AssertionError, match="unreachable"):
            layer_payload(Unknown())  # type: ignore[arg-type]  # testing runtime exhaustiveness guard


class TestAddPythonUvPinning:
    """Payload, eager validation, and direct-construction behaviour of uv pins."""

    def test_custom_uv_version_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0"
        )
        assert _layer_payload(spec, "add_python") == {
            "type": "add_python",
            "version": "3.12",
            "uv_version": "0.14.0",
        }

    @pytest.mark.parametrize(
        ("uv_digest", "expected"),
        [
            pytest.param("AB" * 32, "sha256:" + "ab" * 32, id="bare-hex"),
            pytest.param("sha256:" + "CD" * 32, "sha256:" + "cd" * 32, id="prefixed-hex"),
        ],
    )
    def test_explicit_uv_digest_payload_is_normalized(self, uv_digest: str, expected: str) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0", uv_digest=uv_digest
        )
        payload = _layer_payload(spec, "add_python")

        assert payload == {
            "type": "add_python",
            "version": "3.12",
            "uv_version": "0.14.0",
            "uv_digest": expected,
        }

    def test_explicit_uv_digest_changes_hash_and_tag(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0"
        )
        pinned = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0", uv_digest="a" * 64
        )

        assert base.content_hash(client=None) != pinned.content_hash(client=None)
        assert base.tag("warden/test", client=None) != pinned.tag("warden/test", client=None)

    @pytest.mark.parametrize(
        ("uv_version", "uv_digest", "match"),
        [
            pytest.param("latest", None, "Invalid add_python uv_version", id="floating-tag"),
            pytest.param("v0.14.0", None, "Invalid add_python uv_version", id="v-prefix"),
            pytest.param("0.14", None, "Invalid add_python uv_version", id="partial-version"),
            pytest.param("0.14.0\n", None, "Invalid add_python uv_version", id="trailing-newline"),
            pytest.param("0.14.0 ", None, "Invalid add_python uv_version", id="trailing-space"),
            pytest.param(
                "0.14.0; touch /pwned", None, "Invalid add_python uv_version", id="metacharacters"
            ),
            pytest.param("0.14.0", "0" * 63, "Invalid add_python uv_digest", id="short-digest"),
            pytest.param("0.14.0", "0" * 65, "Invalid add_python uv_digest", id="long-digest"),
            pytest.param(
                "0.14.0", "SHA256:" + "0" * 64, "Invalid add_python uv_digest", id="upper-prefix"
            ),
            pytest.param(
                "0.14.0", "0" * 64 + "\n", "Invalid add_python uv_digest", id="digest-newline"
            ),
        ],
    )
    def test_invalid_uv_pins_are_rejected_eagerly(
        self, uv_version: str | None, uv_digest: str | None, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ImageSpec.from_registry("base", pin_digest=False).add_python(
                "3.12", uv_version=uv_version, uv_digest=uv_digest
            )

    def test_uv_digest_without_uv_version_is_rejected_eagerly(self) -> None:
        with pytest.raises(ValueError, match="requires an explicit uv_version"):
            ImageSpec.from_registry("base", pin_digest=False).add_python("3.12", uv_digest="a" * 64)

    @pytest.mark.parametrize(
        ("uv_version", "uv_digest", "field"),
        [
            pytest.param(14, None, "uv_version", id="integer-version"),
            pytest.param("0.14.0", 64, "uv_digest", id="integer-digest"),
        ],
    )
    def test_non_string_uv_pins_are_rejected_eagerly(
        self, uv_version: object, uv_digest: object, field: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"add_python {field} must be a str"):
            ImageSpec.from_registry("base", pin_digest=False).add_python(
                "3.12",
                uv_version=uv_version,  # type: ignore[arg-type]  # runtime type boundary
                uv_digest=uv_digest,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_direct_add_python_layer_rejects_invalid_uv_version_eagerly(self) -> None:
        with pytest.raises(ValueError, match="Invalid add_python uv_version"):
            AddPython("3.12", uv_version="latest")

    def test_direct_add_python_layer_rejects_digest_without_version_eagerly(self) -> None:
        with pytest.raises(ValueError, match="requires an explicit uv_version"):
            AddPython("3.12", uv_digest="a" * 64)

    def test_direct_add_python_layer_normalizes_digest_eagerly(self) -> None:
        layer = AddPython("3.12", uv_version="0.14.0", uv_digest="AB" * 32)
        assert layer.uv_digest == f"sha256:{'ab' * 32}"
        spec = ImageSpec(base="base", pin_digest=False, layers=(layer,))
        dockerfile = spec.to_dockerfile()

        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:{'ab' * 32} /uv /uvx /bin/"
            in dockerfile
        )


class TestPackageInstallLayerValidation:
    """Construction-time validation shared by all 16 package-install layers."""

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PACKAGE_INSTALL_LAYERS, ids=_PACKAGE_INSTALL_IDS
    )
    def test_accepts_a_valid_package_tuple(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        layer = layer_cls(("git", "curl"))

        assert layer.packages == ("git", "curl")  # type: ignore[attr-defined]  # Layer-typed factory result

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PACKAGE_INSTALL_LAYERS, ids=_PACKAGE_INSTALL_IDS
    )
    def test_rejects_a_non_tuple_package_container(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        with pytest.raises(TypeError, match=rf"{label} packages must be a tuple"):
            layer_cls(["git"])  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PACKAGE_INSTALL_LAYERS, ids=_PACKAGE_INSTALL_IDS
    )
    def test_requires_at_least_one_package(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"{label} requires at least one package"):
            layer_cls(())

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _SHELL_PACKAGE_INSTALL_LAYERS, ids=_SHELL_PACKAGE_INSTALL_IDS
    )
    @pytest.mark.parametrize(
        ("package", "match"),
        [
            pytest.param("git; rm -rf /", "Invalid package name", id="shell-metacharacters"),
            pytest.param(123, "package name must be a str", id="non-str"),
        ],
    )
    def test_rejects_an_invalid_package(
        self, layer_cls: Callable[..., Layer], label: str, package: object, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            layer_cls((package,))  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _SHELL_PACKAGE_INSTALL_LAYERS, ids=_SHELL_PACKAGE_INSTALL_IDS
    )
    def test_rejects_a_credentialed_package_url_without_echoing_it(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        with pytest.raises(ValueError, match="a URL may not embed credentials") as exc_info:
            layer_cls(("https://deploy:s3cr3t-token@example.test/pkg.deb",))

        message = str(exc_info.value)
        assert "deploy" not in message
        assert "s3cr3t-token" not in message


class TestPythonPackageInstall:
    """Construction-time contract of the pip-family layers."""

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    @pytest.mark.parametrize(
        "requirement",
        [
            pytest.param("httpx>=0.27.0", id="specifier"),
            pytest.param("/app/wheels/pkg-1.0-py3-none-any.whl[extra]", id="local-wheel-extras"),
            pytest.param("./app", id="relative-directory"),
            pytest.param(".[dev]", id="current-directory-extras"),
            pytest.param('pkg; python_version < "3.13"', id="environment-marker"),
            pytest.param("pkg @ https://example.test/pkg.whl#sha256=abc", id="direct-url"),
            pytest.param("git+ssh://git@example.test/repo@v1#subdirectory=lib", id="vcs-ssh"),
        ],
    )
    def test_accepts_python_requirements(
        self, layer_cls: Callable[..., Layer], label: str, requirement: str
    ) -> None:
        layer = layer_cls((requirement,))

        assert layer.packages == (requirement,)  # type: ignore[attr-defined]  # Layer-typed factory result

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    @pytest.mark.parametrize(
        ("requirement", "match"),
        [
            pytest.param("-r requirements.txt", "cannot start with '-'", id="flag-injection"),
            pytest.param("httpx\n", "leading or trailing whitespace", id="trailing-newline"),
            pytest.param(" httpx", "leading or trailing whitespace", id="leading-space"),
            pytest.param("", "empty or whitespace-only", id="empty"),
            pytest.param("pkg\x00", "control characters", id="nul"),
            pytest.param(123, "must be a str", id="non-str"),
        ],
    )
    def test_rejects_unsafe_requirements(
        self, layer_cls: Callable[..., Layer], label: str, requirement: object, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            layer_cls((requirement,))  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    def test_carries_index_and_install_options_verbatim(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        layer = layer_cls(
            ("httpx",),
            index_url="https://pypi.internal/simple",
            extra_index_url=("https://b/simple", "https://a/simple", "https://a/simple"),
            find_links=("/app/wheels", "wheels"),
            no_deps=True,
            no_build_isolation=True,
            pre=True,
        )

        assert layer.index_url == "https://pypi.internal/simple"  # type: ignore[attr-defined]  # Layer-typed factory result
        assert layer.extra_index_url == (  # type: ignore[attr-defined]  # Layer-typed factory result
            "https://b/simple",
            "https://a/simple",
            "https://a/simple",
        )
        assert layer.find_links == ("/app/wheels", "wheels")  # type: ignore[attr-defined]  # Layer-typed factory result
        assert layer.no_deps is True  # type: ignore[attr-defined]  # Layer-typed factory result
        assert layer.no_build_isolation is True  # type: ignore[attr-defined]  # Layer-typed factory result
        assert layer.pre is True  # type: ignore[attr-defined]  # Layer-typed factory result

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    def test_rejects_non_tuple_option_containers(
        self, layer_cls: Callable[..., Layer], label: str
    ) -> None:
        with pytest.raises(TypeError, match=rf"{label} extra_index_url must be a tuple"):
            layer_cls(("httpx",), extra_index_url=["https://a/simple"])  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(TypeError, match=rf"{label} find_links must be a tuple"):
            layer_cls(("httpx",), find_links=["/app/wheels"])  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    @pytest.mark.parametrize("flag", ["no_deps", "no_build_isolation", "pre"])
    def test_rejects_non_bool_install_flags(
        self, layer_cls: Callable[..., Layer], label: str, flag: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"{label} {flag} must be a bool"):
            layer_cls(("httpx",), **{flag: 1})

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    @pytest.mark.parametrize(
        ("kwargs", "field"),
        [
            pytest.param(
                {"packages": ("pkg @ https://user:pw@h/x.whl",)}, "package", id="packages"
            ),
            pytest.param(
                {"index_url": "https://user:pw@index/simple"}, "index_url", id="index-url"
            ),
            pytest.param(
                {"extra_index_url": ("https://user:pw@index/simple",)},
                "extra_index_url",
                id="extra-index-url",
            ),
            pytest.param(
                {"find_links": ("https://user:pw@index/simple",)}, "find_links", id="find-links"
            ),
        ],
    )
    def test_rejects_embedded_credentials_without_echoing_them(
        self,
        layer_cls: Callable[..., Layer],
        label: str,
        kwargs: dict[str, Any],
        field: str,
    ) -> None:
        options = {"packages": ("httpx",), **kwargs}

        with pytest.raises(ValueError, match=rf"{label} {field}") as exc_info:
            layer_cls(**options)

        message = str(exc_info.value)
        assert "user" not in message
        assert "pw" not in message
        assert "SecretMount" in message

    @pytest.mark.parametrize(
        ("layer_cls", "label"), _PYTHON_PACKAGE_INSTALL_LAYERS, ids=_PYTHON_PACKAGE_INSTALL_IDS
    )
    def test_payload_carries_option_order_and_flags(
        self, layer_cls: Callable[..., AnyLayer], label: str
    ) -> None:
        layer = layer_cls(
            ("httpx",),
            index_url="https://pypi.internal/simple",
            extra_index_url=("https://b/simple", "https://a/simple", "https://a/simple"),
            find_links=("/app/wheels", "wheels", "/app/wheels"),
            no_deps=True,
            no_build_isolation=True,
            pre=True,
        )

        assert layer_payload(layer) == {
            "type": label,
            "packages": ["httpx"],
            "index_url": "https://pypi.internal/simple",
            "extra_index_url": ["https://b/simple", "https://a/simple", "https://a/simple"],
            "find_links": ["/app/wheels", "wheels", "/app/wheels"],
            "no_deps": True,
            "no_build_isolation": True,
            "pre": True,
        }


_VERSION_PINNED_PACKAGE_MANAGER_LAYERS: list[tuple[type[Layer], str, str, str]] = [
    (PnpmInstall, "pnpm_install", "pnpm_version", "9.12.3"),
    (YarnInstall, "yarn_install", "yarn_version", "1.22.22"),
]
_VERSION_PINNED_PACKAGE_MANAGER_IDS = [
    label for _, label, _, _ in _VERSION_PINNED_PACKAGE_MANAGER_LAYERS
]


class TestPackageManagerVersionPin:
    """Exact SemVer pinning of the npm-bootstrapped JS package managers."""

    @pytest.mark.parametrize(
        ("layer_cls", "label", "version_field", "pin"),
        _VERSION_PINNED_PACKAGE_MANAGER_LAYERS,
        ids=_VERSION_PINNED_PACKAGE_MANAGER_IDS,
    )
    def test_payload_carries_the_pin_only_when_set(
        self, layer_cls: Callable[..., AnyLayer], label: str, version_field: str, pin: str
    ) -> None:
        unpinned = layer_cls(("cowsay",))
        pinned = layer_cls(("cowsay",), **{version_field: pin})

        assert getattr(unpinned, version_field) is None
        assert layer_payload(unpinned) == {"type": label, "packages": ["cowsay"]}
        assert getattr(pinned, version_field) == pin
        assert layer_payload(pinned) == {
            "type": label,
            "packages": ["cowsay"],
            version_field: pin,
        }

    @pytest.mark.parametrize(
        ("layer_cls", "label", "version_field", "pin"),
        _VERSION_PINNED_PACKAGE_MANAGER_LAYERS,
        ids=_VERSION_PINNED_PACKAGE_MANAGER_IDS,
    )
    @pytest.mark.parametrize(
        "version",
        [
            pytest.param("latest", id="dist-tag"),
            pytest.param("^9.12.0", id="caret-range"),
            pytest.param("9.12", id="partial-version"),
            pytest.param("v9.12.0", id="v-prefix"),
        ],
    )
    def test_rejects_a_floating_version(
        self,
        layer_cls: Callable[..., AnyLayer],
        label: str,
        version_field: str,
        pin: str,
        version: str,
    ) -> None:
        with pytest.raises(ValueError, match=rf"{label} {version_field}"):
            layer_cls(("cowsay",), **{version_field: version})

    @pytest.mark.parametrize(
        ("layer_cls", "label", "version_field", "pin"),
        _VERSION_PINNED_PACKAGE_MANAGER_LAYERS,
        ids=_VERSION_PINNED_PACKAGE_MANAGER_IDS,
    )
    def test_rejects_a_non_str_version(
        self, layer_cls: Callable[..., AnyLayer], label: str, version_field: str, pin: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"{label} {version_field} must be a str"):
            layer_cls(("cowsay",), **{version_field: 9})

    @pytest.mark.parametrize(
        "version",
        [
            pytest.param("0.27.5", id="pre-1.x"),
            pytest.param("2.4.3", id="yarn-2"),
            pytest.param("4.0.0", id="yarn-4"),
        ],
    )
    def test_yarn_install_rejects_non_classic_versions(self, version: str) -> None:
        with pytest.raises(ValueError, match=r"yarn_install yarn_version.*Yarn Classic 1\.x"):
            YarnInstall(("cowsay",), yarn_version=version)


class TestEnvLayerValidation:
    def test_rejects_non_mapping_vars(self) -> None:
        with pytest.raises(TypeError, match="env vars must be a mapping"):
            Env(["A"])  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_a_non_bool_expand_flag(self) -> None:
        with pytest.raises(ValueError, match="env expand must be a bool"):
            Env({"A": "1"}, expand=1)  # type: ignore[arg-type]  # runtime type boundary

    def test_allows_an_empty_mapping_and_freezes_it(self) -> None:
        source: dict[str, str] = {}
        layer = Env(source)
        source["A"] = "1"

        assert dict(layer.vars) == {}
        with pytest.raises(TypeError):
            cast(dict[str, str], layer.vars)["A"] = "1"

    def test_preserves_direct_constructor_key_order(self) -> None:
        layer = Env({"B": "2", "A": "1"})

        assert list(layer.vars) == ["B", "A"]

    def test_defaults_to_literal_dollar_expansion(self) -> None:
        payload = layer_payload(Env({"PATH": "$HOME/bin"}))

        assert payload == {"type": "env", "vars": {"PATH": "$HOME/bin"}, "expand": False}

    @pytest.mark.parametrize(
        "key", ["", "A B", "A=B", "A\nB"], ids=["empty", "space", "equals", "newline"]
    )
    def test_rejects_an_invalid_key(self, key: str) -> None:
        with pytest.raises(ValueError, match="env key"):
            Env({key: "value"})

    def test_rejects_a_non_str_value(self) -> None:
        with pytest.raises(ValueError, match="env value for 'PORT' must be a str"):
            Env({"PORT": 8080})  # type: ignore[dict-item]  # runtime type boundary

    def test_normalizes_lone_surrogates_in_values(self) -> None:
        layer = Env({"PASSWORD": "päss\udcff-token"})

        assert layer.vars["PASSWORD"] == "päss\ufffd-token"


class TestArgLayerValidation:
    def test_rejects_an_invalid_name(self) -> None:
        with pytest.raises(ValueError, match="Invalid arg name"):
            Arg("BAD NAME")

    def test_rejects_a_non_bool_expand_flag(self) -> None:
        with pytest.raises(ValueError, match="arg expand must be a bool"):
            Arg("TOKEN", expand="yes")  # type: ignore[arg-type]  # runtime type boundary

    def test_normalizes_lone_surrogates_in_the_default(self) -> None:
        layer = Arg("TOKEN", "päss\udcff")

        assert layer.default == "päss\ufffd"

    def test_defaults_to_literal_dollar_expansion(self) -> None:
        payload = layer_payload(Arg("PATH", "$HOME/bin"))

        assert payload == {
            "type": "arg",
            "name": "PATH",
            "default": "$HOME/bin",
            "expand": False,
        }


class TestRunCommandsLayerValidation:
    def test_rejects_a_non_tuple_command_container(self) -> None:
        with pytest.raises(TypeError, match="run_commands commands must be a tuple"):
            RunCommands(["echo hi"])  # type: ignore[arg-type]  # runtime type boundary

    def test_requires_at_least_one_command(self) -> None:
        with pytest.raises(ValueError, match="run_commands requires at least one command"):
            RunCommands(())

    def test_rejects_a_blank_command(self) -> None:
        with pytest.raises(ValueError, match="run_commands command 0 cannot be blank"):
            RunCommands(("   ",))

    def test_rejects_a_non_str_command(self) -> None:
        with pytest.raises(ValueError, match="run_commands command 1 must be a str"):
            RunCommands(("echo hi", 1))  # type: ignore[arg-type]  # runtime type boundary

    def test_normalizes_lone_surrogates(self) -> None:
        layer = RunCommands(("echo päss\udcff",))

        assert layer.commands == ("echo päss\ufffd",)

    def test_rejects_a_non_tuple_mount_container(self) -> None:
        with pytest.raises(TypeError, match="run_commands mounts must be a tuple"):
            RunCommands(("echo hi",), mounts=[CacheMount("/var/cache/app")])  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_a_mount_that_is_not_typed(self) -> None:
        with pytest.raises(TypeError, match=r"run_commands mounts\[0\] must be a CacheMount"):
            RunCommands(("echo hi",), mounts=("--mount=type=cache",))  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("--mount=type=cache,target=/var/cache/app make", id="mount-equals"),
            pytest.param("--mount make", id="bare-mount"),
            pytest.param("   --mount=type=bind,target=/src", id="leading-whitespace"),
            pytest.param(
                "--network=none --mount=type=cache,target=/var/cache/app make",
                id="after-another-run-option",
            ),
        ],
    )
    def test_rejects_raw_mount_options_in_the_run_option_prefix(self, command: str) -> None:
        with pytest.raises(
            SpecValidationError,
            match=(
                r"Pass mounts=\[CacheMount\(\.\.\.\), SecretMount\(\.\.\.\), "
                r"BindMount\(\.\.\.\)\]"
            ),
        ):
            RunCommands((command,))

    def test_accepts_commands_that_mention_mount_after_the_program_name(self) -> None:
        commands = (
            "echo --mount=foo",
            "mount --bind /a /b",
            "python -c \"print('--mount=type=bind')\"",
            "--network=none make",
            "--mountpoint=/src make",
        )

        assert RunCommands(commands).commands == commands

    def test_rejects_a_raw_mount_option_in_a_later_chained_command(self) -> None:
        with pytest.raises(SpecValidationError, match="run_commands command 1"):
            RunCommands(("echo ok", "--mount=type=cache,target=/var/cache/app make"))

    def test_fluent_run_commands_applies_the_same_guard(self) -> None:
        with pytest.raises(SpecValidationError, match="raw Dockerfile flag"):
            ImageSpec.from_registry("base", pin_digest=False).run_commands(
                "--mount=type=bind,source=.,target=/src", "make"
            )

    def test_run_script_bodies_are_never_guarded_for_raw_mount_options(self) -> None:
        script = "--mount=type=bind,target=/src cat /src/app.py\n"

        assert RunScript(script).script == script
        ImageSpec.from_registry("base", pin_digest=False).run_script(script)


class TestRunMountValidation:
    def test_cache_mount_normalizes_its_target(self) -> None:
        assert CacheMount("/var//cache/./app").target == "/var/cache/app"

    def test_mount_options_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            CacheMount("/var/cache/app", "shared")  # type: ignore[misc]  # keyword-only contract
        with pytest.raises(TypeError):
            SecretMount("build_token", "/run/secrets/token")  # type: ignore[misc]  # keyword-only contract

    def test_rejects_an_unknown_cache_sharing_mode(self) -> None:
        with pytest.raises(ValueError, match="cache mount sharing must be one of"):
            CacheMount("/var/cache/app", sharing="global")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"target": "/"}, "Must name a directory below", id="root-target"),
            pytest.param({"id": "/"}, "not only '/'", id="lone-slash-id"),
            pytest.param({"uid": True}, "cache mount uid must be an int", id="bool-uid"),
            pytest.param({"gid": -1}, "cache mount gid must be >= 0", id="negative-gid"),
            pytest.param(
                {"uid": MAX_UID_GID + 1}, "cache mount uid must be <=", id="uid-above-maximum"
            ),
            pytest.param({"mode": "75"}, "Invalid cache mount mode", id="truncated-mode"),
        ],
    )
    def test_cache_mount_rejects_invalid_fields(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            CacheMount(**{"target": "/var/cache/app", **kwargs})

    def test_cache_mount_allows_one_sided_ownership(self) -> None:
        mount = CacheMount("/var/cache/app", uid=1000)

        assert (mount.uid, mount.gid) == (1000, None)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            pytest.param({"id": ""}, "cannot be empty", id="empty-id"),
            pytest.param({"target": "/run/../secrets"}, "'..' segment", id="parent-target"),
            pytest.param({"required": "yes"}, "must be a bool", id="non-bool-required"),
            pytest.param({"uid": True}, "secret mount uid must be an int", id="bool-uid"),
            pytest.param({"mode": "u+x"}, "Invalid secret mount mode", id="symbolic-mode"),
        ],
    )
    def test_secret_mount_rejects_invalid_fields(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            SecretMount(**{"id": "build_token", **kwargs})

    def test_secret_mount_canonicalizes_its_mode(self) -> None:
        assert SecretMount("build_token", mode="400").mode == "0400"


class TestBindMountValidation:
    def _stage(self) -> StageSpec:
        return ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")

    def test_host_bind_requires_an_explicit_source(self) -> None:
        with pytest.raises(ValueError, match="requires an explicit source"):
            BindMount("/app/uv.lock")

    def test_host_bind_rejects_the_filesystem_root_source(self) -> None:
        with pytest.raises(ValueError, match="Must name a path below '/'"):
            BindMount("/app", source="/")

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param("../lock", id="parent-segment"),
            pytest.param("pkg/*.py", id="glob"),
            pytest.param("pkg/a b", id="space"),
            pytest.param("pkg/a,b", id="comma"),
            pytest.param("pkg/a\\b", id="backslash"),
            pytest.param("pkg/$HOME", id="variable"),
            pytest.param("pkg/a\nb", id="newline"),
        ],
    )
    def test_host_bind_rejects_unsafe_source_paths(self, source: str) -> None:
        with pytest.raises(ValueError, match="Invalid bind mount source"):
            BindMount("/app", source=source)

    def test_host_bind_with_context_dir_requires_a_relative_source(self) -> None:
        with pytest.raises(ValueError, match="must be relative to bind mount context_dir"):
            BindMount("/app", source="/checkout/uv.lock", context_dir="/checkout")

    def test_from_stage_and_from_image_are_mutually_exclusive(self) -> None:
        with pytest.raises(ValueError, match="cannot set both from_stage and from_image"):
            BindMount("/app", from_stage=self._stage(), from_image="ghcr.io/acme/assets:1")

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"content_hash": "sha256:abc"}, id="content-hash"),
            pytest.param({"ignore": ("*.pyc",)}, id="ignore"),
            pytest.param({"context_dir": "/tmp"}, id="context-dir"),
            pytest.param({"src_is_dir": True}, id="directory-metadata"),
            pytest.param({"src_hash": "abc"}, id="source-hash"),
        ],
    )
    def test_stage_bind_rejects_host_options(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="only valid for a host source"):
            BindMount("/app", from_stage=self._stage(), **kwargs)

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"content_hash": "sha256:abc"}, id="content-hash"),
            pytest.param({"ignore": ("*.pyc",)}, id="ignore"),
            pytest.param({"context_dir": "/tmp"}, id="context-dir"),
        ],
    )
    def test_image_bind_rejects_host_options(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match="only valid for a host source"):
            BindMount("/app", from_image="ghcr.io/acme/assets:1", **kwargs)

    def test_rejects_a_non_stage_from_stage(self) -> None:
        with pytest.raises(TypeError, match="from_stage must be a StageSpec"):
            BindMount("/app", from_stage="assets")  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_a_non_bool_rw(self) -> None:
        with pytest.raises(ValueError, match="bind mount rw must be a bool"):
            BindMount("/app", source="pkg", rw=1)  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_internal_metadata_without_a_recorded_hash(self) -> None:
        with pytest.raises(ValueError, match="requires a recorded content_hash"):
            BindMount("/app", source="pkg", auto_hashed=True)

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param(None, None, id="none"),
            pytest.param(".", None, id="dot"),
            pytest.param("/", None, id="root"),
            pytest.param("pkg", "/pkg", id="relative"),
            pytest.param("/opt/data", "/opt/data", id="absolute"),
            pytest.param("./opt//data", "/opt/data", id="normalized"),
        ],
    )
    def test_stage_source_canonicalizes_to_none_or_an_absolute_path(
        self, source: str | None, expected: str | None
    ) -> None:
        assert BindMount("/app", from_stage=self._stage(), source=source).source == expected

    @pytest.mark.parametrize(
        ("source", "expected"),
        [
            pytest.param(None, None, id="none"),
            pytest.param(".", None, id="dot"),
            pytest.param("/", None, id="root"),
            pytest.param("pkg", "/pkg", id="relative"),
        ],
    )
    def test_image_source_canonicalizes_like_a_stage_source(
        self, source: str | None, expected: str | None
    ) -> None:
        mount = BindMount("/app", from_image="ghcr.io/acme/assets:1", source=source)

        assert mount.source == expected

    def test_host_ignore_patterns_share_the_copy_normalization(self) -> None:
        positive = BindMount(
            "/app", source="pkg", content_hash="sha256:abc", ignore=("b", "a", "a")
        )
        ordered = BindMount("/app", source="pkg", content_hash="sha256:abc", ignore=("*", "!app/"))

        assert positive.ignore == ("a", "b")
        assert ordered.ignore == ("*", "!app/")

    @pytest.mark.parametrize("source_kind", ["stage", "image"])
    def test_stage_and_image_binds_normalize_an_empty_ignore_sequence(
        self, source_kind: str
    ) -> None:
        mount = BindMount(
            "/app",
            from_stage=self._stage() if source_kind == "stage" else None,
            from_image="ghcr.io/acme/assets:1" if source_kind == "image" else None,
            ignore=[],
        )

        assert mount.ignore == ()
        assert isinstance(hash(mount), int)

    @pytest.mark.parametrize("source_kind", ["stage", "image"])
    @pytest.mark.parametrize(
        "ignore",
        [pytest.param("*.pyc", id="str"), *rejected_sequence_shapes()],
    )
    def test_stage_and_image_binds_reject_invalid_ignore_containers(
        self, source_kind: str, ignore: object
    ) -> None:
        with pytest.raises(TypeError, match="ignore must be a sequence"):
            BindMount(
                "/app",
                from_stage=self._stage() if source_kind == "stage" else None,
                from_image="ghcr.io/acme/assets:1" if source_kind == "image" else None,
                ignore=ignore,  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        "ignore",
        [pytest.param("*.pyc", id="str"), *rejected_sequence_shapes()],
    )
    def test_host_bind_ignore_rejects_text_binary_and_non_sequence_containers(
        self, ignore: object
    ) -> None:
        with pytest.raises(TypeError, match="bind mount ignore must be a sequence of patterns"):
            BindMount(
                "/app",
                source="pkg",
                content_hash="sha256:abc",
                ignore=ignore,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_internal_staging_metadata_stays_out_of_the_representation(self) -> None:
        mount = BindMount(
            "/app", source="pkg", content_hash="sha256:abc", context_dir="/tmp", src_hash="abc"
        )

        rendered = repr(mount)
        assert "context_dir" not in rendered
        assert "src_hash" not in rendered
        assert "auto_hashed" not in rendered

    def test_host_payload_records_canonical_source_and_content_hash(self) -> None:
        mount = BindMount(
            "/app/uv.lock",
            source="/checkout/uv.lock",
            content_hash="sha256:abc",
            ignore=("*.pyc",),
            rw=True,
        )
        spec = ImageSpec(
            base="base", pin_digest=False, layers=(RunCommands(("cat /app/uv.lock",), (mount,)),)
        )

        assert _layer_payload(spec, "run_commands")["mounts"] == [
            {
                "type": "bind",
                "target": "/app/uv.lock",
                "source": "uv.lock",
                "content_hash": "sha256:abc",
                "ignore": ["*.pyc"],
                "rw": True,
            }
        ]

    def test_stage_payload_records_the_stage_name_not_the_stage_object(self) -> None:
        stage = self._stage()
        mount = BindMount("/app", from_stage=stage, source="dist", rw=True)
        spec = ImageSpec(base="base", pin_digest=False, layers=(RunCommands(("ls",), (mount,)),))

        assert _layer_payload(spec, "run_commands")["mounts"] == [
            {
                "type": "bind",
                "target": "/app",
                "from_stage": "assets",
                "source": "/dist",
                "rw": True,
            }
        ]

    def test_image_payload_records_the_image_reference(self) -> None:
        mount = BindMount("/app", from_image="ghcr.io/acme/assets:1")
        spec = ImageSpec(base="base", pin_digest=False, layers=(RunCommands(("ls",), (mount,)),))

        assert _layer_payload(spec, "run_commands")["mounts"] == [
            {"type": "bind", "target": "/app", "from_image": "ghcr.io/acme/assets:1"}
        ]

    def test_require_content_hash_fails_closed_for_stage_and_image_mounts(self) -> None:
        stage_mount = BindMount("/app", from_stage=self._stage())
        image_mount = BindMount("/app", from_image="alpine:3.20")

        with pytest.raises(SpecValidationError, match="no host content hash"):
            stage_mount.require_content_hash()
        with pytest.raises(SpecValidationError, match="no host content hash"):
            image_mount.require_content_hash()

    def test_run_script_accepts_a_bind_mount(self) -> None:
        mount = BindMount("/app", from_image="ghcr.io/acme/assets:1")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "ls /app\n", mounts=[mount]
        )

        assert _layer_payload(spec, "run_script")["mounts"] == [
            {"type": "bind", "target": "/app", "from_image": "ghcr.io/acme/assets:1"}
        ]


class TestSystemUpdateLayerValidation:
    def test_cache_options_are_keyword_only_and_manager_stays_positional(self) -> None:
        layer = SystemUpdate("apt")

        assert layer.manager == "apt"
        with pytest.raises(TypeError):
            SystemUpdate("apt", True)  # type: ignore[misc]  # keyword-only contract

    def test_rejects_an_unknown_manager(self) -> None:
        with pytest.raises(ValueError, match="system_update manager must be one of"):
            SystemUpdate(manager="yum")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("no_cache", [1, 0, "true", None], ids=repr)
    def test_rejects_a_non_bool_no_cache(self, no_cache: object) -> None:
        with pytest.raises(ValueError, match="system_update no_cache must be a bool"):
            SystemUpdate(manager="apt", no_cache=no_cache)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("name", ["", "1TOKEN", "TO-KEN", "TO KEN"], ids=repr)
    def test_rejects_an_invalid_cache_bust_arg(self, name: str) -> None:
        with pytest.raises(ValueError, match="system_update cache_bust_arg"):
            SystemUpdate(manager="apt", cache_bust_arg=name)


class TestPathAndUserLayerValidation:
    def test_workdir_rejects_a_shell_metacharacter_path(self) -> None:
        with pytest.raises(ValueError, match="Invalid workdir path"):
            Workdir("/app; rm -rf /")

    def test_chown_rejects_a_shell_metacharacter_path(self) -> None:
        with pytest.raises(ValueError, match="Invalid chown path"):
            Chown("/data; rm -rf /", uid=1000, gid=1000)

    def test_chown_requires_uid_and_gid_together(self) -> None:
        with pytest.raises(ValueError, match="uid and gid must both be specified"):
            Chown("/data", uid=1000)

    @pytest.mark.parametrize(
        ("layer", "match"),
        [
            pytest.param(
                lambda: Chown("/data", uid=MAX_UID_GID + 1, gid=0),
                "chown uid must be <=",
                id="chown-uid",
            ),
            pytest.param(
                lambda: Chown("/data", uid=0, gid=MAX_UID_GID + 1),
                "chown gid must be <=",
                id="chown-gid",
            ),
            pytest.param(
                lambda: User(uid=MAX_UID_GID + 1, gid=0, name="app"),
                "user uid must be <=",
                id="user-uid",
            ),
            pytest.param(
                lambda: User(uid=0, gid=MAX_UID_GID + 1, name="app"),
                "user gid must be <=",
                id="user-gid",
            ),
        ],
    )
    def test_uid_gid_layers_reject_values_above_the_linux_maximum(
        self, layer: Callable[[], Layer], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            layer()

    def test_uid_gid_layers_accept_the_linux_maximum(self) -> None:
        assert User(uid=MAX_UID_GID, gid=0, name="app").uid == MAX_UID_GID
        assert Chown("/data", uid=MAX_UID_GID, gid=MAX_UID_GID).uid == MAX_UID_GID

    def test_user_rejects_an_invalid_name(self) -> None:
        with pytest.raises(ValueError, match="Invalid user name"):
            User(uid=1000, gid=1000, name="app; id")

    def test_user_rejects_a_non_bool_alpine_flag(self) -> None:
        with pytest.raises(ValueError, match="user alpine must be a bool"):
            User(uid=1000, gid=1000, name="app", alpine=1)  # type: ignore[arg-type]  # runtime type boundary

    def test_user_rejects_a_non_bool_create_home_flag(self) -> None:
        with pytest.raises(ValueError, match="user create_home must be a bool"):
            User(uid=1000, gid=1000, name="app", create_home=1)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("switch", [1, 0, 1.0, None], ids=repr)
    def test_user_rejects_a_non_bool_switch_value(self, switch: object) -> None:
        with pytest.raises(ValueError, match="user switch must be a bool, 'numeric', or 'name'"):
            User(uid=1000, gid=1000, name="app", switch=switch)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("switch", ["uid", "", "Name", "true", "numeric "], ids=repr)
    def test_user_rejects_an_unknown_switch_spelling(self, switch: object) -> None:
        with pytest.raises(ValueError, match="user switch must be a bool, 'numeric', or 'name'"):
            User(uid=1000, gid=1000, name="app", switch=switch)  # type: ignore[arg-type]  # runtime type boundary

    def test_user_canonicalizes_the_numeric_switch_spelling_to_true(self) -> None:
        numeric = User(uid=1000, gid=1000, name="app", switch="numeric")

        assert numeric.switch is True
        assert numeric == User(uid=1000, gid=1000, name="app")

    def test_user_name_switch_rejects_an_all_digit_name(self) -> None:
        with pytest.raises(ValueError, match=r"all digits.*Docker parses as a uid"):
            User(uid=1000, gid=1000, name="1000", switch="name")

    def test_user_name_switch_rejects_the_reuse_conflict_policy(self) -> None:
        with pytest.raises(ValueError, match=r'switch="name".*on_conflict="reuse"'):
            User(uid=1000, gid=1000, name="app", switch="name", on_conflict="reuse")

    def test_user_accepts_the_name_switch_spelling(self) -> None:
        layer = User(uid=1000, gid=1000, name="app", switch="name")

        assert layer.switch == "name"
        assert layer.on_conflict == "error"

    @pytest.mark.parametrize(
        ("switch", "directive"),
        [
            pytest.param(True, "1000:1000", id="default"),
            pytest.param("numeric", "1000:1000", id="numeric"),
            pytest.param("name", "app", id="name"),
            pytest.param(False, None, id="deferred"),
        ],
    )
    def test_user_directive_reports_the_switch_spelling(
        self, switch: object, directive: str | None
    ) -> None:
        layer = User(uid=1000, gid=1000, name="app", switch=switch)  # type: ignore[arg-type]  # runtime type boundary

        assert layer.user_directive == directive

    @pytest.mark.parametrize("system", [1, "true", None])
    def test_user_rejects_a_non_bool_system_flag(self, system: object) -> None:
        with pytest.raises(ValueError, match="user system must be a bool"):
            User(uid=999, gid=999, name="app", system=system)  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("on_conflict", ["fail", "", None, 1, True])
    def test_user_rejects_an_unknown_conflict_policy(self, on_conflict: object) -> None:
        with pytest.raises(ValueError, match=r"user on_conflict must be one of 'error', 'reuse'"):
            User(uid=1000, gid=1000, name="app", on_conflict=on_conflict)  # type: ignore[arg-type]  # runtime type boundary

    def test_user_accepts_the_reuse_conflict_policy(self) -> None:
        assert User(uid=1000, gid=1000, name="app", on_conflict="reuse").on_conflict == "reuse"

    def test_user_accepts_legacy_fields_positionally(self) -> None:
        layer = User(1000, 1000, "app", False, True, None, None, True)
        named = User(1000, 1000, "app", False, True, None, None, "name")

        assert layer.switch is True
        assert layer.system is False
        assert named.switch == "name"
        assert named.system is False

    def test_label_rejects_a_non_bool_expand_flag(self) -> None:
        with pytest.raises(ValueError, match="label expand must be a bool"):
            Label({"org.example": "1"}, expand=1)  # type: ignore[arg-type]  # runtime type boundary

    def test_label_freezes_a_copy_of_the_caller_mapping(self) -> None:
        source = {"com.example.note": "one"}
        layer = Label(source)
        source["com.example.note"] = "two"

        assert dict(layer.labels) == {"com.example.note": "one"}
        with pytest.raises(TypeError):
            cast(dict[str, str], layer.labels)["com.example.note"] = "changed"

    @pytest.mark.parametrize(
        ("option", "value", "match"),
        [
            pytest.param("home", "home/app", "Must be an absolute path", id="home-relative"),
            pytest.param("home", "/home/app; id", "Invalid user home", id="home-semicolon"),
            pytest.param("home", "/home/app\nUSER root", "Invalid user home", id="home-newline"),
            pytest.param(
                "shell", "usr/sbin/nologin", "Must be an absolute path", id="shell-relative"
            ),
            pytest.param("shell", "/usr/sbin/nologin:1", "Invalid user shell", id="shell-colon"),
            pytest.param("shell", "/bin/*", "Invalid user shell", id="shell-glob"),
        ],
    )
    def test_user_rejects_invalid_home_and_shell(self, option: str, value: str, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            if option == "home":
                User(uid=1000, gid=1000, name="app", home=value)
            else:
                User(uid=1000, gid=1000, name="app", shell=value)

    @pytest.mark.parametrize(
        ("create_home", "home", "shell", "expected_home"),
        [
            pytest.param(True, None, None, "/home/app", id="all-default"),
            pytest.param(True, None, "/usr/sbin/nologin", "/home/app", id="default-home"),
            pytest.param(True, "/var/lib/app", None, "/var/lib/app", id="custom-home"),
            pytest.param(False, None, None, "/home/app", id="no-home"),
            pytest.param(False, "/nonexistent", None, "/nonexistent", id="no-create-nonexistent"),
        ],
    )
    def test_user_accepts_option_combinations_without_host_checks(
        self, create_home: bool, home: str | None, shell: str | None, expected_home: str
    ) -> None:
        layer = User(
            uid=1000,
            gid=1000,
            name="app",
            create_home=create_home,
            home=home,
            shell=shell,
        )

        assert layer.effective_home == expected_home
        assert layer.create_home is create_home

    def test_user_defaults_to_the_base_image_distro(self) -> None:
        payload = layer_payload(User(uid=1000, gid=1000, name="app"))

        assert payload["alpine"] is False

    def test_switch_user_rejects_an_invalid_user_spec(self) -> None:
        with pytest.raises(ValueError, match="Invalid switch_user user"):
            SwitchUser("root; id")

    def test_switch_user_rejects_an_invalid_home(self) -> None:
        with pytest.raises(ValueError, match="Invalid switch_user home"):
            SwitchUser("1000:1000", home="/home/app\nUSER root")

    @pytest.mark.parametrize(
        "user",
        [
            pytest.param("root", id="root"),
            pytest.param("0", id="zero"),
            pytest.param("00", id="zero-padded"),
            pytest.param("root:1000", id="root-with-group"),
            pytest.param("0:1000", id="zero-with-group"),
        ],
    )
    def test_switch_user_rejects_a_home_for_root_spellings(self, user: str) -> None:
        with pytest.raises(ValueError, match="meaningless for root"):
            SwitchUser(user, home="/home/app")


class TestCommandLayerValidation:
    @pytest.mark.parametrize("layer_cls", [Entrypoint, Cmd], ids=["entrypoint", "cmd"])
    def test_rejects_a_bare_string(self, layer_cls: Callable[..., Layer]) -> None:
        with pytest.raises(TypeError, match="must be a tuple"):
            layer_cls("sh -c")  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("layer_cls", [Entrypoint, Cmd], ids=["entrypoint", "cmd"])
    def test_rejects_a_non_str_element(self, layer_cls: Callable[..., Layer]) -> None:
        with pytest.raises(ValueError, match=r"commands\[1\] must be a str"):
            layer_cls(("sh", 1))  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize("layer_cls", [Entrypoint, Cmd], ids=["entrypoint", "cmd"])
    def test_allows_none_and_an_empty_tuple(self, layer_cls: Callable[..., Layer]) -> None:
        assert layer_cls(None).commands is None  # type: ignore[attr-defined]  # Layer-typed factory result
        assert layer_cls(()).commands == ()  # type: ignore[attr-defined]  # Layer-typed factory result


class TestExposeLayerValidation:
    def test_preserves_direct_constructor_port_order(self) -> None:
        assert Expose((8080, 80)).ports == (8080, 80)

    def test_rejects_a_non_tuple_port_container(self) -> None:
        with pytest.raises(TypeError, match="expose ports must be a tuple"):
            Expose([8080])  # type: ignore[arg-type]  # runtime type boundary

    def test_requires_at_least_one_port(self) -> None:
        with pytest.raises(ValueError, match="expose requires at least one port"):
            Expose(())

    def test_accepts_the_inclusive_port_bounds(self) -> None:
        assert Expose((1, 65535)).ports == (1, 65535)

    @pytest.mark.parametrize(
        ("port", "match"),
        [
            pytest.param(0, "must be >= 1", id="zero"),
            pytest.param(65536, "must be <= 65535", id="too-large"),
            pytest.param(True, "must be an int", id="bool"),
        ],
    )
    def test_rejects_an_invalid_port(self, port: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            Expose((port,))  # type: ignore[arg-type]  # runtime type boundary


class TestVolumeLayerValidation:
    def test_preserves_direct_constructor_path_order(self) -> None:
        assert Volume(("/data", "/cache")).paths == ("/data", "/cache")

    def test_rejects_a_non_tuple_path_container(self) -> None:
        with pytest.raises(TypeError, match="volume paths must be a tuple"):
            Volume(["/data"])  # type: ignore[arg-type]  # runtime type boundary

    def test_requires_at_least_one_path(self) -> None:
        with pytest.raises(ValueError, match="volume requires at least one path"):
            Volume(())

    @pytest.mark.parametrize(
        ("path", "match"),
        [
            pytest.param(1, "volume path must be a str", id="non-str"),
            pytest.param("  ", "cannot be empty or whitespace-only", id="blank"),
        ],
    )
    def test_rejects_an_invalid_path(self, path: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            Volume((path,))  # type: ignore[arg-type]  # runtime type boundary

    def test_allows_a_non_blank_path_containing_a_newline(self) -> None:
        path = "/data\ncache"
        layer = Volume((path,))

        assert layer.paths == (path,)


class TestHealthcheckLayerValidation:
    def test_rejects_a_non_tuple_exec_command(self) -> None:
        with pytest.raises(TypeError, match="healthcheck command must be a tuple"):
            Healthcheck(1)  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_an_empty_exec_command(self) -> None:
        with pytest.raises(ValueError, match="healthcheck command sequence cannot be empty"):
            Healthcheck(())

    def test_rejects_a_non_str_exec_element(self) -> None:
        with pytest.raises(ValueError, match=r"healthcheck command\[1\] must be a str"):
            Healthcheck(("true", 1))  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_a_blank_shell_command(self) -> None:
        with pytest.raises(ValueError, match="healthcheck command cannot be empty"):
            Healthcheck("   ")

    def test_rejects_an_invalid_duration(self) -> None:
        with pytest.raises(ValueError, match="healthcheck interval"):
            Healthcheck("true", interval="10d")

    def test_rejects_invalid_retries(self) -> None:
        with pytest.raises(ValueError, match="healthcheck retries must be >= 1"):
            Healthcheck("true", retries=0)

    def test_normalizes_lone_surrogates_in_a_shell_command(self) -> None:
        layer = Healthcheck("true päss\udcff")

        assert layer.cmd == "true päss\ufffd"


class TestToolVersionLayerValidation:
    @pytest.mark.parametrize(
        ("layer_cls", "argument", "match"),
        [
            pytest.param(NvmInstall, "20; rm -rf /", "Invalid nvm version", id="nvm"),
            pytest.param(AddPython, "3.12; rm -rf /", "Invalid add_python version", id="python"),
        ],
    )
    def test_rejects_a_shell_metacharacter_version(
        self, layer_cls: Callable[..., Layer], argument: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            layer_cls(argument)


type _CopyLayer = Copy | CopyFromStage | CopyFromImage

_COPY_LAYER_BUILDERS = [
    pytest.param(lambda src, dest, **kwargs: Copy(src=src, dest=dest, **kwargs), id="copy"),
    pytest.param(
        lambda src, dest, **kwargs: CopyFromStage(
            stage_name="builder", src=src, dest=dest, **kwargs
        ),
        id="copy_from_stage",
    ),
    pytest.param(
        lambda src, dest, **kwargs: CopyFromImage(
            image="ghcr.io/acme/tools:1.0", src=src, dest=dest, **kwargs
        ),
        id="copy_from_image",
    ),
]


class TestCopyLayerValidation:
    """Construction-time validation shared by ``Copy``, ``CopyFromStage``, and ``CopyFromImage``."""

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    @pytest.mark.parametrize("src", ["app.py", ("app.py", "lib/")], ids=["single", "multi"])
    def test_accepts_single_and_multi_source_shapes(
        self, build: Callable[..., _CopyLayer], src: str | tuple[str, ...]
    ) -> None:
        layer = build(src, "/app/")

        assert layer.src_paths == ((src,) if isinstance(src, str) else src)

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_rejects_a_non_str_non_tuple_source(self, build: Callable[..., _CopyLayer]) -> None:
        with pytest.raises(TypeError, match="src must be a str or tuple of str"):
            build(["app.py"], "/app/")

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_preserves_a_one_source_tuple_shape(self, build: Callable[..., _CopyLayer]) -> None:
        layer = build(("app.py",), "/app/")

        assert layer.src == ("app.py",)
        assert layer.src_paths == ("app.py",)

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_requires_at_least_one_source(self, build: Callable[..., _CopyLayer]) -> None:
        with pytest.raises(ValueError, match="src requires at least one source"):
            build((), "/app/")

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_rejects_a_non_str_source_element(self, build: Callable[..., _CopyLayer]) -> None:
        with pytest.raises(ValueError, match="src must be a str"):
            build(("app.py", 1), "/app/")

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_rejects_an_invalid_destination(self, build: Callable[..., _CopyLayer]) -> None:
        with pytest.raises(ValueError, match="dest"):
            build("app.py", "/app\nUSER root")

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_requires_a_directory_destination_for_multiple_sources(
        self, build: Callable[..., _CopyLayer]
    ) -> None:
        with pytest.raises(ValueError, match="requires a directory destination"):
            build(("app.py", "lib/"), "/app")

    @pytest.mark.parametrize("build", _COPY_LAYER_BUILDERS)
    def test_rejects_an_invalid_chown(self, build: Callable[..., _CopyLayer]) -> None:
        with pytest.raises(ValueError, match="chown"):
            build("app.py", "/app/", chown="root; evil")


class TestCopyLayerFieldValidation:
    def test_keeps_content_hash_and_src_hashes_opaque(self) -> None:
        """A caller-supplied hash is a cache key, not an OCI digest."""
        layer = Copy(
            src="app.py",
            dest="/app/app.py",
            content_hash="sha256:no",
            src_hashes=("not-a-digest", "length-is-not-checked"),
        )

        assert layer.content_hash == "sha256:no"
        assert layer.src_hashes == ("not-a-digest", "length-is-not-checked")

    def test_preserves_direct_ignore_order(self) -> None:
        layer = Copy(src="app.py", dest="/app/", ignore=("z*.pyc", "a*.pyc", "!z*.pyc"))

        assert layer.ignore == ("z*.pyc", "a*.pyc", "!z*.pyc")

    @pytest.mark.parametrize("pattern", ["!", "!   "])
    def test_rejects_an_empty_negation_ignore_pattern(self, pattern: str) -> None:
        with pytest.raises(ValueError, match="negation cannot be empty"):
            Copy(src="app.py", dest="/app/app.py", ignore=(pattern,))

    def test_allows_an_empty_content_hash(self) -> None:
        assert Copy(src="app.py", dest="/app/app.py").content_hash == ""

    def test_defaults_to_unstatted_glob_sources_for_explicit_hashes(self) -> None:
        layer = Copy(src="dist/*.whl", dest="/app/", content_hash="sha256:abc")

        assert layer.canonical_src == "dist/*.whl"
        assert layer_payload(layer)["src"] == "dist/*.whl"

    @pytest.mark.parametrize("value", [0, False, None], ids=["zero", "false", "none"])
    def test_rejects_a_non_str_content_hash(self, value: object) -> None:
        with pytest.raises(ValueError, match="copy content_hash must be a str"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                content_hash=value,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_tuple_ignore(self) -> None:
        with pytest.raises(TypeError, match="copy ignore must be a tuple"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                ignore=["*.pyc"],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_str_ignore_pattern(self) -> None:
        with pytest.raises(ValueError, match=r"copy ignore\[0\] must be a str"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                ignore=(1,),  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_malformed_ignore_pattern(self) -> None:
        with pytest.raises(ValueError, match="Invalid ignore pattern"):
            Copy(src="app.py", dest="/app/app.py", ignore=("[z-a]",))

    def test_rejects_a_non_bool_auto_hashed(self) -> None:
        with pytest.raises(ValueError, match="copy auto_hashed must be a bool"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                auto_hashed=1,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_tuple_src_is_dir(self) -> None:
        with pytest.raises(TypeError, match="copy src_is_dir must be a tuple"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                src_is_dir=[False],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_bool_src_is_dir_entry(self) -> None:
        with pytest.raises(ValueError, match=r"copy src_is_dir\[0\] must be a bool"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                src_is_dir=(1,),  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_requires_src_is_dir_to_match_the_source_count(self) -> None:
        with pytest.raises(ValueError, match="one entry per source"):
            Copy(src=("a.py", "b.py"), dest="/app/", src_is_dir=(False,))

    def test_rejects_a_non_tuple_src_hashes(self) -> None:
        with pytest.raises(TypeError, match="copy src_hashes must be a tuple"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                src_hashes=["abc"],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_str_src_hash(self) -> None:
        with pytest.raises(ValueError, match=r"copy src_hashes\[0\] must be a str"):
            Copy(
                src="app.py",
                dest="/app/app.py",
                src_hashes=(1,),  # type: ignore[arg-type]  # runtime type boundary
            )


class TestCopyParentsLayer:
    """``parents`` is a keyword-only, eagerly validated COPY flag."""

    def test_is_keyword_only_so_positional_copy_calls_keep_working(self) -> None:
        positional = Copy("app.py", "/app/", "")

        assert positional.parents is False
        assert Copy(src="app.py", dest="/app/", parents=True).parents is True
        assert inspect.signature(Copy).parameters["parents"].kind is inspect.Parameter.KEYWORD_ONLY
        assert Copy.__dataclass_fields__["parents"].kw_only is True

    def test_rejects_a_non_bool_parents(self) -> None:
        with pytest.raises(ValueError, match="copy parents must be a bool"):
            Copy(
                src="app.py",
                dest="/app/",
                parents=1,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_requires_a_directory_destination(self) -> None:
        with pytest.raises(ValueError, match="parents=True requires"):
            Copy(src="packages/a/pyproject.toml", dest="/app/pyproject.toml", parents=True)

    def test_fluent_copy_rejects_a_non_bool_before_hashing_sources(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False, context_dir=tmp_path)

        with pytest.raises(SpecValidationError, match="copy parents must be a bool"):
            spec.copy(
                "missing.py",
                "/app/",
                parents=1,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_validates_every_source_even_without_a_context_directory(self) -> None:
        with pytest.raises(ValueError, match=r"copy src.*'\.' segment"):
            Copy(src=("packages/a/pyproject.toml", "packages/./b"), dest="/app/", parents=True)

    def test_stays_out_of_the_payload_unless_set(self) -> None:
        default = Copy(src="packages/a/pyproject.toml", dest="/app/")
        parents = Copy(src="packages/a/pyproject.toml", dest="/app/", parents=True)

        assert "parents" not in layer_payload(default)
        assert layer_payload(parents)["parents"] is True

    def test_keeps_the_relative_source_path_as_its_identity(self) -> None:
        layer = Copy(src="./packages/a/pyproject.toml", dest="/app/", parents=True)

        assert layer.canonical_src == "packages/a/pyproject.toml"

    def test_keeps_a_directory_name_instead_of_collapsing_to_the_context_root(self) -> None:
        layer = Copy(
            src="packages/a", dest="/app/", parents=True, src_is_dir=(True,), auto_hashed=True
        )

        assert layer.canonical_src == "packages/a"

    def test_keeps_a_leading_sign_inside_the_source_allowlist(self) -> None:
        """Normalizing the relative spelling must not turn a directory into a COPY option."""
        layer = Copy(src="./-pkg/app.py", dest="/app/", parents=True)

        assert layer.canonical_src == "./-pkg/app.py"

    def test_requires_buildkit_for_portable_rendering(self) -> None:
        layer = Copy(src="packages/a/pyproject.toml", dest="/app/", parents=True)

        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            require_buildkit_for_layer(layer, buildkit=False)
        require_buildkit_for_layer(layer, buildkit=True)


class TestCopySourcePatterns:
    """Glob spellings expanded into ``src`` survive as revalidation provenance."""

    @staticmethod
    def _layer(patterns: tuple[str, ...]) -> Copy:
        return Copy(
            src="packages/a/pyproject.toml",
            dest="/app/",
            parents=True,
            auto_hashed=True,
            source_patterns=patterns,
        )

    def test_is_an_empty_keyword_only_field_by_default(self) -> None:
        layer = Copy(src="packages/a/pyproject.toml", dest="/app/", parents=True)

        assert layer.source_patterns == ()
        assert Copy.__dataclass_fields__["source_patterns"].kw_only is True
        assert Copy.__dataclass_fields__["source_patterns"].repr is False

    def test_rejects_a_non_tuple_container(self) -> None:
        with pytest.raises(TypeError, match="copy source_patterns must be a tuple"):
            Copy(
                src="packages/a/pyproject.toml",
                dest="/app/",
                parents=True,
                auto_hashed=True,
                source_patterns=["packages/*"],  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_rejects_a_non_str_pattern(self) -> None:
        with pytest.raises(SpecValidationError, match=r"copy source_patterns\[0\] must be a str"):
            Copy(
                src="packages/a/pyproject.toml",
                dest="/app/",
                parents=True,
                auto_hashed=True,
                source_patterns=(1,),  # type: ignore[arg-type]  # runtime type boundary
            )

    @pytest.mark.parametrize(
        ("pattern", "reason"),
        [
            pytest.param("packages/./a", "must not contain a '.' segment", id="inner-dot"),
            pytest.param("/packages/a", "must be relative for copy parents=True", id="absolute"),
            pytest.param("../a", "must not contain a '..' segment", id="parent-segment"),
            pytest.param(".", "is the context root", id="context-root"),
        ],
    )
    def test_validates_every_pattern_as_a_parents_source(self, pattern: str, reason: str) -> None:
        with pytest.raises(SpecValidationError, match=reason):
            self._layer((pattern,))

    @pytest.mark.parametrize(
        ("auto_hashed", "parents"),
        [
            pytest.param(False, True, id="explicit-hash"),
            pytest.param(True, False, id="flat-copy"),
            pytest.param(False, False, id="explicit-hash-flat-copy"),
        ],
    )
    def test_requires_auto_hashing_with_parents(self, auto_hashed: bool, parents: bool) -> None:
        with pytest.raises(SpecValidationError, match="source_patterns must be empty unless"):
            Copy(
                src="packages/a/pyproject.toml",
                dest="/app/",
                parents=parents,
                auto_hashed=auto_hashed,
                source_patterns=("packages/*",),
            )

    def test_stays_out_of_the_canonical_payload(self) -> None:
        payload = layer_payload(self._layer(("packages/*",)))

        assert payload["src"] == "packages/a/pyproject.toml"
        assert "source_patterns" not in payload

    def test_participates_in_equality(self) -> None:
        assert self._layer(("packages/*",)) == self._layer(("packages/*",))
        assert self._layer(()) != self._layer(("packages/*",))
        assert self._layer(("packages/*",)) != self._layer(("packages/[a]",))

    def test_differing_provenance_keeps_two_stages_distinct(self, tmp_path: Path) -> None:
        """Two stages with the same expanded sources still differ in revalidation state."""
        repo = tmp_path / "repo"
        (repo / "packages" / "a").mkdir(parents=True)
        (repo / "packages" / "a" / "pyproject.toml").write_text("name = 'a'\n")
        base = ImageSpec.from_registry("base", pin_digest=False, context_dir=repo)
        globbed = base.copy("packages/*/pyproject.toml", "/app/", parents=True).with_stage(
            "builder"
        )
        literal = base.copy("packages/a/pyproject.toml", "/app/", parents=True).with_stage(
            "builder"
        )
        expanded, direct = globbed.spec.layers[0], literal.spec.layers[0]
        assert isinstance(expanded, Copy)
        assert isinstance(direct, Copy)
        assert expanded.src_paths == direct.src_paths
        assert expanded.source_patterns != direct.source_patterns
        runtime = ImageSpec.from_registry("runtime", pin_digest=False).copy_from_stage(
            globbed, "/app/", "/first/"
        )

        with pytest.raises(ValueError, match="Conflicting duplicate stage name 'builder'"):
            runtime.copy_from_stage(literal, "/app/", "/second/")


class TestCopyFromStageLayerValidation:
    def test_rejects_an_invalid_stage_name(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_stage stage name"):
            CopyFromStage(stage_name="builder\nUSER root", src="/dist", dest="/srv")

    @pytest.mark.parametrize(
        "stage_name",
        [
            pytest.param("1builder", id="leading-digit"),
            pytest.param("_builder", id="leading-underscore"),
            pytest.param("builder/app", id="slash"),
        ],
    )
    def test_rejects_names_outside_buildkit_stage_grammar(self, stage_name: str) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_stage stage name"):
            CopyFromStage(stage_name=stage_name, src="/dist", dest="/srv")


class TestCopyFromImageLayerValidation:
    def test_rejects_an_invalid_image_reference(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_image image"):
            CopyFromImage(image="img\nUSER root", src="/dist", dest="/srv")

    def test_rejects_a_malformed_digest_payload(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_image image digest"):
            CopyFromImage(image="img:1@sha256:no", src="/dist", dest="/srv")


class TestCopySourceExpansion:
    """Opt-in ``expand=True`` on ``CopyFromStage`` and ``CopyFromImage`` sources."""

    @pytest.mark.parametrize(
        "api",
        [
            pytest.param(CopyFromStage, id="stage-layer"),
            pytest.param(CopyFromImage, id="image-layer"),
            pytest.param(ImageSpec.copy_from_stage, id="stage-fluent"),
            pytest.param(ImageSpec.copy_from_image, id="image-fluent"),
        ],
    )
    def test_expand_option_is_keyword_only(self, api: Callable[..., object]) -> None:
        assert inspect.signature(api).parameters["expand"].kind is inspect.Parameter.KEYWORD_ONLY

    @pytest.mark.parametrize(
        "src",
        [
            pytest.param("/dist/$APP", id="plain-reference"),
            pytest.param("/artifacts/${SERVICE}/bin", id="braced-reference"),
            pytest.param(("/dist/$APP", "/lib/${LIB}/"), id="multi-source"),
        ],
    )
    def test_layer_accepts_expandable_sources_when_opted_in(
        self, src: str | tuple[str, ...]
    ) -> None:
        stage_layer = CopyFromStage(stage_name="builder", src=src, dest="/srv/", expand=True)
        image_layer = CopyFromImage(
            image="ghcr.io/acme/tools:1.0", src=src, dest="/srv/", expand=True
        )

        assert stage_layer.src == src
        assert stage_layer.src_paths == ((src,) if isinstance(src, str) else src)
        assert image_layer.src == src
        assert image_layer.src_paths == ((src,) if isinstance(src, str) else src)

    def test_stage_layer_rejects_a_variable_source_by_default(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_stage src"):
            CopyFromStage(stage_name="builder", src="/dist/$APP", dest="/srv")

    def test_image_layer_rejects_a_variable_source_by_default(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_image src"):
            CopyFromImage(image="ghcr.io/acme/tools:1.0", src="/dist/$APP", dest="/srv")

    @pytest.mark.parametrize(
        "src",
        [
            pytest.param("/dist/${APP:-fallback}", id="default-modifier"),
            pytest.param("/dist/$(whoami)", id="command-substitution"),
            pytest.param("/dist/$1BAD", id="digit-identifier"),
            pytest.param("/dist/$APP extra", id="whitespace"),
        ],
    )
    def test_rejects_unsafe_variable_syntax_even_when_opted_in(self, src: str) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_stage src"):
            CopyFromStage(stage_name="builder", src=src, dest="/srv", expand=True)

    def test_destination_stays_literal_when_expansion_is_opted_in(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_stage dest"):
            CopyFromStage(stage_name="builder", src="/dist/$APP", dest="/srv/$APP", expand=True)

    def test_image_reference_stays_literal_when_expansion_is_opted_in(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy_from_image image"):
            CopyFromImage(image="ghcr.io/acme/tools:$TAG", src="/tool", dest="/bin/", expand=True)

    def test_host_context_copy_remains_strictly_literal(self) -> None:
        with pytest.raises(ValueError, match="Invalid copy src"):
            Copy(src="dist/$APP", dest="/app/", content_hash="sha256:abc")

    @pytest.mark.parametrize(
        "expand",
        [pytest.param(1, id="int"), pytest.param("true", id="str")],
    )
    def test_rejects_a_non_bool_expand_flag(self, expand: object) -> None:
        with pytest.raises(ValueError, match="copy_from_stage expand must be a bool"):
            CopyFromStage(
                stage_name="builder",
                src="/dist",
                dest="/srv",
                expand=cast(bool, expand),
            )
        with pytest.raises(ValueError, match="copy_from_image expand must be a bool"):
            CopyFromImage(
                image="ghcr.io/acme/tools:1.0",
                src="/tool",
                dest="/bin/",
                expand=cast(bool, expand),
            )

    def test_payload_records_expansion_only_when_opted_in(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        literal_stage = base.copy_from_stage(stage, "/dist", "/srv")
        expanded_stage = base.copy_from_stage(stage, "/dist", "/srv", expand=True)

        assert _layer_payload(literal_stage, "copy_from_stage") == {
            "type": "copy_from_stage",
            "stage_name": "builder",
            "src": "/dist",
            "dest": "/srv",
        }
        assert _layer_payload(expanded_stage, "copy_from_stage") == {
            "type": "copy_from_stage",
            "stage_name": "builder",
            "src": "/dist",
            "dest": "/srv",
            "expand": True,
        }
        assert literal_stage.content_hash(client=None) != expanded_stage.content_hash(client=None)

    def test_image_payload_records_expansion_only_when_opted_in(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        literal_image = base.copy_from_image("ghcr.io/acme/tools:1.0", "/tool", "/bin/")
        expanded_image = base.copy_from_image(
            "ghcr.io/acme/tools:1.0", "/tool", "/bin/", expand=True
        )

        assert "expand" not in _layer_payload(literal_image, "copy_from_image")
        assert _layer_payload(expanded_image, "copy_from_image")["expand"] is True
        assert literal_image.content_hash(client=None) != expanded_image.content_hash(client=None)


def test_directive_value_layers_store_neutralized_lone_surrogates() -> None:
    """Directive layers neutralize lone surrogates once, at construction time."""
    surrogate = "päss\udcff"
    neutralized = "päss\ufffd"

    assert Label({"com.example.note": surrogate}).labels["com.example.note"] == neutralized
    assert Env({"A": surrogate}).vars["A"] == neutralized
    assert Arg("A", surrogate).default == neutralized
    assert RunCommands((f"echo {surrogate}",)).commands == (f"echo {neutralized}",)
    assert Healthcheck(f"true {surrogate}").cmd == f"true {neutralized}"


@pytest.mark.parametrize(
    "make_layer",
    [
        pytest.param(lambda value: Label({"com.example.note": value}), id="label"),
        pytest.param(lambda value: Env({"PASSWORD": value}), id="env"),
        pytest.param(lambda value: Arg("PASSWORD", value), id="arg"),
        pytest.param(lambda value: RunCommands((f"echo {value}",)), id="run-commands"),
        pytest.param(lambda value: Healthcheck(f"true {value}"), id="healthcheck"),
    ],
)
def test_directive_surrogates_stay_consistent_across_render_and_hash(
    make_layer: Callable[[str], AnyLayer],
) -> None:
    spec = ImageSpec(base="base", pin_digest=False, layers=(make_layer("päss\udcff"),))
    neutralized_spec = ImageSpec(base="base", pin_digest=False, layers=(make_layer("päss\ufffd"),))

    dockerfile = spec.to_dockerfile()

    assert "\udcff" not in dockerfile
    assert "päss\ufffd" in dockerfile
    assert dockerfile == neutralized_spec.to_dockerfile()
    assert spec.content_hash(client=None) == neutralized_spec.content_hash(client=None)


@pytest.mark.parametrize(
    "make_layer",
    [
        pytest.param(lambda value: Entrypoint((value,)), id="entrypoint"),
        pytest.param(lambda value: Cmd((value,)), id="cmd"),
        pytest.param(lambda value: Volume((value,)), id="volume"),
        pytest.param(lambda value: Healthcheck((value,)), id="healthcheck"),
    ],
)
def test_exec_form_layers_preserve_lone_surrogates(
    make_layer: Callable[[str], AnyLayer],
) -> None:
    spec = ImageSpec(base="base", pin_digest=False, layers=(make_layer("päss\udcff"),))
    neutralized_spec = ImageSpec(base="base", pin_digest=False, layers=(make_layer("päss\ufffd"),))

    dockerfile = spec.to_dockerfile()
    digest = spec.content_hash(client=None)

    assert "\\udcff" in dockerfile
    assert "\\ufffd" not in dockerfile
    assert len(digest) == 64
    assert all(ch in "0123456789abcdef" for ch in digest)
    assert digest != neutralized_spec.content_hash(client=None)
