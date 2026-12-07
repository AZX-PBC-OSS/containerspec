from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import pytest

from containerspec import ImageSpec
from containerspec.layers import Layer, layer_payload


def _layer_payload(spec: ImageSpec, layer_type: str) -> dict[str, Any]:
    payload = spec._canonical_payload(client=None)
    return next(layer for layer in payload["layers"] if layer["type"] == layer_type)


class TestLayerPayload:
    def test_run_commands_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands("echo hi")
        assert _layer_payload(spec, "run_commands") == {
            "type": "run_commands",
            "commands": ["echo hi"],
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

    def test_add_python_payload_pins_uv_image_for_buildkit(self) -> None:
        from containerspec.renderers import UV_IMAGE

        spec = ImageSpec.from_registry("base", pin_digest=False).add_python("3.12")
        assert _layer_payload(spec, "add_python") == {
            "type": "add_python",
            "version": "3.12",
            "uv_image": UV_IMAGE,
        }

    @pytest.mark.parametrize("non_root", [False, True], ids=["root", "non-root"])
    def test_add_python_payload_records_portable_bootstrap(self, non_root: bool) -> None:
        from containerspec.renderers import UV_VERSION

        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
        if non_root:
            spec = spec.user(uid=1000, gid=1000, name="app")
        spec = spec.add_python("3.12")
        payload = spec._canonical_payload(client=None, buildkit=False)
        layer = next(entry for entry in payload["layers"] if entry["type"] == "add_python")
        bootstrap = next(
            block.rstrip("\n")
            for block in spec.to_dockerfile(buildkit=False).split("\n\n")
            if block.startswith('# add_python("3.12")')
        )

        assert layer == {
            "type": "add_python",
            "version": "3.12",
            "uv_version": UV_VERSION,
            "bootstrap_sha256": hashlib.sha256(bootstrap.encode("utf-8")).hexdigest(),
        }

    def test_user_payload_records_render_sha256(self) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        rendered_block = next(
            block.rstrip("\n")
            for block in spec.to_dockerfile().split("\n\n")
            if block.startswith("# user(")
        )
        assert _layer_payload(spec, "user") == {
            "type": "user",
            "uid": 1000,
            "gid": 1000,
            "name": "app",
            "alpine": False,
            "render_sha256": hashlib.sha256(rendered_block.encode("utf-8")).hexdigest(),
        }

    def test_copy_payload(self, tmp_path) -> None:
        src = tmp_path / "file.py"
        src.write_text("print('hello')")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/dest.py")
        payload = layer_payload(spec.layers[0])
        assert payload["type"] == "copy"
        assert payload["src"] == str(src)
        assert payload["dest"] == "/dest.py"
        assert payload["content_hash"] != ""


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


class TestLayerPayloadUnknown:
    def test_unknown_layer_type_raises_typeerror(self) -> None:
        @dataclass(frozen=True)
        class Unknown(Layer):
            pass

        with pytest.raises(TypeError, match="Unknown layer type"):
            layer_payload(Unknown())


class TestNewLayerPayload:
    def test_brew_install_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq", "yq")
        assert _layer_payload(spec, "brew_install") == {
            "type": "brew_install",
            "packages": ["jq", "yq"],
        }

    def test_nvm_install_payload(self) -> None:
        from containerspec.renderers import NVM_VERSION

        spec = ImageSpec.from_registry("base", pin_digest=False).nvm_install("20")
        assert _layer_payload(spec, "nvm_install") == {
            "type": "nvm_install",
            "version": "20",
            "nvm_version": NVM_VERSION,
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


class TestNewLayerAffectsHash:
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


class TestExpressiveLayerPayloads:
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

    def test_uvx_install_payload_includes_tool_install_mode(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uvx_install("ruff", "mypy")
        assert _layer_payload(spec, "uvx_install") == {
            "type": "uvx_install",
            "packages": ["mypy", "ruff"],
            "mode": "tool_install",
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
