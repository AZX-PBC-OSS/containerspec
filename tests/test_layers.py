from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import pytest

from containerspec import ImageSpec
from containerspec.layers import AddPython, Layer, layer_payload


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
