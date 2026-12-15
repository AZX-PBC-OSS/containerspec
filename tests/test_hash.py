from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from containerspec import (
    Arg,
    BindMount,
    CacheMount,
    DockerfileSpec,
    Env,
    ImageSpec,
    SecretMount,
    SpecValidationError,
    StageSpec,
)
from containerspec.layers import (
    AnyLayer,
    Chown,
    PnpmInstallLockfile,
    PnpmSetup,
    RunCommands,
    RunMount,
    RunScript,
    UvSync,
    layer_payload,
)
from tests.conftest import _sha256_digest


class TestImageSpecHash:
    def test_same_spec_same_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        b = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_reordered_apt_packages_same_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).apt_install("git", "build-essential")
        b = ImageSpec.from_registry("base", pin_digest=False).apt_install("build-essential", "git")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_reordered_layers_different_hash(self) -> None:
        a = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="w")
            .chown("/foo")
        )
        b = (
            ImageSpec.from_registry("base", pin_digest=False)
            .chown("/foo", uid=1000, gid=1000)
            .user(uid=1000, gid=1000, name="w")
        )
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_uv_vs_pip_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        b = ImageSpec.from_registry("base", pin_digest=False).pip_install("vllm")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    @pytest.mark.parametrize(
        ("installer", "options"),
        [
            pytest.param(
                "pip_install", {"index_url": "https://pypi.internal/simple"}, id="pip-index-url"
            ),
            pytest.param(
                "uv_pip_install", {"index_url": "https://pypi.internal/simple"}, id="uv-index-url"
            ),
            pytest.param(
                "uv_pip_install", {"extra_index_url": ["https://b/simple"]}, id="extra-index-url"
            ),
            pytest.param("uv_pip_install", {"find_links": ["/app/wheels"]}, id="find-links"),
            pytest.param("uv_pip_install", {"no_deps": True}, id="no-deps"),
            pytest.param("uv_pip_install", {"no_build_isolation": True}, id="no-build-isolation"),
            pytest.param("uv_pip_install", {"pre": True}, id="pre"),
        ],
    )
    def test_python_install_option_changes_hash(
        self, installer: str, options: dict[str, Any]
    ) -> None:
        plain = getattr(ImageSpec.from_registry("base", pin_digest=False), installer)("httpx")
        configured = getattr(ImageSpec.from_registry("base", pin_digest=False), installer)(
            "httpx", **options
        )

        assert plain.content_hash(client=None) != configured.content_hash(client=None)

    @pytest.mark.parametrize(
        ("option", "first", "second"),
        [
            pytest.param(
                "extra_index_url", "https://a/simple", "https://b/simple", id="extra-index-url"
            ),
            pytest.param("find_links", "/app/wheels", "wheels", id="find-links"),
        ],
    )
    def test_source_order_and_duplicates_change_hash(
        self, option: str, first: str, second: str
    ) -> None:
        def spec(values: list[str]) -> ImageSpec:
            options: dict[str, Any] = {option: values}
            return ImageSpec.from_registry("base", pin_digest=False).pip_install("httpx", **options)

        assert spec([second, first]).content_hash(client=None) != spec(
            [first, second]
        ).content_hash(client=None)
        assert spec([first]).content_hash(client=None) != spec([first, first]).content_hash(
            client=None
        )

    def test_apt_vs_apk_different_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).apt_install("pkg")
        b = ImageSpec.from_registry("base", pin_digest=False).apk_install("pkg")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_apk_install_keeps_the_released_portable_hash_and_rehashes_buildkit(self) -> None:
        """Portable apk output is byte-identical to the previous release; BuildKit moved."""
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).apk_install("jq")
        # Portable (``buildkit=False``) renders the same RUN line as before, so its
        # hash is pinned to keep existing DockerBackend build caches valid.
        released_portable = "3bd3f556084a20813b445ba25b656c99d2d586b8018d3ad76b745a05df82da30"
        assert spec.content_hash(client=None, buildkit=False) == released_portable
        # BuildKit now passes cache flags to apk, so its identity is expected to
        # differ from the released render that left the cache mount inert.
        released_buildkit = "087465dca6f1b27b78a7aa7e7863fe48a79a96a8b9e9d78fe3d50954df25c7be"
        assert spec.content_hash(client=None) != released_buildkit

    def test_apt_update_defaults_keep_the_released_hashes(self) -> None:
        """Default cache controls must not move an existing build cache."""
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).apt_update()

        assert spec.content_hash(client=None) == (
            "1869c5f564f315801863b6203052cf9da93f54cb2839a225c11ce71fd006e690"
        )
        assert spec.content_hash(client=None, buildkit=False) == (
            "f5ae459869d0ddf71d964e85b9613006745df063aaa4547c0a3d82e7e5111cb9"
        )

    def test_user_defaults_keep_the_released_hashes(self) -> None:
        """The ``USER uid:gid`` default must not move an existing build cache."""
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )

        assert spec.content_hash(client=None) == (
            "318d33ea35f360624fc9f960b940c5b9a037cbd161473a907fe01ddcaa32c489"
        )
        assert spec.content_hash(client=None, buildkit=False) == (
            "788ce8048bb3de0076be082af8476dc8abb0da0cd962c9d14a3a156b843b95ce"
        )

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_named_user_switch_changes_the_hash_but_the_numeric_alias_does_not(
        self, buildkit: bool
    ) -> None:
        base = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
        default = base.user(uid=1000, gid=1000, name="app")
        numeric = base.user(uid=1000, gid=1000, name="app", switch="numeric")
        named = base.user(uid=1000, gid=1000, name="app", switch="name")

        assert numeric.content_hash(client=None, buildkit=buildkit) == default.content_hash(
            client=None, buildkit=buildkit
        )
        assert named.content_hash(client=None, buildkit=buildkit) != default.content_hash(
            client=None, buildkit=buildkit
        )

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param({"no_cache": True}, id="no-cache"),
            pytest.param({"cache_bust_arg": "SECURITY_UPDATE"}, id="cache-bust-arg"),
        ],
    )
    def test_system_update_cache_options_change_the_hash(self, options: dict[str, Any]) -> None:
        base = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).arg(
            "SECURITY_UPDATE"
        )

        assert base.apt_update(**options).content_hash(client=None) != (
            base.apt_update().content_hash(client=None)
        )

    def test_different_base_different_hash(self) -> None:
        a = ImageSpec.from_registry("base-a", pin_digest=False)
        b = ImageSpec.from_registry("base-b", pin_digest=False)
        assert a.content_hash(client=None) != b.content_hash(client=None)

    @pytest.mark.parametrize(
        ("method", "version_field", "pins"),
        [
            pytest.param("pnpm_install", "pnpm_version", ("9.12.3", "9.12.2"), id="pnpm"),
            pytest.param("yarn_install", "yarn_version", ("1.22.22", "1.22.21"), id="yarn"),
        ],
    )
    def test_package_manager_version_pin_changes_hash(
        self, method: str, version_field: str, pins: tuple[str, str]
    ) -> None:
        def spec(version: str | None) -> ImageSpec:
            options = {} if version is None else {version_field: version}
            return getattr(ImageSpec.from_registry("base", pin_digest=False), method)(
                "cowsay", **options
            )

        first_pin, second_pin = pins
        unpinned = spec(None).content_hash(client=None)
        first_pin_hash = spec(first_pin).content_hash(client=None)

        assert first_pin_hash != unpinned
        assert spec(second_pin).content_hash(client=None) != first_pin_hash

    def test_pin_digest_false_no_client_needed(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False)
        h = spec.content_hash(client=None)
        assert len(h) == 64

    def test_pin_digest_false_skips_resolution(self) -> None:
        client = MagicMock()
        spec = ImageSpec.from_registry("base", pin_digest=False)
        spec.content_hash(client=client)
        client.images.get_registry_data.assert_not_called()

    def test_pin_digest_resolved_digest_feeds_hash(self) -> None:
        client = MagicMock()
        client.images.get_registry_data.side_effect = [
            MagicMock(id=_sha256_digest("aa")),
            MagicMock(id=_sha256_digest("bb")),
        ]
        a = ImageSpec.from_registry("base", pin_digest=True)
        b = ImageSpec.from_registry("base", pin_digest=True)
        assert a.content_hash(client=client) != b.content_hash(client=client)

    def test_from_registry_does_not_resolve_until_hash(self) -> None:
        client = MagicMock()
        _ = ImageSpec.from_registry("base", pin_digest=True)
        client.images.get_registry_data.assert_not_called()

    def test_chown_default_uid_null_in_payload(self) -> None:
        a = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="w")
            .chown("/foo")
        )
        b = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=9999, gid=9999, name="x")
            .chown("/foo")
        )
        a_payload = a._canonical_payload(client=None)
        b_payload = b._canonical_payload(client=None)
        a_chown = next(layer for layer in a_payload["layers"] if layer["type"] == "chown")
        b_chown = next(layer for layer in b_payload["layers"] if layer["type"] == "chown")
        assert a_chown["uid"] is None
        assert b_chown["uid"] is None

    def test_chown_explicit_uid_zero_in_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).chown("/foo", uid=0, gid=0)
        payload = spec._canonical_payload(client=None)
        chown = next(layer for layer in payload["layers"] if layer["type"] == "chown")
        assert chown["uid"] == 0
        assert chown["gid"] == 0

    def test_user_uid_feeds_hash(self) -> None:
        a = ImageSpec.from_registry("base", pin_digest=False).user(uid=1000, gid=1000, name="w")
        b = ImageSpec.from_registry("base", pin_digest=False).user(uid=1001, gid=1000, name="w")
        assert a.content_hash(client=None) != b.content_hash(client=None)

    @pytest.mark.parametrize(
        ("create_home", "home", "shell"),
        [
            pytest.param(False, None, None, id="create-home"),
            pytest.param(True, "/var/lib/app", None, id="home"),
            pytest.param(True, None, "/usr/sbin/nologin", id="shell"),
        ],
    )
    def test_user_options_feed_hash(
        self, create_home: bool, home: str | None, shell: str | None
    ) -> None:
        default = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        changed = ImageSpec.from_registry("base", pin_digest=False).user(
            uid=1000,
            gid=1000,
            name="app",
            create_home=create_home,
            home=home,
            shell=shell,
        )

        assert changed.content_hash(client=None) != default.content_hash(client=None)

    def test_tag_format(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        tag = spec.tag("warden/vllm", client=None)
        assert tag.startswith("warden/vllm:sha-")
        assert len(tag.split("sha-")[1]) == 16

    def test_pin_digest_true_no_client_auto_downgrades(self) -> None:
        """pin_digest=True with no client auto-downgrades to tag-string hashing (no crash)."""
        spec = ImageSpec.from_registry("base", pin_digest=True)
        h = spec.content_hash(client=None)
        assert len(h) == 64  # works, doesn't raise

    def test_distro_explicit_differs_from_inferred(self) -> None:
        """from_registry(distro='alpine') changes the hash — distro is part of the cache key.

        Hashes the *declared* spec identity, not rendered output: with no layers both
        specs render to just ``FROM base``, yet the explicit distro is a distinct cache
        key. See test_distro_collision_with_user_layer for the case where rendering also
        differs.
        """
        a = ImageSpec.from_registry("base", pin_digest=False, distro="alpine")
        b = ImageSpec.from_registry("base", pin_digest=False)
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_distro_collision_with_user_layer(self) -> None:
        """Distro changes .user() rendering, so it must change the hash.

        Two specs identical except for distro build different Dockerfiles (Debian
        groupadd/useradd vs Alpine addgroup/adduser) and must not share a cache key.
        """
        debian = ImageSpec.from_registry("base", pin_digest=False, distro="debian").user(
            uid=1000, gid=1000, name="app"
        )
        alpine = ImageSpec.from_registry("base", pin_digest=False, distro="alpine").user(
            uid=1000, gid=1000, name="app"
        )
        assert debian.to_dockerfile() != alpine.to_dockerfile()
        assert debian.content_hash(client=None) != alpine.content_hash(client=None)

    def test_distro_explicit_debian_differs_from_none_inferred(self) -> None:
        """Explicit distro='debian' is a distinct cache key from inferred-None, even though
        both render identically (Debian is the fallback profile). Hashing the declared spec
        identity future-proofs against later .user() calls that would diverge.
        """
        a = ImageSpec.from_registry("base", pin_digest=False, distro="debian").user(
            uid=1000, gid=1000, name="app"
        )
        b = ImageSpec.from_registry("base", pin_digest=False).user(uid=1000, gid=1000, name="app")
        assert a.to_dockerfile() == b.to_dockerfile()
        assert a.content_hash(client=None) != b.content_hash(client=None)

    def test_distro_explicit_in_payload(self) -> None:
        payload = ImageSpec.from_registry(
            "base", pin_digest=False, distro="alpine"
        )._canonical_payload(client=None)
        assert payload["distro"] == "alpine"

    def test_distro_none_omitted_from_payload(self) -> None:
        """Distro-less specs omit the distro key from the canonical payload."""
        payload = ImageSpec.from_registry("base", pin_digest=False)._canonical_payload(client=None)
        assert "distro" not in payload

    def test_distro_same_distro_same_hash(self) -> None:
        """Sanity: two specs with the same explicit distro still hash equally."""
        a = ImageSpec.from_registry("base", pin_digest=False, distro="alpine")
        b = ImageSpec.from_registry("base", pin_digest=False, distro="alpine")
        assert a.content_hash(client=None) == b.content_hash(client=None)

    def test_distro_invalid_raises(self) -> None:
        with pytest.raises(ValueError, match="distro must be one of"):
            ImageSpec.from_registry(
                "base",
                pin_digest=False,
                distro="solaris",  # type: ignore[arg-type]  # rejected at runtime
            )

    def test_stage_name_omitted_when_none_and_affects_hash_when_set(self) -> None:
        unnamed = ImageSpec.from_registry("base", pin_digest=False)
        named = ImageSpec.from_registry("base", pin_digest=False, stage_name="runtime")
        assert "stage_name" not in unnamed._canonical_payload(client=None)
        assert named._canonical_payload(client=None)["stage_name"] == "runtime"
        assert unnamed.content_hash(client=None) != named.content_hash(client=None)

    def test_collected_stage_name_does_not_affect_multistage_hash(self) -> None:
        """A collected stage renders under StageSpec.name, so its own stage_name is invisible."""
        unnamed_builder = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .workdir("/src")
            .with_stage("builder")
        )
        named_builder = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, stage_name="ignored")
            .workdir("/src")
            .with_stage("builder")
        )
        spec_a = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).copy_from_stage(
            unnamed_builder, "/src", "/app"
        )
        spec_b = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).copy_from_stage(
            named_builder, "/src", "/app"
        )

        assert spec_a.to_dockerfile() == spec_b.to_dockerfile()
        assert spec_a.content_hash(client=None) == spec_b.content_hash(client=None)

    def test_multistage_content_hash_resolves_shared_base_once(self) -> None:
        client = MagicMock()
        client.images.get_registry_data.return_value = MagicMock(id=_sha256_digest("ab"))
        stage = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).with_stage("builder")
        runtime = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_stage(
            stage, "/out", "/out"
        )
        h = runtime.content_hash(client=client)
        assert len(h) == 64
        client.images.get_registry_data.assert_called_once_with("python:3.12-slim")

    def test_buildkit_false_changes_content_hash_and_tag(self) -> None:
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).add_python("3.12")
        payload_bk = spec._canonical_payload(client=None, buildkit=True)
        payload_plain = spec._canonical_payload(client=None, buildkit=False)

        assert "buildkit" not in payload_bk
        assert payload_plain["buildkit"] is False
        assert spec.content_hash(client=None, buildkit=True) != spec.content_hash(
            client=None, buildkit=False
        )
        assert spec.tag("app", client=None, buildkit=True) != spec.tag(
            "app", client=None, buildkit=False
        )

    def test_add_python_portable_hash_tracks_installer_script(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Any change to the rendered bootstrap must invalidate the portable cache key."""
        from containerspec import renderers

        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).add_python("3.12")
        before = spec.content_hash(client=None, buildkit=False)

        monkeypatch.setattr(
            renderers,
            "UV_SHA256",
            MappingProxyType({**renderers.UV_SHA256, "x86_64-unknown-linux-gnu": "0" * 64}),
        )

        assert spec.content_hash(client=None, buildkit=False) != before

    def test_add_python_portable_hash_tracks_installer_in_copied_stage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec import renderers

        builder = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .add_python("3.12")
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).copy_from_stage(
            builder, "/opt/venv", "/opt/venv"
        )
        before = spec.content_hash(client=None, buildkit=False)

        monkeypatch.setattr(
            renderers,
            "UV_SHA256",
            MappingProxyType({**renderers.UV_SHA256, "x86_64-unknown-linux-gnu": "0" * 64}),
        )

        assert spec.content_hash(client=None, buildkit=False) != before

    def test_copy_source_expansion_flag_participates_in_identity(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        literal_image = base.copy_from_image("ghcr.io/acme/tools:1.2", "/tool", "/bin/")
        expanded_image = base.copy_from_image(
            "ghcr.io/acme/tools:1.2", "/tool", "/bin/", expand=True
        )
        literal_stage = base.copy_from_stage(stage, "/dist", "/srv")
        expanded_stage = base.copy_from_stage(stage, "/dist", "/srv", expand=True)

        assert "expand" not in literal_image._canonical_payload(client=None)["layers"][0]
        assert expanded_image._canonical_payload(client=None)["layers"][0]["expand"] is True
        assert "expand" not in literal_stage._canonical_payload(client=None)["layers"][0]
        assert expanded_stage._canonical_payload(client=None)["layers"][0]["expand"] is True
        assert literal_image.content_hash(client=None) != expanded_image.content_hash(client=None)
        assert literal_stage.content_hash(client=None) != expanded_stage.content_hash(client=None)

    def test_copy_from_image_pins_digest_in_payload_and_hash(self) -> None:
        assets_digest = _sha256_digest("a5")
        digests = {
            "python:3.12-slim": _sha256_digest("ba"),
            "ghcr.io/acme/assets:latest": assets_digest,
        }
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=digests[ref])

        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/assets:latest", "/assets", "/srv/assets"
        )
        payload = spec._canonical_payload(client=client)
        copy_layer = next(
            layer for layer in payload["layers"] if layer["type"] == "copy_from_image"
        )
        assert copy_layer["image_digest"] == assets_digest
        h1 = spec.content_hash(client=client)

        digests["ghcr.io/acme/assets:latest"] = _sha256_digest("a6")
        h2 = spec.content_hash(client=client)
        assert h1 != h2

    def test_nvm_version_change_updates_dockerfile_and_content_hash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Bumping NVM_VERSION must invalidate the cache key and update rendered output."""
        from containerspec import renderers

        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).nvm_install("22")
        df_before = spec.to_dockerfile()
        hash_before = spec.content_hash(client=None)

        monkeypatch.setattr(renderers, "NVM_VERSION", "0.40.99")

        df_after = spec.to_dockerfile()
        hash_after = spec.content_hash(client=None)
        assert "nvm/v0.40.99/install.sh" in df_after
        assert df_after != df_before
        assert hash_after != hash_before

    def test_arg_expand_flag_changes_content_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        literal = base.arg("TOKEN", "abc$def", expand=False)
        expanded = base.arg("TOKEN", "abc$def", expand=True)
        assert literal.content_hash(client=None) != expanded.content_hash(client=None)

        plain_default = base.arg("VER", "1.0")
        arg_layer = next(
            layer
            for layer in plain_default._canonical_payload(client=None)["layers"]
            if layer["type"] == "arg"
        )
        assert "expand" not in arg_layer

    def test_label_affects_hash_and_sorts_keys_deterministically(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        labeled_a = base.label(
            {
                "org.opencontainers.image.version": "1.0.0",
                "org.opencontainers.image.title": "demo",
            }
        )
        labeled_b = base.label(
            {
                "org.opencontainers.image.title": "demo",
                "org.opencontainers.image.version": "1.0.0",
            }
        )
        labeled_changed = base.label(
            {
                "org.opencontainers.image.title": "demo",
                "org.opencontainers.image.version": "1.0.1",
            }
        )
        assert labeled_a.content_hash(client=None) != base.content_hash(client=None)
        assert labeled_a.content_hash(client=None) == labeled_b.content_hash(client=None)
        assert labeled_a.content_hash(client=None) != labeled_changed.content_hash(client=None)

        # Unlabeled-spec hash pattern for embedding a version label without recursion.
        version_label = f"sha-{base.content_hash(client=None)[:16]}"
        stamped = base.label({"org.opencontainers.image.version": version_label})
        assert (
            f'LABEL org.opencontainers.image.version="{version_label}"' in stamped.to_dockerfile()
        )
        assert stamped.content_hash(client=None) != base.content_hash(client=None)

    def test_label_expand_changes_content_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        literal = base.label({"org.opencontainers.image.revision": "$GIT_SHA"})
        expanded = base.label({"org.opencontainers.image.revision": "$GIT_SHA"}, expand=True)
        assert literal.content_hash(client=None) != expanded.content_hash(client=None)

    def test_deferred_user_creation_changes_content_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        switching = base.user(uid=1000, gid=1000, name="app")
        deferred = base.user(uid=1000, gid=1000, name="app", switch=False)
        assert switching.content_hash(client=None) != deferred.content_hash(client=None)

    def test_system_user_creation_changes_content_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        regular = base.user(uid=999, gid=999, name="app")
        system = base.user(uid=999, gid=999, name="app", system=True)

        assert regular.content_hash(client=None) != system.content_hash(client=None)

    def test_reuse_conflict_policy_changes_content_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        fail_closed = base.user(uid=1000, gid=1000, name="app")
        reused = base.user(uid=1000, gid=1000, name="app", on_conflict="reuse")

        assert fail_closed.content_hash(client=None) != reused.content_hash(client=None)

    def test_user_render_profile_change_updates_dockerfile_and_content_hash(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing DistroProfile user creation must bust the cache on direct and inherited specs."""
        from dataclasses import replace

        from containerspec import distros

        direct = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
            uid=1000, gid=1000, name="app"
        )
        base_stage = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .apt_install("ca-certificates")
            .with_stage("base")
        )
        inherited = ImageSpec.from_stage(base_stage).user(uid=1000, gid=1000, name="app")

        direct_df_before = direct.to_dockerfile()
        direct_hash_before = direct.content_hash(client=None)
        inherited_df_before = inherited.to_dockerfile()
        inherited_hash_before = inherited.content_hash(client=None)

        updated_debian = replace(
            distros.DISTRO_PROFILES["debian"],
            user_add=distros.DISTRO_PROFILES["debian"].user_add + " && true",
        )
        monkeypatch.setitem(distros.DISTRO_PROFILES, "debian", updated_debian)

        assert direct.to_dockerfile() != direct_df_before
        assert direct.content_hash(client=None) != direct_hash_before
        assert inherited.to_dockerfile() != inherited_df_before
        assert inherited.content_hash(client=None) != inherited_hash_before

    def test_add_python_buildkit_hash_tracks_uv_image(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing UV_IMAGE must invalidate the BuildKit cache key and update rendered output."""
        from containerspec import renderers

        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).add_python("3.12")
        df_before = spec.to_dockerfile(buildkit=True)
        hash_before = spec.content_hash(client=None, buildkit=True)

        monkeypatch.setattr(
            renderers,
            "UV_IMAGE",
            "ghcr.io/astral-sh/uv:0.99.0@sha256:" + "a" * 64,
        )

        df_after = spec.to_dockerfile(buildkit=True)
        hash_after = spec.content_hash(client=None, buildkit=True)
        assert "ghcr.io/astral-sh/uv:0.99.0@sha256:" in df_after
        assert df_after != df_before
        assert hash_after != hash_before

    def test_add_python_portable_hash_tracks_ensure_curl_profile(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing DistroProfile.ensure_curl must invalidate the portable add_python cache key."""
        from dataclasses import replace

        from containerspec import distros

        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).add_python("3.12")
        df_before = spec.to_dockerfile(buildkit=False)
        hash_before = spec.content_hash(client=None, buildkit=False)

        updated_debian = replace(
            distros.DISTRO_PROFILES["debian"],
            ensure_curl="apt-get update && apt-get install -y curl",
        )
        monkeypatch.setitem(distros.DISTRO_PROFILES, "debian", updated_debian)

        assert spec.to_dockerfile(buildkit=False) != df_before
        assert spec.content_hash(client=None, buildkit=False) != hash_before

    def test_user_render_identity_tracks_preceding_package_manager_context(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Context-inferred distro switches User rendering and top-level render_sha256."""
        from dataclasses import replace

        from containerspec import distros

        alpine_via_apk = (
            ImageSpec.from_registry("base", pin_digest=False)
            .apk_install("ca-certificates")
            .user(uid=1000, gid=1000, name="app")
        )
        debian_via_apt = (
            ImageSpec.from_registry("base", pin_digest=False)
            .apt_install("ca-certificates")
            .user(uid=1000, gid=1000, name="app")
        )

        assert (
            alpine_via_apk._canonical_payload(client=None)["render_sha256"]
            != debian_via_apt._canonical_payload(client=None)["render_sha256"]
        )

        hash_before = alpine_via_apk.content_hash(client=None)
        updated_alpine = replace(
            distros.DISTRO_PROFILES["alpine"],
            user_add=distros.DISTRO_PROFILES["alpine"].user_add + " && true",
        )
        monkeypatch.setitem(distros.DISTRO_PROFILES, "alpine", updated_alpine)
        assert alpine_via_apk.content_hash(client=None) != hash_before

    @pytest.mark.parametrize(
        ("spec", "match"),
        [
            pytest.param(
                ImageSpec.from_registry("busybox:1.36", pin_digest=False).add_python("3.12"),
                "BusyBox",
                id="busybox-add-python",
            ),
            pytest.param(
                ImageSpec(base="alpine:3.20", pin_digest=False, layers=(Chown("/data"),)),
                "no preceding",
                id="chown-without-user",
            ),
            pytest.param(
                ImageSpec.from_registry("alpine:3.20", pin_digest=False)
                .switch_user("1000:1000")
                .add_python("3.12"),
                "Cannot determine home directory",
                id="numeric-user-without-home",
            ),
            pytest.param(
                ImageSpec(
                    base="app",
                    pin_digest=False,
                    stages=(
                        ImageSpec.from_registry(
                            "debian:bookworm-slim", pin_digest=False
                        ).with_stage("app"),
                    ),
                    stage_name="app",
                ),
                "conflicts with an earlier stage",
                id="duplicate-final-stage-name",
            ),
        ],
    )
    def test_render_time_value_error_propagates_from_content_hash_and_tag(
        self, spec: ImageSpec, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            spec.content_hash(client=None)
        with pytest.raises(ValueError, match=match):
            spec.tag("myapp", client=None)


class TestCopyCanonicalRenderSha256:
    """The canonical render identity must not track the scratch parent a source lives in."""

    def _relocated_file(self, tmp_path: Path) -> tuple[str, str]:
        paths: list[str] = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            (run / "app.py").write_text("print(1)\n")
            paths.append(str(run / "app.py"))
        return paths[0], paths[1]

    def test_render_sha256_ignores_host_parent_while_dockerfile_keeps_it(
        self, tmp_path: Path
    ) -> None:
        """Relocated sources share a cache key; ``to_dockerfile()`` stays caller-faithful."""
        first, second = self._relocated_file(tmp_path)
        spec_1 = ImageSpec.from_registry("base", pin_digest=False).copy(first, "/app/app.py")
        spec_2 = ImageSpec.from_registry("base", pin_digest=False).copy(second, "/app/app.py")

        payload_1 = spec_1._canonical_payload(client=None)
        payload_2 = spec_2._canonical_payload(client=None)
        assert payload_1["render_sha256"] == payload_2["render_sha256"]
        # The raw paths still render as written (this name has no glob characters
        # to escape); build() rewrites them once staged.
        assert f"COPY {first} /app/app.py" in spec_1.to_dockerfile()
        assert f"COPY {second} /app/app.py" in spec_2.to_dockerfile()

    def test_render_sha256_still_tracks_destination_and_chown(self, tmp_path: Path) -> None:
        """Canonicalisation must only drop host parents, never other COPY semantics."""
        src = tmp_path / "app.py"
        src.write_text("print(1)\n")
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.copy(str(src), "/app/app.py")
        other_dest = base.copy(str(src), "/srv/app.py")
        chowned = base.copy(str(src), "/app/app.py", chown="1000:1000")

        render_hashes = {
            spec._canonical_payload(client=None)["render_sha256"]
            for spec in (plain, other_dest, chowned)
        }
        assert len(render_hashes) == 3
        assert len({spec.content_hash(client=None) for spec in (plain, other_dest, chowned)}) == 3

    def test_chmod_spellings_share_one_hash_and_track_the_mode(self, tmp_path: Path) -> None:
        """``755`` and ``0755`` are one mode; a different mode is a different image."""
        src = tmp_path / "app.py"
        src.write_text("print(1)\n")
        base = ImageSpec.from_registry("base", pin_digest=False)
        three_digit = base.copy(str(src), "/app/app.py", chmod="755")
        four_digit = base.copy(str(src), "/app/app.py", chmod="0755")
        private = base.copy(str(src), "/app/app.py", chmod="700")

        assert three_digit.content_hash(client=None) == four_digit.content_hash(client=None)
        assert three_digit.tag("app", client=None) == four_digit.tag("app", client=None)
        assert three_digit.content_hash(client=None) != private.content_hash(client=None)

    def test_context_dir_is_absent_from_the_canonical_payload(self, tmp_path: Path) -> None:
        """The root a source resolved from is staging input, never image identity."""
        specs: list[ImageSpec] = []
        for root_name in ("checkout-1", "checkout-2"):
            root = tmp_path / root_name
            (root / "web").mkdir(parents=True)
            (root / "web" / "index.html").write_text("<h1>same</h1>\n")
            specs.append(
                ImageSpec.from_registry("base", pin_digest=False, context_dir=root).copy(
                    "web", "/srv/web"
                )
            )

        first, second = specs
        assert first._canonical_payload(client=None) == second._canonical_payload(client=None)
        assert first.content_hash(client=None) == second.content_hash(client=None)
        assert first.tag("app", client=None) == second.tag("app", client=None)


class TestStopsignalAndShellHash:
    def test_named_and_numbered_signals_are_distinct_images(self) -> None:
        named = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGTERM")
        numbered = ImageSpec.from_registry("base", pin_digest=False).stopsignal(15)

        assert named.content_hash(client=None) != numbered.content_hash(client=None)
        assert (
            named._canonical_payload(client=None)["render_sha256"]
            != numbered._canonical_payload(client=None)["render_sha256"]
        )

    def test_shell_joins_the_canonical_payload_and_rendered_identity(self) -> None:
        plain = ImageSpec.from_registry("base", pin_digest=False).add_python("3.12")
        custom = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/false"])
            .add_python("3.12")
        )

        custom_payload = custom._canonical_payload(client=None)
        assert custom_payload["layers"][0] == {"type": "shell", "commands": ["/bin/false"]}
        assert custom_payload["layers"][1] == {"type": "add_python", "version": "3.12"}
        assert (
            custom_payload["render_sha256"]
            != plain._canonical_payload(client=None)["render_sha256"]
        )


class TestRunCommandsMountHash:
    def test_mount_order_is_semantic(self) -> None:
        cache = CacheMount("/var/cache/app")
        secret = SecretMount("build_token")
        base = ImageSpec.from_registry("base", pin_digest=False)
        cache_first = base.run_commands("make", mounts=[cache, secret])
        secret_first = base.run_commands("make", mounts=[secret, cache])
        repeated = base.run_commands("make", mounts=[cache, secret])
        single_cache = base.run_commands("make", mounts=[cache])
        duplicated = base.run_commands("make", mounts=[cache, cache])
        unmounted = base.run_commands("make")

        assert cache_first.content_hash(client=None) == repeated.content_hash(client=None)
        assert cache_first.content_hash(client=None) != secret_first.content_hash(client=None)
        assert cache_first.content_hash(client=None) != unmounted.content_hash(client=None)
        # Duplicates are the caller's to make; the layer keeps every mount given.
        assert single_cache.content_hash(client=None) != duplicated.content_hash(client=None)

    def test_portable_hash_degrades_a_cache_mount_instead_of_failing(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "make", mounts=[CacheMount("/var/cache/app")]
        )

        portable = spec.content_hash(client=None, buildkit=False)

        assert len(portable) == 64
        assert "--mount" not in spec.to_dockerfile(buildkit=False)


class TestBindMountHash:
    def _relocated_file(self, tmp_path: Path) -> tuple[str, str]:
        paths: list[str] = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            (run / "uv.lock").write_text("lock = 1\n")
            paths.append(str(run / "uv.lock"))
        return paths[0], paths[1]

    def test_relocated_host_file_shares_one_identity(self, tmp_path: Path) -> None:
        first, second = self._relocated_file(tmp_path)
        base = ImageSpec.from_registry("base", pin_digest=False)
        spec_1 = base.run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=first)]
        )
        spec_2 = base.run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=second)]
        )

        assert spec_1._canonical_payload(client=None) == spec_2._canonical_payload(client=None)
        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert f"source={first}" in spec_1.to_dockerfile()
        assert f"source={second}" in spec_2.to_dockerfile()

    @pytest.mark.parametrize("method", ["run_commands", "run_script"])
    def test_relocated_host_bind_renders_one_comment_identity(
        self, tmp_path: Path, method: str
    ) -> None:
        first, second = self._relocated_file(tmp_path)
        base = ImageSpec.from_registry("base", pin_digest=False)

        def attach(source: str) -> ImageSpec:
            mount = BindMount("/app/uv.lock", source=source)
            if method == "run_commands":
                return base.run_commands("cat /app/uv.lock", mounts=[mount])
            return base.run_script("cat /app/uv.lock\n", mounts=[mount])

        spec_1 = attach(first)
        spec_2 = attach(second)
        render_1 = spec_1._canonical_payload(client=None)["render_sha256"]
        render_2 = spec_2._canonical_payload(client=None)["render_sha256"]

        assert render_1 == render_2
        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        # The layer comment still shows the caller's path in a plain Dockerfile.
        assert f'source="{first}"' in spec_1.to_dockerfile()
        assert f'source="{second}"' in spec_2.to_dockerfile()

    def test_relocated_host_directory_shares_one_identity_across_context_roots(
        self, tmp_path: Path
    ) -> None:
        specs: list[ImageSpec] = []
        for root_name in ("checkout-1", "checkout-2"):
            root = tmp_path / root_name
            (root / "web").mkdir(parents=True)
            (root / "web" / "index.html").write_text("same\n")
            specs.append(
                ImageSpec.from_registry("base", pin_digest=False, context_dir=root).run_commands(
                    "cat /srv/web/index.html", mounts=[BindMount("/srv/web", source="web")]
                )
            )

        first, second = specs
        assert first._canonical_payload(client=None) == second._canonical_payload(client=None)
        assert first.content_hash(client=None) == second.content_hash(client=None)
        assert "context_dir" not in first._canonical_json(client=None)

    def test_content_change_busts_the_hash(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        base = ImageSpec.from_registry("base", pin_digest=False)
        first = base.run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )
        lock.write_text("lock = 2\n")
        second = base.run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )

        assert first.content_hash(client=None) != second.content_hash(client=None)

    def test_missing_host_source_at_attachment_names_the_explicit_hash_escape(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "uv.lock"

        with pytest.raises(FileNotFoundError, match="content_hash="):
            ImageSpec.from_registry("base", pin_digest=False).run_commands(
                "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(missing))]
            )

    def test_rw_and_ignore_change_identity_but_the_default_does_not(self, tmp_path: Path) -> None:
        root = tmp_path / "pkg"
        root.mkdir()
        (root / "mod.py").write_text("x = 1\n")
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.run_commands("ls", mounts=[BindMount("/pkg", source=str(root))])
        writable = base.run_commands("ls", mounts=[BindMount("/pkg", source=str(root), rw=True)])
        filtered = base.run_commands(
            "ls", mounts=[BindMount("/pkg", source=str(root), ignore=("*.pyc",))]
        )

        payloads = [
            spec._canonical_payload(client=None)["layers"][0]
            for spec in (plain, writable, filtered)
        ]
        assert "rw" not in payloads[0]["mounts"][0]
        assert payloads[1]["mounts"][0]["rw"] is True
        assert "ignore" not in payloads[0]["mounts"][0]
        assert payloads[2]["mounts"][0]["ignore"] == ["*.pyc"]
        assert len({spec.content_hash(client=None) for spec in (plain, writable, filtered)}) == 3

    def test_stage_payload_uses_the_stage_name_and_image_digest(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        digest = _sha256_digest("bc")
        spec = ImageSpec.from_registry("base").run_commands(
            "ls",
            mounts=[
                BindMount("/assets", from_stage=stage),
                BindMount("/image", from_image="ghcr.io/acme/assets:1"),
            ],
        )

        payload = spec._canonical_payload(
            client=None,
            resolved_digests={"base": _sha256_digest("de"), "ghcr.io/acme/assets:1": digest},
        )
        mounts = payload["layers"][0]["mounts"]

        assert mounts[0] == {"type": "bind", "target": "/assets", "from_stage": "assets"}
        assert mounts[1]["image_digest"] == digest
        assert "context_dir" not in str(payload)
        assert "auto_hashed" not in str(payload)
        assert "src_hash" not in str(payload)

    def test_unhashed_direct_host_bind_fails_closed_at_hash(self) -> None:
        spec = ImageSpec(
            base="base",
            pin_digest=False,
            layers=(RunCommands(("ls",), (BindMount("/app", source="pkg"),)),),
        )

        with pytest.raises(SpecValidationError, match="no recorded content hash"):
            spec.content_hash(client=None)

    def test_run_script_bind_mount_changes_the_hash(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.run_script("ls\n")
        mounted = base.run_script("ls\n", mounts=[BindMount("/assets", from_stage=stage)])

        assert plain.content_hash(client=None) != mounted.content_hash(client=None)

    def test_bind_only_stage_body_changes_the_root_hash(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        first_stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        second_stage = (
            ImageSpec.from_registry("node:22", pin_digest=False)
            .workdir("/changed")
            .with_stage("assets")
        )
        first = base.run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=first_stage)]
        )
        second = base.run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=second_stage)]
        )

        assert first.content_hash(client=None) != second.content_hash(client=None)


class TestUvSyncHash:
    _BASELINE_CANONICAL_JSON = (
        '{"base": {"ref": "base"}, "layers": [{"type": "uv_sync"}], "pin_digest": false, '
        '"render_sha256": '
        '"1853ab38f276ed60d42c4df8168411c686fb44cf348f49471fa3e2f8a532ae78"}'
    )
    _BASELINE_HASH = "d2c6a98edd8ba623b3ef12d666c2e33280896a8426f42b0e5aa2f4ac2eae53a8"
    _BASELINE_PORTABLE_HASH = "e6e23d53aa7ff65735b862ff3d27f9814a5d945b218debb18b7affecdbbc7334"

    def test_the_cached_sync_keeps_the_released_canonical_payload(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync()

        assert spec._canonical_json(client=None) == self._BASELINE_CANONICAL_JSON

    def test_the_cached_sync_keeps_the_released_hashes(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync()

        assert spec.content_hash(client=None) == self._BASELINE_HASH
        assert spec.content_hash(client=None, buildkit=False) == self._BASELINE_PORTABLE_HASH

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_no_cache_changes_the_identity_in_both_render_modes(self, buildkit: bool) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        cached = base.uv_sync().content_hash(client=None, buildkit=buildkit)
        cached_tag = base.uv_sync().tag("app", client=None, buildkit=buildkit)

        assert base.uv_sync(no_cache=False).content_hash(client=None, buildkit=buildkit) == cached
        assert base.uv_sync(no_cache=True).content_hash(client=None, buildkit=buildkit) != cached
        assert base.uv_sync(no_cache=False).tag("app", client=None, buildkit=buildkit) == cached_tag
        assert base.uv_sync(no_cache=True).tag("app", client=None, buildkit=buildkit) != cached_tag

    def test_the_uncached_fluent_layer_matches_direct_construction(self) -> None:
        fluent = ImageSpec.from_registry("base", pin_digest=False).uv_sync(no_cache=True)
        direct = ImageSpec(base="base", pin_digest=False, layers=(UvSync(no_cache=True),))

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    def test_the_frozen_layer_and_the_fluent_method_share_one_identity(self) -> None:
        fluent = ImageSpec.from_registry("base", pin_digest=False).uv_sync(frozen=True)
        direct = ImageSpec(base="base", pin_digest=False, layers=(UvSync(frozen=True),))

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    @pytest.mark.parametrize(
        "configure",
        [
            pytest.param(lambda spec, names: spec.uv_sync(group=names), id="group"),
            pytest.param(lambda spec, names: spec.uv_sync(only_group=names), id="only-group"),
            pytest.param(lambda spec, names: spec.uv_sync(no_group=names), id="no-group"),
            pytest.param(lambda spec, names: spec.uv_sync(extra=names), id="extra"),
        ],
    )
    def test_selection_order_and_duplicates_share_one_identity(
        self,
        configure: Callable[[ImageSpec, tuple[str, ...]], ImageSpec],
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        reordered = configure(base, ("test", "dev", "test"))
        canonical = configure(base, ("dev", "test"))

        assert reordered.content_hash(client=None) == canonical.content_hash(client=None)

    def test_workspace_package_order_and_duplicates_share_one_identity(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        reordered = base.uv_sync(package=("member-b", "member-a", "member-b"))
        canonical = base.uv_sync(package=("member-a", "member-b"))

        assert reordered.content_hash(client=None) == canonical.content_hash(client=None)
        assert reordered.to_dockerfile() == canonical.to_dockerfile()

    def test_workspace_selection_changes_the_identity(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        hashes = {
            base.uv_sync().content_hash(client=None),
            base.uv_sync(package="member-a").content_hash(client=None),
            base.uv_sync(package=("member-a", "member-b")).content_hash(client=None),
            base.uv_sync(all_packages=True).content_hash(client=None),
        }

        assert len(hashes) == 4

    def test_the_default_workspace_selection_keeps_the_released_hashes(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        assert (
            base.uv_sync(package=None, all_packages=False).content_hash(client=None)
            == self._BASELINE_HASH
        )
        assert (
            base.uv_sync(package=[], all_packages=False).content_hash(client=None)
            == self._BASELINE_HASH
        )
        assert (
            base.uv_sync(package=(), all_packages=False).content_hash(client=None, buildkit=False)
            == self._BASELINE_PORTABLE_HASH
        )

    def test_the_lockfile_states_are_distinct_images(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        hashes = {
            base.uv_sync().content_hash(client=None),
            base.uv_sync(locked=False).content_hash(client=None),
            base.uv_sync(frozen=True).content_hash(client=None),
        }

        assert len(hashes) == 3

    def test_mounts_and_selections_change_the_identity(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        plain = base.uv_sync()

        assert plain.content_hash(client=None) != base.uv_sync(no_dev=True).content_hash(
            client=None
        )
        assert plain.content_hash(client=None) != base.uv_sync(
            mounts=[CacheMount("/var/cache/build")]
        ).content_hash(client=None)

    def test_portable_hash_degrades_the_cache_mount_instead_of_failing(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_sync()

        portable = spec.content_hash(client=None, buildkit=False)

        assert len(portable) == 64
        assert portable != spec.content_hash(client=None)
        assert "--no-cache" in spec.to_dockerfile(buildkit=False)


class TestPnpmSetupHash:
    def test_the_direct_layer_and_the_fluent_method_share_one_identity(self) -> None:
        fluent = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup("9.12.3")
        direct = ImageSpec(base="node:22-slim", pin_digest=False, layers=(PnpmSetup("9.12.3"),))

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    def test_the_release_pin_changes_the_identity(self) -> None:
        base = ImageSpec.from_registry("node:22-slim", pin_digest=False)

        assert base.pnpm_setup().content_hash(client=None) != base.pnpm_setup(
            "9.12.3"
        ).content_hash(client=None)

    def test_the_direct_manifest_layer_and_the_fluent_method_share_one_identity(self) -> None:
        fluent = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_setup(
            package_json="/app/package.json"
        )
        direct = ImageSpec(
            base="node:22-slim",
            pin_digest=False,
            layers=(PnpmSetup(package_json="/app/package.json"),),
        )

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            pytest.param("//app/./package.json", "/app/package.json", id="absolute"),
            pytest.param("./package.json", "package.json", id="workdir-relative"),
        ],
    )
    def test_equivalent_manifest_spellings_share_one_identity(
        self, first: str, second: str
    ) -> None:
        base = ImageSpec.from_registry("node:22-slim", pin_digest=False)

        assert base.pnpm_setup(package_json=first).content_hash(client=None) == base.pnpm_setup(
            package_json=second
        ).content_hash(client=None)
        assert (
            base.pnpm_setup(package_json=first).to_dockerfile()
            == base.pnpm_setup(package_json=second).to_dockerfile()
        )

    def test_the_manifest_and_an_explicit_release_differ(self) -> None:
        base = ImageSpec.from_registry("node:22-slim", pin_digest=False)

        assert base.pnpm_setup(package_json="/app/package.json").content_hash(
            client=None
        ) != base.pnpm_setup("9.12.3").content_hash(client=None)


class TestQuietPnpmBootstrapHash:
    """The quiet bootstrap flags reach ``pnpm_setup`` and ``pnpm_install`` only."""

    _BASE = ImageSpec.from_registry("node:22-slim", pin_digest=False)

    def test_the_quiet_bootstrap_moves_the_setup_identity(self) -> None:
        assert (
            self._BASE.pnpm_setup().content_hash(client=None)
            == "c8f6abc56b8b82ecc7a352fec718f34fed72e28411fb3b0237f9a09bf9c7ea2c"
        )
        assert (
            self._BASE.pnpm_setup("9.12.3").content_hash(client=None)
            == "ef7678c7b0253e27d6a0c791171b592a26619f274270ab394fdc96481460ff42"
        )

    def test_the_quiet_bootstrap_moves_the_pnpm_install_identity(self) -> None:
        assert (
            self._BASE.pnpm_install("react").content_hash(client=None)
            == "eb7438f98f0a379323a1b815fedf130d4d06c3300ca672839a56d77a81843adb"
        )

    def test_npm_and_yarn_layers_keep_their_identities(self) -> None:
        assert (
            self._BASE.npm_install("typescript").content_hash(client=None)
            == "af1a89fefc628e52c239548c58e47e8e17b33e22810af6c871c2a06e213d77e1"
        )
        assert (
            self._BASE.yarn_install("eslint").content_hash(client=None)
            == "c7c6d447949ad62338c924207bd09c0153182089a68f7d017b40138a7c9989ee"
        )


class TestPnpmInstallLockfileHash:
    def test_the_direct_layer_and_the_fluent_method_share_one_identity(self) -> None:
        fluent = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            frozen_lockfile=False, prod=True
        )
        direct = ImageSpec(
            base="node:22-slim",
            pin_digest=False,
            layers=(PnpmInstallLockfile(frozen_lockfile=False, prod=True),),
        )

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    def test_an_explicit_store_dir_shares_one_identity_with_the_fluent_method(self) -> None:
        fluent = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
            store_dir="//pnpm/./store"
        )
        direct = ImageSpec(
            base="node:22-slim",
            pin_digest=False,
            layers=(PnpmInstallLockfile(store_dir="/pnpm/store"),),
        )

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    def test_an_env_xdg_cache_home_shares_one_identity_with_the_fluent_method(self) -> None:
        fluent = (
            ImageSpec.from_registry("node:22-slim", pin_digest=False)
            .env({"XDG_CACHE_HOME": "/cache/xdg"})
            .pnpm_install_lockfile(prod=True)
        )
        direct = ImageSpec(
            base="node:22-slim",
            pin_digest=False,
            layers=(
                Env({"XDG_CACHE_HOME": "/cache/xdg"}),
                PnpmInstallLockfile(prod=True),
            ),
        )

        assert fluent.content_hash(client=None) == direct.content_hash(client=None)
        assert fluent.to_dockerfile() == direct.to_dockerfile()

    def test_default_store_hashes_stay_locked_to_the_release(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile()

        # BuildKit's rendered command mounts the store and pnpm's metadata cache
        # and includes --config.enable-global-virtual-store=false alongside the
        # mounted --store-dir, while portable mode renders no mount and keeps its
        # prior hash unchanged.
        assert spec.content_hash(client=None) == (
            "639d8019f26e3313906fdbb7b169f6518d69a2ae797798e460442a77af9c6c41"
        )
        assert spec.content_hash(client=None, buildkit=False) == (
            "c15f42c9327c18206dee3857d7c29b12731ed732c335cdc1cefb38681e69c54c"
        )

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_equivalent_store_dir_spellings_share_one_identity(self, buildkit: bool) -> None:
        def hash_of(store_dir: str) -> str:
            spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile(
                store_dir=store_dir
            )
            return spec.content_hash(client=None, buildkit=buildkit)

        canonical = hash_of("/pnpm/store")

        assert hash_of("/pnpm/store/") == canonical
        assert hash_of("//pnpm/./store") == canonical
        assert hash_of("/pnpm/other/store") != canonical

    @pytest.mark.parametrize(
        "configure",
        [
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(frozen_lockfile=False),
                id="editable-lockfile",
            ),
            pytest.param(lambda spec: spec.pnpm_install_lockfile(prod=True), id="prod"),
            pytest.param(lambda spec: spec.pnpm_install_lockfile(offline=True), id="offline"),
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(ignore_scripts=True),
                id="ignore-scripts",
            ),
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(store_dir="/pnpm/store"),
                id="store-dir",
            ),
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(mounts=[CacheMount("/var/cache/build")]),
                id="cache-mount",
            ),
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(
                    mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")]
                ),
                id="bind-mount",
            ),
            pytest.param(
                lambda spec: spec.pnpm_install_lockfile(mounts=[SecretMount("npm_token")]),
                id="secret-mount",
            ),
        ],
    )
    def test_every_option_changes_the_identity(
        self, configure: Callable[[ImageSpec], ImageSpec]
    ) -> None:
        base = ImageSpec.from_registry("node:22-slim", pin_digest=False)

        assert base.pnpm_install_lockfile().content_hash(client=None) != configure(
            base
        ).content_hash(client=None)

    def test_portable_hash_degrades_the_store_mount_instead_of_failing(self) -> None:
        spec = ImageSpec.from_registry("node:22-slim", pin_digest=False).pnpm_install_lockfile()

        portable = spec.content_hash(client=None, buildkit=False)

        assert len(portable) == 64
        assert portable != spec.content_hash(client=None)
        assert "--store-dir" not in spec.to_dockerfile(buildkit=False)


class TestRunScriptHash:
    """``run_script()`` identity: canonical body, explicit interpreter, and gating."""

    def test_trailing_newline_spellings_share_one_hash_and_payload(self) -> None:
        without_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi")
        with_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi\n")

        assert without_newline._canonical_payload(client=None) == with_newline._canonical_payload(
            client=None
        )
        assert without_newline.content_hash(client=None) == with_newline.content_hash(client=None)

    def test_explicit_shell_changes_the_rendered_identity(self) -> None:
        active_shell = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi\n")
        explicit_shell = ImageSpec.from_registry(  # noqa: S604  # interpreter argv, not a subprocess shell
            "base", pin_digest=False
        ).run_script("echo hi\n", shell="bash")

        assert (
            active_shell._canonical_payload(client=None)["render_sha256"]
            != explicit_shell._canonical_payload(client=None)["render_sha256"]
        )
        assert active_shell.content_hash(client=None) != explicit_shell.content_hash(client=None)

    def test_portable_hash_degrades_a_cache_mount_instead_of_failing(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "make\n", mounts=[CacheMount("/var/cache/app")]
        )

        portable = spec.content_hash(client=None, buildkit=False)

        assert len(portable) == 64
        assert "--mount" not in spec.to_dockerfile(buildkit=False)

    @pytest.mark.parametrize(
        "spec_factory",
        [
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=False).run_script(
                    "#!/usr/bin/env python3\nprint('hi')\n"
                ),
                id="shebang",
            ),
            pytest.param(
                lambda: ImageSpec.from_registry("base", pin_digest=False).run_script(
                    "make\n", mounts=[SecretMount("build_token")]
                ),
                id="secret-mount",
            ),
        ],
    )
    def test_portable_identity_fails_closed(self, spec_factory: Callable[[], ImageSpec]) -> None:
        spec = spec_factory()

        with pytest.raises(ValueError, match="requires BuildKit"):
            spec.content_hash(client=None, buildkit=False)
        with pytest.raises(ValueError, match="requires BuildKit"):
            spec.tag("app", client=None, buildkit=False)

    def test_portable_identity_fails_closed_for_copy_parents_before_registry_work(self) -> None:
        """A parents copy fails closed before any digest lookup, not inside rendering."""
        spec = ImageSpec.from_registry("base").copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )
        client = MagicMock()
        client.images.get_registry_data.side_effect = RuntimeError("registry unavailable")

        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            spec.content_hash(client=client, buildkit=False)
        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            spec.tag("app", client=client, buildkit=False)
        client.images.get_registry_data.assert_not_called()

    def test_buildkit_identity_is_available_for_shebang_and_secret_mounts(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "#!/usr/bin/env python3\nprint('hi')\n", mounts=[SecretMount("build_token")]
        )

        assert len(spec.content_hash(client=None)) == 64
        assert spec.tag("app", client=None).startswith("app:sha-")


class TestMountBearingLayerPayloadAndHash:
    """Mount serialization and hashing behave identically across every mount-bearing layer."""

    @pytest.mark.parametrize(
        ("make_spec", "make_layer"),
        [
            pytest.param(
                lambda mounts: ImageSpec.from_registry("base", pin_digest=False).run_commands(
                    "echo hi", mounts=mounts
                ),
                lambda mounts: RunCommands(("echo hi",), mounts=mounts),
                id="run_commands",
            ),
            pytest.param(
                lambda mounts: ImageSpec.from_registry("base", pin_digest=False).run_script(
                    "echo hi\n", mounts=mounts
                ),
                lambda mounts: RunScript("echo hi\n", mounts=mounts),
                id="run_script",
            ),
            pytest.param(
                lambda mounts: ImageSpec.from_registry("base", pin_digest=False).uv_sync(
                    mounts=mounts
                ),
                lambda mounts: UvSync(mounts=mounts),
                id="uv_sync",
            ),
            pytest.param(
                lambda mounts: ImageSpec.from_registry(
                    "base", pin_digest=False
                ).pnpm_install_lockfile(mounts=mounts),
                lambda mounts: PnpmInstallLockfile(mounts=mounts),
                id="pnpm_install_lockfile",
            ),
        ],
    )
    def test_mounts_serialize_and_hash_identically_across_layer_types(
        self,
        make_spec: Callable[[tuple[RunMount, ...]], ImageSpec],
        make_layer: Callable[[tuple[RunMount, ...]], AnyLayer],
    ) -> None:
        digest = _sha256_digest("42")
        locked_cache = (CacheMount("/var/cache/shared"),)
        shared_cache = (CacheMount("/var/cache/shared", sharing="shared"),)
        image_bind = (BindMount("/assets", from_image="ghcr.io/acme/assets:1"),)

        assert "mounts" not in layer_payload(make_layer(()))
        assert layer_payload(make_layer(locked_cache))["mounts"] == [
            {"type": "cache", "target": "/var/cache/shared", "sharing": "locked"}
        ]
        assert layer_payload(make_layer(shared_cache))["mounts"] == [
            {"type": "cache", "target": "/var/cache/shared", "sharing": "shared"}
        ]
        assert layer_payload(
            make_layer(image_bind),
            resolved_digests={"ghcr.io/acme/assets:1": digest},
            pin_digest=True,
        )["mounts"] == [
            {
                "type": "bind",
                "target": "/assets",
                "from_image": "ghcr.io/acme/assets:1",
                "image_digest": digest,
            }
        ]

        unmounted_hash = make_spec(()).content_hash(client=None)
        locked_hash = make_spec(locked_cache).content_hash(client=None)
        shared_hash = make_spec(shared_cache).content_hash(client=None)
        bind_hash = make_spec(image_bind).content_hash(client=None)
        assert len({unmounted_hash, locked_hash, shared_hash, bind_hash}) == 4


class TestPresentationOnlyFormattingHash:
    """``header=``/``comments=`` shape the rendered text and never the identity."""

    @staticmethod
    def _spec() -> ImageSpec:
        return (
            ImageSpec.from_registry("base", pin_digest=False)
            .stopsignal("SIGTERM")
            .run_script("echo hi\n")
        )

    @pytest.mark.parametrize(
        ("header", "comments"),
        [
            pytest.param(None, False, id="comments-off"),
            pytest.param("DO NOT EDIT", False, id="header-and-comments-off"),
            pytest.param(["DO NOT EDIT", "Owner: platform"], True, id="header-only"),
        ],
    )
    def test_options_change_only_the_rendered_text(
        self, header: str | list[str] | None, comments: bool
    ) -> None:
        spec = self._spec()
        baseline_hash = spec.content_hash(client=None)
        baseline_json = spec._canonical_json(client=None)
        baseline_render_sha = spec._canonical_payload(client=None)["render_sha256"]
        baseline_tag = spec.tag("app", client=None)

        rendered = spec.to_dockerfile(header=header, comments=comments)

        assert rendered != spec.to_dockerfile()
        assert spec.content_hash(client=None) == baseline_hash
        assert spec._canonical_json(client=None) == baseline_json
        assert spec._canonical_payload(client=None)["render_sha256"] == baseline_render_sha
        assert spec.tag("app", client=None) == baseline_tag

    def test_multistage_identity_and_stage_hashes_ignore_presentation_options(self) -> None:
        builder = (
            ImageSpec.from_registry("base", pin_digest=False)
            .stopsignal("SIGTERM")
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            builder, "/a", "/a"
        )
        baseline_json = spec._canonical_json(client=None)
        baseline_hash = spec.content_hash(client=None)

        rendered = spec.to_dockerfile(header=["DO NOT EDIT", "Owner: platform"], comments=False)

        assert "# Owner: platform" in rendered
        assert "# stopsignal" not in rendered
        assert spec._canonical_json(client=None) == baseline_json
        assert spec.content_hash(client=None) == baseline_hash

    @pytest.mark.parametrize(
        ("stage_comment", "instruction_comment"),
        [
            pytest.param("Stage rationale.", None, id="stage-comment"),
            pytest.param(None, ["Step rationale.", "Second line."], id="instruction-comment"),
            pytest.param("Stage rationale.", "Step rationale.", id="stage-and-instruction"),
            pytest.param("Edited rationale.", "Other step reason.", id="edited-comments"),
        ],
    )
    def test_stage_and_instruction_comments_change_only_the_rendered_text(
        self, stage_comment: str | None, instruction_comment: str | list[str] | None
    ) -> None:
        plain = self._spec()
        commented = ImageSpec.from_registry(
            "base", pin_digest=False, comment=stage_comment
        ).stopsignal("SIGTERM")
        if instruction_comment is not None:
            commented = commented.comment(instruction_comment)
        commented = commented.run_script("echo hi\n")
        baseline_json = plain._canonical_json(client=None)
        baseline_render_sha = plain._canonical_payload(client=None)["render_sha256"]

        assert commented.to_dockerfile() != plain.to_dockerfile()
        assert commented._canonical_json(client=None) == baseline_json
        assert commented._canonical_payload(client=None)["render_sha256"] == baseline_render_sha
        assert commented.content_hash(client=None) == plain.content_hash(client=None)
        assert commented.tag("app", client=None) == plain.tag("app", client=None)

    def test_a_composed_target_stage_comment_does_not_change_its_identity(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False).with_stage("base")
        api = (
            ImageSpec.from_stage(base, comment="API target.")
            .run_commands("echo api")
            .with_stage("api")
        )
        plain = ImageSpec.from_stage(base).run_commands("echo api")

        df = DockerfileSpec.from_stages(api)

        assert "# API target." in df.to_dockerfile()
        assert df.stage("api").spec.content_hash(client=None) == plain.content_hash(client=None)
        assert df.stage("api").spec.tag("app", client=None) == plain.tag("app", client=None)

    def test_upstream_and_downstream_stage_and_instruction_comments_leave_composed_identity_unchanged(
        self,
    ) -> None:
        def compose(
            *,
            builder_stage_comment: str | None = None,
            builder_instruction_comment: str | None = None,
            runtime_stage_comment: str | None = None,
            runtime_instruction_comment: str | None = None,
        ) -> DockerfileSpec:
            builder = ImageSpec.from_registry(
                "alpine:3.20", pin_digest=False, comment=builder_stage_comment
            )
            if builder_instruction_comment is not None:
                builder = builder.comment(builder_instruction_comment)
            builder_stage = builder.run_commands("mkdir -p /out/apps/app1").with_stage("builder")

            runtime = ImageSpec.from_registry(
                "alpine:3.20", pin_digest=False, comment=runtime_stage_comment
            ).arg("APP")
            if runtime_instruction_comment is not None:
                runtime = runtime.comment(runtime_instruction_comment)
            runtime_stage = (
                runtime.copy_from_stage(
                    builder_stage, "/out/apps/$APP/hello.txt", "/srv/", expand=True
                )
                .entrypoint([])
                .with_stage("runtime")
            )
            return DockerfileSpec.from_stages(runtime_stage, global_args=[Arg("APP", "app1")])

        plain_df = compose()
        commented_df = compose(
            builder_stage_comment="Builder rationale.",
            builder_instruction_comment="Stage workspace preparation.",
            runtime_stage_comment="Runtime rationale.",
            runtime_instruction_comment="Expanded copy rationale.",
        )
        edited_df = compose(
            builder_stage_comment="Edited builder rationale.",
            builder_instruction_comment="Edited preparation step.",
            runtime_stage_comment="Edited runtime rationale.",
            runtime_instruction_comment="Edited copy rationale.",
        )

        assert plain_df.to_dockerfile(comments=False) != commented_df.to_dockerfile(comments=False)
        assert commented_df.to_dockerfile(comments=False) != edited_df.to_dockerfile(comments=False)

        plain = plain_df.stage("runtime").spec
        commented = commented_df.stage("runtime").spec
        edited = edited_df.stage("runtime").spec

        plain_payload = plain._canonical_payload(client=None)
        for variant in (commented, edited):
            variant_payload = variant._canonical_payload(client=None)
            assert variant._canonical_json(client=None) == plain._canonical_json(client=None)
            assert variant_payload["stages"] == plain_payload["stages"]
            assert variant_payload["render_sha256"] == plain_payload["render_sha256"]
            assert variant.content_hash(client=None) == plain.content_hash(client=None)
            assert variant.tag("app", client=None) == plain.tag("app", client=None)


class TestAddPythonUvPinHash:
    _PINNED_BASE = "base@sha256:" + "0" * 64
    _UV_REF = "ghcr.io/astral-sh/uv:0.14.0"

    def _spec(self, *, pin_digest: bool = True) -> ImageSpec:
        return ImageSpec.from_registry(self._PINNED_BASE, pin_digest=pin_digest).add_python(
            "3.12", uv_version="0.14.0"
        )

    def test_tag_only_uv_version_resolves_digest_into_payload(self) -> None:
        uv_digest = "sha256:" + "11" * 32
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=uv_digest)

        payload = self._spec()._canonical_payload(client=client)
        layer = next(entry for entry in payload["layers"] if entry["type"] == "add_python")

        assert layer == {
            "type": "add_python",
            "version": "3.12",
            "uv_version": "0.14.0",
            "uv_digest": uv_digest,
        }
        client.images.get_registry_data.assert_called_once_with(self._UV_REF)

    @pytest.mark.asyncio
    async def test_explicit_and_resolved_uv_digest_share_the_cache_key(self) -> None:
        """The same rendered reference must hash the same however its digest was pinned."""
        uv_digest = "sha256:" + "11" * 32
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=uv_digest)
        resolved = self._spec()
        explicit = ImageSpec.from_registry(self._PINNED_BASE, pin_digest=True).add_python(
            "3.12", uv_version="0.14.0", uv_digest=uv_digest
        )

        resolved_digests = await resolved.resolve_digests(client=client)
        assert resolved.content_hash(client=client) == explicit.content_hash(client=client)
        assert resolved.content_hash(resolved_digests=resolved_digests) == explicit.content_hash(
            client=None
        )
        assert resolved.tag("warden/test", client=client) == explicit.tag(
            "warden/test", client=client
        )
        assert resolved.to_dockerfile(resolved_digests=resolved_digests) == explicit.to_dockerfile()

    @pytest.mark.asyncio
    async def test_to_dockerfile_pins_resolved_uv_digest(self) -> None:
        uv_digest = "sha256:" + "11" * 32
        client = MagicMock()
        client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=uv_digest)

        spec = self._spec()
        resolved_digests = await spec.resolve_digests(client=client)
        df = spec.to_dockerfile(resolved_digests=resolved_digests)

        assert f"COPY --from={self._UV_REF}@{uv_digest} /uv /uvx /bin/" in df

    def test_resolved_uv_digest_changes_content_hash(self) -> None:
        def _client(uv_digest: str) -> MagicMock:
            client = MagicMock()
            client.images.get_registry_data.side_effect = lambda ref: MagicMock(id=uv_digest)
            return client

        first = self._spec().content_hash(client=_client("sha256:" + "11" * 32))
        second = self._spec().content_hash(client=_client("sha256:" + "22" * 32))

        assert first != second

    def test_pin_digest_false_skips_uv_registry_lookup(self) -> None:
        client = MagicMock()

        self._spec(pin_digest=False).content_hash(client=client)

        client.images.get_registry_data.assert_not_called()

    def test_explicit_uv_digest_skips_uv_registry_lookup(self) -> None:
        client = MagicMock()
        spec = ImageSpec.from_registry(self._PINNED_BASE, pin_digest=True).add_python(
            "3.12", uv_version="0.14.0", uv_digest="a" * 64
        )

        spec.content_hash(client=client)

        client.images.get_registry_data.assert_not_called()

    def test_offline_tag_only_uv_version_warns_pin_digest_skipped_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = self._spec()

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            content_hash = spec.content_hash(client=None)

        assert len(content_hash) == 64
        assert "COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /uvx /bin/" in spec.to_dockerfile()
        skipped = [
            record
            for record in caplog.records
            if record.message == "containerspec.hash.pin_digest_skipped"
        ]
        assert len(skipped) == 1

    def test_equivalent_digest_spellings_share_a_cache_key(self) -> None:
        bare = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0", uv_digest="AB" * 32
        )
        prefixed = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0", uv_digest="sha256:" + "ab" * 32
        )

        assert bare.content_hash(client=None) == prefixed.content_hash(client=None)

    def test_custom_uv_version_fails_closed_without_buildkit(self) -> None:
        spec = ImageSpec.from_registry("base").add_python("3.12", uv_version="0.14.0")
        client = MagicMock()
        client.images.get_registry_data.side_effect = RuntimeError("registry unavailable")

        with pytest.raises(ValueError, match="requires BuildKit"):
            spec.content_hash(client=client, buildkit=False)
        with pytest.raises(ValueError, match="requires BuildKit"):
            spec.tag("warden/test", client=client, buildkit=False)
        client.images.get_registry_data.assert_not_called()


class TestRootInvocationIdentity:
    """Build-invocation inputs (build_args/platform/syntax) shape only the root identity."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("httpx")

    @pytest.mark.parametrize(
        "kwargs",
        [
            pytest.param({"build_args": None}, id="build-args-none"),
            pytest.param({"build_args": {}}, id="build-args-empty"),
            pytest.param({"platform": None}, id="platform-none"),
            pytest.param({"syntax": "docker/dockerfile:1.7"}, id="default-syntax"),
        ],
    )
    def test_default_invocation_values_keep_payload_and_hash_byte_identical(
        self, kwargs: dict[str, Any]
    ) -> None:
        spec = self._spec()
        baseline_payload = spec._canonical_json(client=None)
        baseline_hash = spec.content_hash(client=None)

        assert spec._canonical_json(client=None, **kwargs) == baseline_payload
        assert spec.content_hash(client=None, **kwargs) == baseline_hash

    def test_build_args_change_root_identity_through_sorted_sha256_fingerprints(
        self,
    ) -> None:
        spec = self._spec()
        secret = "s3cr3t-build-value"
        baseline = spec.content_hash(client=None)

        payload = spec._canonical_payload(client=None, build_args={"ZED": "2", "ALPHA": secret})
        assert payload["build_args"] == {
            "ALPHA": f"sha256:{hashlib.sha256(secret.encode()).hexdigest()}",
            "ZED": f"sha256:{hashlib.sha256(b'2').hexdigest()}",
        }
        canonical = spec._canonical_json(client=None, build_args={"ZED": "2", "ALPHA": secret})
        assert secret not in canonical
        assert spec.content_hash(client=None, build_args={"ZED": "2", "ALPHA": secret}) != baseline
        assert spec.content_hash(
            client=None, build_args={"ALPHA": secret, "ZED": "2"}
        ) == spec.content_hash(client=None, build_args={"ZED": "2", "ALPHA": secret})

    def test_platform_changes_root_identity_and_is_preserved_verbatim(self) -> None:
        spec = self._spec()
        payload = spec._canonical_payload(client=None, platform="linux/arm64/v8")

        assert payload["platform"] == "linux/arm64/v8"
        assert spec.content_hash(client=None, platform="linux/arm64/v8") != spec.content_hash(
            client=None
        )

    @pytest.mark.parametrize("multistage", [False, True], ids=["single-stage", "multi-stage"])
    def test_syntax_changes_root_render_sha256_and_tag_in_buildkit_mode(
        self, multistage: bool
    ) -> None:
        spec = self._spec()
        if multistage:
            builder = (
                ImageSpec.from_registry("alpine:3.20", pin_digest=False)
                .run_commands("true")
                .with_stage("builder")
            )
            spec = spec.copy_from_stage(builder, "/out", "/out")
        baseline_payload = spec._canonical_payload(client=None)
        baseline_hash = spec.content_hash(client=None)
        baseline_tag = spec.tag("app", client=None)

        for syntax in (None, "docker/dockerfile:1.10"):
            payload = spec._canonical_payload(client=None, syntax=syntax)
            assert payload["render_sha256"] != baseline_payload["render_sha256"]
            assert spec.content_hash(client=None, syntax=syntax) != baseline_hash
            assert spec.tag("app", client=None, syntax=syntax) != baseline_tag

    def test_portable_hashes_stay_syntax_neutral(self) -> None:
        spec = self._spec()
        baseline_hash = spec.content_hash(client=None, buildkit=False)
        baseline_tag = spec.tag("app", client=None, buildkit=False)

        for syntax in (None, "docker/dockerfile:1.10"):
            assert spec.content_hash(client=None, buildkit=False, syntax=syntax) == baseline_hash
            assert spec.tag("app", client=None, buildkit=False, syntax=syntax) == baseline_tag

    def test_nested_stage_hashes_stay_invocation_independent(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .pip_install("httpx")
            .with_stage("builder")
        )
        spec = ImageSpec.from_stage(builder).workdir("/app")
        baseline = spec._canonical_payload(client=None)

        invocation = spec._canonical_payload(
            client=None,
            build_args={"BUILD_TOKEN": "fingerprinted-elsewhere"},
            platform="linux/amd64",
            syntax=None,
        )

        assert baseline["stages"]
        assert invocation["stages"] == baseline["stages"]

    def test_an_omitted_syntax_promotes_to_the_frontend_copy_parents_requires(self) -> None:
        """The default hash describes the promoted Dockerfile, not the stale default."""
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        assert spec.content_hash(client=None) == spec.content_hash(
            client=None, syntax="docker/dockerfile:1.20"
        )
        assert spec.tag("app", client=None) == spec.tag(
            "app", client=None, syntax="docker/dockerfile:1.20"
        )

    @pytest.mark.parametrize(
        "syntax",
        ["docker/dockerfile:1.7", None],
        ids=["explicit-default", "omitted-directive"],
    )
    def test_an_explicit_syntax_keeps_the_identity_the_promotion_would_change(
        self, syntax: str | None
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        assert spec.content_hash(client=None, syntax=syntax) != spec.content_hash(client=None)

    def test_invalid_invocation_inputs_are_rejected_before_hashing(self) -> None:
        spec = self._spec()

        with pytest.raises(TypeError, match="build_args"):
            spec.content_hash(client=None, build_args=["A=1"])  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="build arg 'TOKEN'"):
            spec.content_hash(client=None, build_args={"TOKEN": "line\nbreak"})
        with pytest.raises(ValueError, match="platform"):
            spec.tag("app", client=None, platform="linux")

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_invalid_syntax_is_rejected_in_both_rendering_modes(self, buildkit: bool) -> None:
        spec = self._spec()

        with pytest.raises(ValueError, match="syntax"):
            spec.content_hash(
                client=None, buildkit=buildkit, syntax="docker/dockerfile:1.7\nUSER x"
            )
        with pytest.raises(ValueError, match="syntax"):
            spec.tag("app", client=None, buildkit=buildkit, syntax="  ")


class TestTargetStageIdentity:
    """A targeted identity is exactly the selected stage's standalone identity."""

    @staticmethod
    def _runtime(*, builder: StageSpec, worker: StageSpec) -> ImageSpec:
        return (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False, stage_name="runtime")
            .copy_from_stage(builder, "/build/app", "/app/app")
            .copy_from_stage(worker, "/worker", "/worker")
            .workdir("/app")
        )

    @classmethod
    def _pipeline(cls) -> tuple[ImageSpec, StageSpec, StageSpec, StageSpec]:
        """A runtime image plus its ``tools``, ``builder``, and sibling ``worker`` stages."""
        tools = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("curl")
            .with_stage("tools")
        )
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_stage(tools, "/usr/bin/curl", "/usr/local/bin/curl")
            .with_stage("builder")
        )
        worker = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .apk_install("bash")
            .with_stage("worker")
        )
        return cls._runtime(builder=builder, worker=worker), tools, builder, worker

    @classmethod
    def _multistage(cls) -> ImageSpec:
        return cls._pipeline()[0]

    def test_untargeted_identity_is_unchanged_by_the_target_surface(self) -> None:
        spec = self._multistage()

        assert spec._canonical_payload(client=None, target_stage=None) == (
            spec._canonical_payload(client=None)
        )
        assert "target_stage" not in spec._canonical_payload(client=None)
        assert spec.content_hash(client=None, target_stage=None) == spec.content_hash(client=None)
        assert spec.tag("app", client=None, target_stage=None) == spec.tag("app", client=None)

    def test_targeting_a_stage_matches_hashing_that_stage_standalone(self) -> None:
        spec, tools, builder, _ = self._pipeline()

        assert spec._canonical_payload(client=None, target_stage="builder") == (
            builder.spec._canonical_payload(client=None)
        )
        assert spec.content_hash(client=None, target_stage="builder") == builder.spec.content_hash(
            client=None
        )
        assert spec.tag("app", client=None, target_stage="builder") == builder.spec.tag(
            "app", client=None
        )
        assert spec.content_hash(client=None, target_stage="tools") == tools.spec.content_hash(
            client=None
        )

    def test_targeting_the_root_stage_name_matches_the_untargeted_build(self) -> None:
        spec = self._multistage()

        assert spec._canonical_payload(client=None, target_stage="runtime") == (
            spec._canonical_payload(client=None)
        )
        assert spec.content_hash(client=None, target_stage="runtime") == spec.content_hash(
            client=None
        )
        assert spec.tag("app", client=None, target_stage="runtime") == spec.tag("app", client=None)

    def test_downstream_and_sibling_edits_leave_an_upstream_target_unchanged(self) -> None:
        _, _, builder, worker = self._pipeline()
        baseline = self._runtime(builder=builder, worker=worker)
        expected_hash = baseline.content_hash(client=None, target_stage="builder")
        expected_tag = baseline.tag("app", client=None, target_stage="builder")

        downstream_edit = baseline.workdir("/srv")
        sibling_edit = self._runtime(
            builder=builder, worker=worker.spec.apk_install("git").with_stage("worker")
        )

        assert downstream_edit.content_hash(client=None, target_stage="builder") == expected_hash
        assert downstream_edit.tag("app", client=None, target_stage="builder") == expected_tag
        assert sibling_edit.content_hash(client=None, target_stage="builder") == expected_hash
        assert sibling_edit.tag("app", client=None, target_stage="builder") == expected_tag

    def test_upstream_edits_change_a_downstream_target_identity(self) -> None:
        _, tools, builder, worker = self._pipeline()
        baseline = self._runtime(builder=builder, worker=worker).content_hash(
            client=None, target_stage="builder"
        )

        edited_stage = self._runtime(
            builder=builder.spec.apk_install("git").with_stage("builder"), worker=worker
        )
        edited_ancestor = self._runtime(
            builder=(
                ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
                .copy_from_stage(
                    tools.spec.apk_install("wget").with_stage("tools"),
                    "/usr/bin/curl",
                    "/usr/local/bin/curl",
                )
                .with_stage("builder")
            ),
            worker=worker,
        )

        assert edited_stage.content_hash(client=None, target_stage="builder") != baseline
        assert edited_ancestor.content_hash(client=None, target_stage="builder") != baseline

    @pytest.mark.parametrize(
        ("stage", "spelling"),
        [
            pytest.param("builder", "builder", id="transitive-stage"),
            pytest.param("tools", "tools", id="deep-transitive-stage"),
            pytest.param("runtime", "runtime", id="root-stage-name"),
        ],
    )
    def test_hash_and_tag_ignore_caller_casing(self, stage: str, spelling: str) -> None:
        spec = self._multistage()
        declared = spec.content_hash(client=None, target_stage=spelling)
        expected_tag = spec.tag("app", client=None, target_stage=spelling)

        for variant in (stage.upper(), stage.title(), stage.swapcase()):
            assert spec.content_hash(client=None, target_stage=variant) == declared
            assert spec.tag("app", client=None, target_stage=variant) == expected_tag

    def test_suppressed_inner_stage_name_is_excluded_from_the_target_identity(self) -> None:
        inner = ImageSpec.from_registry(
            "python:3.12-slim", pin_digest=False, stage_name="internal"
        ).workdir("/build")
        builder = inner.with_stage("builder")
        spec = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, stage_name="runtime"
        ).copy_from_stage(builder, "/build", "/build")

        assert "stage_name" not in spec._canonical_payload(client=None, target_stage="builder")
        assert spec.content_hash(client=None, target_stage="builder") == replace(
            inner, stage_name=None
        ).content_hash(client=None)
        assert spec.content_hash(client=None, target_stage="builder") != inner.content_hash(
            client=None
        )

    def test_suppressed_inner_stage_name_does_not_conflict_with_an_ancestor(self) -> None:
        ancestor = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("internal")
        inner = ImageSpec(
            base="python:3.12-slim",
            pin_digest=False,
            stages=(ancestor,),
            stage_name="internal",
        )
        builder = inner.with_stage("builder")
        spec = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, stage_name="runtime"
        ).copy_from_stage(builder, "/build", "/build")

        assert spec.content_hash(client=None, target_stage="builder") == replace(
            inner, stage_name=None
        ).content_hash(client=None)

    def test_tag_uses_the_selected_stage_hash(self) -> None:
        spec = self._multistage()
        targeted_hash = spec.content_hash(client=None, target_stage="builder")

        targeted_tag = spec.tag("app", client=None, target_stage="builder")

        assert targeted_tag == f"app:sha-{targeted_hash[:16]}"
        assert targeted_tag != spec.tag("app", client=None)

    def test_unknown_stage_is_rejected_by_hash_and_tag(self) -> None:
        spec = self._multistage()

        with pytest.raises(
            SpecValidationError,
            match=(
                "Unknown target_stage 'missing'; available stages: builder, runtime, tools, worker"
            ),
        ):
            spec.content_hash(client=None, target_stage="missing")
        with pytest.raises(SpecValidationError, match="Unknown target_stage 'missing'"):
            spec.tag("app", client=None, target_stage="missing")

    def test_targeting_a_spec_with_no_named_stages_is_rejected(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        with pytest.raises(SpecValidationError, match="defines no named stages"):
            spec.content_hash(client=None, target_stage="builder")

    def test_invalid_stage_syntax_is_rejected(self) -> None:
        spec = self._multistage()

        with pytest.raises(SpecValidationError, match="Invalid target_stage"):
            spec.content_hash(client=None, target_stage="1builder")

    def test_reachable_copy_parents_promotes_the_targets_syntax(self) -> None:
        assets = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy("assets/app.js", "/dist/", content_hash="sha256:abc", parents=True)
            .with_stage("assets")
        )
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_stage(assets, "/dist", "/dist")
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, stage_name="runtime"
        ).copy_from_stage(builder, "/out", "/out")

        targeted = spec.content_hash(client=None, target_stage="builder")

        assert targeted == spec.content_hash(
            client=None, target_stage="builder", syntax="docker/dockerfile:1.20"
        )
        assert targeted != spec.content_hash(
            client=None, target_stage="builder", syntax="docker/dockerfile:1.7"
        )

    def test_unreachable_copy_parents_does_not_promote_the_targets_syntax(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .workdir("/build")
            .with_stage("builder")
        )
        worker = (
            ImageSpec.from_registry("node:22-slim", pin_digest=False)
            .copy("assets/app.js", "/dist/", content_hash="sha256:abc", parents=True)
            .with_stage("worker")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, stage_name="runtime")
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )

        targeted = spec.content_hash(client=None, target_stage="builder")

        assert targeted == spec.content_hash(
            client=None, target_stage="builder", syntax="docker/dockerfile:1.7"
        )
        assert targeted != spec.content_hash(
            client=None, target_stage="builder", syntax="docker/dockerfile:1.20"
        )

    def test_portable_target_identity_ignores_unreachable_buildkit_only_layers(self) -> None:
        builder = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).with_stage(
            "builder"
        )
        worker = (
            ImageSpec.from_registry("node:22-slim", pin_digest=False)
            .copy("assets/app.js", "/dist/", content_hash="sha256:abc", parents=True)
            .with_stage("worker")
        )
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )

        assert spec.content_hash(
            client=None, buildkit=False, target_stage="builder"
        ) == builder.spec.content_hash(client=None, buildkit=False)
        assert spec.tag(
            "app", client=None, buildkit=False, target_stage="builder"
        ) == builder.spec.tag("app", client=None, buildkit=False)
        with pytest.raises(SpecValidationError, match="COPY --parents requires BuildKit"):
            spec.content_hash(client=None, buildkit=False)
        with pytest.raises(SpecValidationError, match="COPY --parents requires BuildKit"):
            spec.content_hash(client=None, buildkit=False, target_stage="worker")

    def test_conflicting_full_graph_fails_closed_while_targeting_an_unrelated_stage(self) -> None:
        first = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("curl")
            .with_stage("shared")
        )
        second = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).with_stage(
            "shared"
        )
        target = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("target")
        spec = replace(
            ImageSpec.from_registry("alpine:3.20", pin_digest=False),
            stages=(first, second, target),
        )

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name 'shared'"):
            spec.content_hash(client=None, target_stage="target")

    def test_cache_controls_are_not_content_inputs(self) -> None:
        spec = self._multistage()

        # ``content_hash()``/``tag()`` deliberately expose no cache-control
        # parameters, so a caller passing one must fail loudly instead of being
        # silently ignored. Pyright flags the unknown keywords, so each argument
        # carries a narrow ignore: the ``TypeError`` is the assertion.
        with pytest.raises(TypeError):
            spec.content_hash(
                client=None,
                no_cache=True,  # pyright: ignore[reportCallIssue]
            )
        with pytest.raises(TypeError):
            spec.tag(
                "app",
                client=None,
                no_cache_filter=("builder",),  # pyright: ignore[reportCallIssue]
            )


class TestGoldenHash:
    """Locks the cache contract. Top-level render_sha256 incorporates all rendered output."""

    _GOLDEN_SPEC = (
        ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", pin_digest=False)
        .add_python("3.12")
        .apt_install("git", "build-essential")
        .uv_pip_install("vllm", "flashinfer==0.2.0")
        .env({"HF_HOME": "/home/warden/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
        .workdir("/app")
        .user(uid=1000, gid=1000, name="warden")
        .chown("/home/warden/.cache/huggingface")
        .entrypoint([])
    )

    _GOLDEN_CANONICAL_JSON = (
        '{"base": {"ref": "nvidia/cuda:13.3.0-devel-ubuntu24.04"}, '
        '"layers": ['
        '{"type": "add_python", "version": "3.12"}, '
        '{"packages": ["build-essential", "git"], "type": "apt_install"}, '
        '{"packages": ["flashinfer==0.2.0", "vllm"], "type": "uv_pip_install"}, '
        '{"type": "env", "vars": {"HF_HOME": "/home/warden/.cache/huggingface", '
        '"HF_HUB_ENABLE_HF_TRANSFER": "1"}}, '
        '{"path": "/app", "type": "workdir"}, '
        '{"alpine": false, "gid": 1000, "name": "warden", "type": "user", "uid": 1000}, '
        '{"gid": null, "path": "/home/warden/.cache/huggingface", "type": "chown", "uid": null}, '
        '{"commands": [], "type": "entrypoint"}'
        '], "pin_digest": false, '
        '"render_sha256": "94dec37489e8c2dfd6c30dc5b8fd96a66d81397520542f8d439ba21998d820ca"}'
    )

    _GOLDEN_HASH = "4ac34ef90d4af489"

    _MULTISTAGE_TOOLS = (
        ImageSpec.from_registry("alpine:3.20", pin_digest=True)
        .apk_install("curl")
        .with_stage("tools")
    )
    _MULTISTAGE_BASE = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        .apt_install("git")
        .with_stage("base")
    )
    _MULTISTAGE_BUILDER = (
        ImageSpec.from_stage(_MULTISTAGE_BASE)
        .copy_from_stage(_MULTISTAGE_TOOLS, "/usr/bin/curl", "/usr/local/bin/curl")
        .workdir("/build")
        .with_stage("builder")
    )
    _MULTISTAGE_GOLDEN_SPEC = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=True, stage_name="runtime")
        .copy_from_stage(_MULTISTAGE_BUILDER, "/build/app", "/app/app")
        .copy_from_stage(_MULTISTAGE_TOOLS, "/usr/bin/curl", "/usr/local/bin/curl")
        .workdir("/app")
    )

    _MULTISTAGE_GOLDEN_CANONICAL_JSON = (
        '{"base": {"ref": "python:3.12-slim"}, '
        '"layers": ['
        '{"dest": "/app/app", "src": "/build/app", "stage_name": "builder", "type": "copy_from_stage"}, '
        '{"dest": "/usr/local/bin/curl", "src": "/usr/bin/curl", "stage_name": "tools", "type": "copy_from_stage"}, '
        '{"path": "/app", "type": "workdir"}'
        '], "pin_digest": true, '
        '"render_sha256": "738134311a5409dde8fabea825fe4509386216c85e496c2b112f3d43647eaab6", '
        '"stage_name": "runtime", '
        '"stages": ['
        '{"hash": "08d7a22411b0b02d709de32f4538e6fcde9ff2fe84274525b7b8477520216294", "name": "base"}, '
        '{"hash": "7429e0a3bb096de5707fc68577e702fe651e5242bf261967715099d10c64cb6a", "name": "tools"}, '
        '{"hash": "acd3b8d867a54d2ed738aab9de8ce7a21c839a6687788e898fb3ded161cdb2d1", "name": "builder"}'
        "]}"
    )

    _MULTISTAGE_GOLDEN_HASH = "a56b0ec01885bfcd"

    _MULTISTAGE_RESOLVED_DIGESTS: ClassVar[dict[str, str]] = {
        "alpine:3.20": _sha256_digest("11"),
        "python:3.12-slim": _sha256_digest("22"),
    }

    _MULTISTAGE_PINNED_GOLDEN_CANONICAL_JSON = (
        '{"base": {"digest": "sha256:2222222222222222222222222222222222222222222222222222222222222222", '
        '"ref": "python:3.12-slim"}, '
        '"layers": ['
        '{"dest": "/app/app", "src": "/build/app", "stage_name": "builder", "type": "copy_from_stage"}, '
        '{"dest": "/usr/local/bin/curl", "src": "/usr/bin/curl", "stage_name": "tools", "type": "copy_from_stage"}, '
        '{"path": "/app", "type": "workdir"}'
        '], "pin_digest": true, '
        '"render_sha256": "49c85d5cc39a6a0f175ac8428ebe46a3025305a84427cf14faab038b565dedfe", '
        '"stage_name": "runtime", '
        '"stages": ['
        '{"hash": "687190dec510ed6cd0852ec4e5361aef469216cc7762e603e218707dde787dd9", "name": "base"}, '
        '{"hash": "b4d092780d963c8f3c96c4b91bb698c67f73a711383c486a0f17756d53b3148b", "name": "tools"}, '
        '{"hash": "e94ece916a61ce823cd2adc4796302ce31c5f8310c08d22d96f1a7ae462023a9", "name": "builder"}'
        "]}"
    )

    _MULTISTAGE_PINNED_GOLDEN_HASH = "321a92107b530cd8"

    def test_golden_canonical_payload(self) -> None:
        actual = self._GOLDEN_SPEC._canonical_json(client=None)
        assert actual == self._GOLDEN_CANONICAL_JSON, (
            f"Canonical payload drift.\nExpected: {self._GOLDEN_CANONICAL_JSON}\nActual:   {actual}"
        )

    def test_golden_hash_stable(self) -> None:
        actual = self._GOLDEN_SPEC.content_hash(client=None)[:16]
        assert actual == self._GOLDEN_HASH, (
            f"Hash drift. Expected: {self._GOLDEN_HASH}, Actual: {actual}"
        )

    def test_multistage_golden_canonical_payload(self) -> None:
        actual = self._MULTISTAGE_GOLDEN_SPEC._canonical_json(client=None)
        assert actual == self._MULTISTAGE_GOLDEN_CANONICAL_JSON, (
            "Multi-stage canonical payload drift.\n"
            f"Expected: {self._MULTISTAGE_GOLDEN_CANONICAL_JSON}\nActual:   {actual}"
        )

    def test_multistage_golden_hash_stable(self) -> None:
        actual = self._MULTISTAGE_GOLDEN_SPEC.content_hash(client=None)[:16]
        assert actual == self._MULTISTAGE_GOLDEN_HASH, (
            f"Multi-stage hash drift. Expected: {self._MULTISTAGE_GOLDEN_HASH}, Actual: {actual}"
        )

    def test_multistage_pinned_golden_canonical_payload(self) -> None:
        actual = self._MULTISTAGE_GOLDEN_SPEC._canonical_json(
            client=None, resolved_digests=self._MULTISTAGE_RESOLVED_DIGESTS
        )
        assert actual == self._MULTISTAGE_PINNED_GOLDEN_CANONICAL_JSON, (
            "Pinned multi-stage canonical payload drift.\n"
            f"Expected: {self._MULTISTAGE_PINNED_GOLDEN_CANONICAL_JSON}\nActual:   {actual}"
        )

    def test_multistage_pinned_golden_hash_stable(self) -> None:
        actual = self._MULTISTAGE_GOLDEN_SPEC.content_hash(
            resolved_digests=self._MULTISTAGE_RESOLVED_DIGESTS
        )[:16]
        assert actual == self._MULTISTAGE_PINNED_GOLDEN_HASH, (
            "Pinned multi-stage hash drift. "
            f"Expected: {self._MULTISTAGE_PINNED_GOLDEN_HASH}, Actual: {actual}"
        )


class TestGlobalArgHash:
    """A file-global ``ARG`` prelude is root-only identity."""

    @staticmethod
    def _base() -> ImageSpec:
        return ImageSpec.from_registry("alpine:3.20", pin_digest=False)

    def test_an_empty_prelude_adds_no_canonical_key(self) -> None:
        spec = self._base().run_commands("echo hi")

        payload = spec._canonical_payload(client=None)

        assert "global_args" not in payload
        assert '"global_args"' not in spec._canonical_json(client=None)

    def test_a_global_default_joins_the_root_payload_and_hash(self) -> None:
        plain = self._base()
        spec = plain.global_arg("APP", "app1")

        payload = spec._canonical_payload(client=None)

        assert payload["global_args"] == [{"type": "arg", "name": "APP", "default": "app1"}]
        assert payload["render_sha256"] != plain._canonical_payload(client=None)["render_sha256"]
        assert spec.content_hash(client=None) != plain.content_hash(client=None)
        assert spec.tag("app", client=None) != plain.tag("app", client=None)

    def test_expand_participates_in_the_global_identity(self) -> None:
        literal = self._base().global_arg("SUB", "$BASE/app")
        expanded = self._base().global_arg("SUB", "$BASE/app", expand=True)

        literal_entry = literal._canonical_payload(client=None)["global_args"][0]
        expanded_entry = expanded._canonical_payload(client=None)["global_args"][0]

        assert literal_entry["expand"] is False
        assert expanded_entry["expand"] is True
        assert literal.content_hash(client=None) != expanded.content_hash(client=None)

    def test_exact_duplicate_declarations_share_one_identity(self) -> None:
        single = self._base().global_arg("APP", "app1")
        duplicated = self._base().global_arg("APP", "app1").global_arg("APP", "app1")

        assert single.content_hash(client=None) == duplicated.content_hash(client=None)

    def test_nested_stage_hashes_stay_global_free_while_the_root_tracks_the_prelude(
        self,
    ) -> None:
        first = self._base().global_arg("VERSION", "1")
        second = self._base().global_arg("VERSION", "2")
        first_runtime = ImageSpec.from_stage(first.with_stage("builder"))
        second_runtime = ImageSpec.from_stage(second.with_stage("builder"))

        first_payload = first_runtime._canonical_payload(client=None)
        second_payload = second_runtime._canonical_payload(client=None)

        assert first_payload["stages"] == second_payload["stages"]
        assert first_payload["global_args"] == [{"type": "arg", "name": "VERSION", "default": "1"}]
        assert first_runtime.content_hash(client=None) != second_runtime.content_hash(client=None)

    def test_a_targeted_identity_tracks_the_complete_file_prelude(self) -> None:
        def runtime(sibling_default: str) -> ImageSpec:
            sibling = self._base().global_arg("SIBLING", sibling_default).with_stage("sibling")
            builder = self._base().global_arg("BASE_ONLY", "b").with_stage("builder")
            return (
                ImageSpec.from_registry("nginx:alpine", pin_digest=False)
                .copy_from_stage(sibling, "/sibling", "/sibling")
                .copy_from_stage(builder, "/app", "/app")
            )

        first = runtime("one")
        second = runtime("two")

        assert "global_args" in first._canonical_payload(client=None, target_stage="builder")
        assert first.content_hash(client=None, target_stage="builder") != second.content_hash(
            client=None, target_stage="builder"
        )

    def test_every_composed_target_handle_tracks_a_leading_declaration(self) -> None:
        base = self._base().with_stage("base")
        api = ImageSpec.from_stage(base).run_commands("echo api").with_stage("api")
        worker = ImageSpec.from_stage(base).run_commands("echo worker").with_stage("worker")
        plain = DockerfileSpec.from_stages(api, worker)
        extended = plain.global_arg("LEAD", "l")

        assert extended.stage("api").spec.content_hash(client=None) != plain.stage(
            "api"
        ).spec.content_hash(client=None)
        assert extended.stage("worker").spec.content_hash(client=None) != plain.stage(
            "worker"
        ).spec.content_hash(client=None)
