"""Behavioral tests for public digest resolution and resolved-digest rendering/hashing."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Awaitable
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar

import pytest

from containerspec import (
    BindMount,
    CopyFromImage,
    FirecrackerRootfsTarget,
    ImageSpec,
    OciTarget,
    SecretMount,
    SpecValidationError,
    load_dockerfile_pins,
    match_dockerfile_pin,
    parse_dockerfile_pins,
)
from tests.conftest import (
    FakeBackend,
    FakeDockerClient,
    _sha256_digest,
    log_records,
    write_ext4_image,
    write_oci_archive,
)

_MALFORMED_DIGESTS = [
    pytest.param(None, id="none"),
    pytest.param("", id="empty"),
    pytest.param("   ", id="whitespace"),
    pytest.param(123, id="int"),
    pytest.param(b"sha256:abc123", id="bytes"),
    pytest.param("abc123", id="missing-algorithm"),
    pytest.param("sha256:", id="missing-encoded"),
    pytest.param(":abc123", id="empty-algorithm"),
    pytest.param("SHA256:abc123", id="uppercase-algorithm"),
    pytest.param("sha256:abc 123", id="space-in-encoded"),
    pytest.param("sha256:abc123\n", id="trailing-newline"),
    pytest.param("sha256:abc123\nRUN evil", id="directive-injection"),
    pytest.param("sha256:abc@sha256:def", id="at-sign-in-encoded"),
    pytest.param("sha256:" + "a" * 63, id="sha256-too-short"),
    pytest.param("sha256:" + "a" * 65, id="sha256-too-long"),
    pytest.param("sha512:" + "a" * 127, id="sha512-too-short"),
    pytest.param("sha256:" + "A" * 64, id="sha256-uppercase-hex"),
    pytest.param("blake3:" + "ab" * 31, id="blake3-too-short"),
]


_PINNED_BASE = f"python:3.12-slim@{_sha256_digest('de')}"


class _CustomRegistryError(Exception):
    """Distinct exception raised by test providers to verify raw propagation."""


def _multistage_spec() -> ImageSpec:
    """Build a transitive multi-stage spec exercising all eligible ref kinds."""
    shared_base = (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        .add_python("3.12", uv_version="0.14.0")
        .with_stage("pybase")
    )
    assets_builder = (
        ImageSpec.from_registry("node:22-slim", pin_digest=True)
        .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
        .with_stage("assets")
    )
    derived = ImageSpec.from_stage(shared_base).with_stage("derived")
    return (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        .add_python("3.12", uv_version="0.14.0")
        .copy_from_stage(derived, "/opt/venv", "/opt/venv")
        .copy_from_stage(assets_builder, "/dist", "/srv/static")
        .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
        .copy_from_image("ghcr.io/acme/runtime:2.0", "/lib/ext.so", "/usr/lib/ext.so")
    )


_MULTISTAGE_DIGESTS: dict[str, str] = {
    "python:3.12-slim": _sha256_digest("11"),
    "ghcr.io/astral-sh/uv:0.14.0": _sha256_digest("22"),
    "node:22-slim": _sha256_digest("33"),
    "ghcr.io/acme/tools:1.2": _sha256_digest("44"),
    "ghcr.io/acme/runtime:2.0": _sha256_digest("55"),
}


class TestResolveDigests:
    @pytest.mark.asyncio
    async def test_resolves_all_ref_kinds_once_via_client_off_event_loop(self) -> None:
        spec = _multistage_spec()
        loop_thread = threading.current_thread()
        call_threads: list[threading.Thread] = []
        client = FakeDockerClient(registry_digests=_MULTISTAGE_DIGESTS)
        orig_get = client.images.get_registry_data

        def _tracked_get(ref: str) -> Any:
            call_threads.append(threading.current_thread())
            return orig_get(ref)

        client.images.get_registry_data = _tracked_get  # type: ignore[method-assign]

        resolved = await spec.resolve_digests(client=client)

        assert resolved == _MULTISTAGE_DIGESTS
        assert client.images.registry_calls == list(_MULTISTAGE_DIGESTS)
        assert all(thread is not loop_thread for thread in call_threads)

    @pytest.mark.asyncio
    async def test_resolves_all_ref_kinds_once_via_sync_resolver_off_event_loop(self) -> None:
        spec = _multistage_spec()
        loop_thread = threading.current_thread()
        calls: list[str] = []
        call_threads: list[threading.Thread] = []

        def sync_resolver(ref: str) -> str:
            calls.append(ref)
            call_threads.append(threading.current_thread())
            return _MULTISTAGE_DIGESTS[ref]

        resolved = await spec.resolve_digests(resolver=sync_resolver)

        assert resolved == _MULTISTAGE_DIGESTS
        assert calls == list(_MULTISTAGE_DIGESTS)
        assert all(thread is not loop_thread for thread in call_threads)

    @pytest.mark.asyncio
    async def test_resolves_all_ref_kinds_once_via_async_resolver_on_event_loop(self) -> None:
        spec = _multistage_spec()
        loop_thread = threading.current_thread()
        calls: list[str] = []
        call_threads: list[threading.Thread] = []

        async def async_resolver(ref: str) -> str:
            calls.append(ref)
            call_threads.append(threading.current_thread())
            return _MULTISTAGE_DIGESTS[ref]

        resolved = await spec.resolve_digests(resolver=async_resolver)

        assert resolved == _MULTISTAGE_DIGESTS
        assert calls == list(_MULTISTAGE_DIGESTS)
        assert all(thread is loop_thread for thread in call_threads)

    @pytest.mark.asyncio
    async def test_accepts_callable_objects_and_awaitable_returning_sync_wrapper(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        seen: list[str] = []

        class _AsyncCallable:
            async def __call__(self, ref: str) -> str:
                seen.append(f"async:{ref}")
                return _sha256_digest("a1")

        class _SyncCallable:
            def __call__(self, ref: str) -> str:
                seen.append(f"sync:{ref}")
                return _sha256_digest("52")

        async def _inner(ref: str) -> str:
            seen.append(f"wrapped:{ref}")
            return _sha256_digest("a3")

        def _sync_returning_coro(ref: str) -> Awaitable[str]:
            return _inner(ref)

        assert await spec.resolve_digests(resolver=_AsyncCallable()) == {
            "python:3.12-slim": _sha256_digest("a1")
        }
        assert await spec.resolve_digests(resolver=_SyncCallable()) == {
            "python:3.12-slim": _sha256_digest("52")
        }
        assert await spec.resolve_digests(resolver=_sync_returning_coro) == {
            "python:3.12-slim": _sha256_digest("a3")
        }
        assert seen == [
            "async:python:3.12-slim",
            "sync:python:3.12-slim",
            "wrapped:python:3.12-slim",
        ]

    @pytest.mark.asyncio
    async def test_returns_fresh_dict_and_skips_already_pinned_or_unpinned_specs(self) -> None:
        pinned_spec = (
            ImageSpec.from_registry(_PINNED_BASE, pin_digest=True)
            .copy_from_image(f"ghcr.io/acme/tools:1.0@{_sha256_digest('ca')}", "/a", "/b")
            .add_python("3.12", uv_version="0.14.0", uv_digest="11" * 32)
        )
        unpinned_spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_image("ghcr.io/acme/tools:1.0", "/a", "/b")
            .add_python("3.12", uv_version="0.14.0")
        )
        client = FakeDockerClient()

        first = await pinned_spec.resolve_digests(client=client)
        second = await unpinned_spec.resolve_digests(client=client)

        assert first == {}
        assert second == {}
        assert first is not second
        assert client.images.registry_calls == []

        mutable_spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client_with_digest = FakeDockerClient(
            registry_digests={"python:3.12-slim": _sha256_digest("ab")}
        )
        d1 = await mutable_spec.resolve_digests(client=client_with_digest)
        d1["python:3.12-slim"] = _sha256_digest("ef")
        d2 = await mutable_spec.resolve_digests(client=client_with_digest)
        assert d2 == {"python:3.12-slim": _sha256_digest("ab")}

    @pytest.mark.parametrize("pin_digest", [True, False], ids=["pinned", "unpinned"])
    @pytest.mark.parametrize("location", ["base", "copy"], ids=["base-image", "copy-image"])
    def test_rejects_malformed_already_pinned_image_refs_at_construction(
        self, pin_digest: bool, location: str
    ) -> None:
        """An already-pinned reference is validated before any registry work begins."""
        pinned_ref = "ghcr.io/acme/tools:1.0@sha256:no"

        with pytest.raises(ValueError, match="sha256"):
            if location == "base":
                ImageSpec.from_registry(pinned_ref, pin_digest=pin_digest)
            else:
                ImageSpec.from_registry("python:3.12-slim", pin_digest=pin_digest).copy_from_image(
                    pinned_ref, "/bin/tool", "/usr/local/bin/tool"
                )

    @pytest.mark.asyncio
    async def test_rejects_stage_shadowing_before_calling_resolver(self) -> None:
        stage = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=True).with_stage(
            "assets"
        )
        spec = ImageSpec(
            base="runtime",
            pin_digest=True,
            layers=(CopyFromImage(image="assets", src="/out", dest="/out"),),
            stages=(stage,),
        )
        resolver_calls: list[str] = []

        def resolver(ref: str) -> str:
            resolver_calls.append(ref)
            return _sha256_digest("ab")

        with pytest.raises(ValueError, match="shadows a build stage"):
            await spec.resolve_digests(resolver=resolver)

        assert resolver_calls == []

    @pytest.mark.asyncio
    async def test_requires_exactly_one_of_client_or_resolver(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        client = FakeDockerClient()

        with pytest.raises(ValueError, match="exactly one of 'client' or 'resolver'"):
            await spec.resolve_digests()

        with pytest.raises(ValueError, match="exactly one of 'client' or 'resolver'"):
            await spec.resolve_digests(client=client, resolver=lambda _ref: "sha256:abc123")

    @pytest.mark.asyncio
    async def test_rejects_non_callable_resolver(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        bad_resolver: Any = "not-callable"

        with pytest.raises(TypeError, match="must be callable"):
            await spec.resolve_digests(resolver=bad_resolver)

    @pytest.mark.asyncio
    async def test_rejects_buildkit_false_with_custom_uv_version_before_io(self) -> None:
        builder = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .with_stage("builder")
        )
        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=True).copy_from_stage(
            builder, "/opt/venv", "/opt/venv"
        )
        client = FakeDockerClient(registry_error=_CustomRegistryError("should not run"))
        resolver_calls: list[str] = []

        async def resolver(ref: str) -> str:
            resolver_calls.append(ref)
            return "sha256:abc123"

        with pytest.raises(ValueError, match="requires BuildKit"):
            await spec.resolve_digests(client=client, buildkit=False)
        with pytest.raises(ValueError, match="requires BuildKit"):
            await spec.resolve_digests(resolver=resolver, buildkit=False)

        assert client.images.registry_calls == []
        assert resolver_calls == []

    @pytest.mark.asyncio
    async def test_rejects_local_buildkit_only_layers_before_io(self) -> None:
        """BuildKit-only layers fail before any registry lookup."""
        specs = [
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True).run_commands(
                "make", mounts=[SecretMount("build_token")]
            ),
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True).run_script(
                "make\n", mounts=[SecretMount("build_token")]
            ),
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True).run_script(
                "#!/usr/bin/env python3\nprint('hi')\n"
            ),
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy(
                "app.py", "/app/app.py", content_hash="sha256:abc", chmod="755"
            ),
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy(
                "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
            ),
        ]

        for spec in specs:
            client = FakeDockerClient(registry_error=_CustomRegistryError("should not run"))
            with pytest.raises(ValueError, match="requires BuildKit"):
                await spec.resolve_digests(client=client, buildkit=False)
            assert client.images.registry_calls == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_digest", _MALFORMED_DIGESTS)
    async def test_fails_closed_on_invalid_provider_digest(self, bad_digest: Any) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client = FakeDockerClient(registry_digests={"python:3.12-slim": bad_digest})

        def sync_resolver(_ref: str) -> Any:
            return bad_digest

        async def async_resolver(_ref: str) -> Any:
            return bad_digest

        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            await spec.resolve_digests(client=client)
        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            await spec.resolve_digests(resolver=sync_resolver)
        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            await spec.resolve_digests(resolver=async_resolver)

    @pytest.mark.asyncio
    async def test_provider_exceptions_propagate_raw(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client = FakeDockerClient(registry_error=_CustomRegistryError("registry down"))

        def sync_resolver(_ref: str) -> str:
            raise _CustomRegistryError("sync down")

        async def async_resolver(_ref: str) -> str:
            raise _CustomRegistryError("async down")

        with pytest.raises(_CustomRegistryError, match="registry down"):
            await spec.resolve_digests(client=client)
        with pytest.raises(_CustomRegistryError, match="sync down"):
            await spec.resolve_digests(resolver=sync_resolver)
        with pytest.raises(_CustomRegistryError, match="async down"):
            await spec.resolve_digests(resolver=async_resolver)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_digest", _MALFORMED_DIGESTS)
    async def test_client_hash_tag_and_build_fail_closed_on_invalid_registry_digest(
        self, bad_digest: Any
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        client = FakeDockerClient(registry_digests={"python:3.12-slim": bad_digest})

        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            spec.content_hash(client=client)
        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            spec.tag("myapp", client=client)
        with pytest.raises(RuntimeError, match=re.escape("python:3.12-slim")):
            await spec.build("myapp", client=client, backend=FakeBackend())


class TestResolvedDigestsRenderingAndHashing:
    @pytest.mark.asyncio
    async def test_parity_with_client_and_build_across_multistage_spec(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = _multistage_spec()
        client = FakeDockerClient(registry_digests=_MULTISTAGE_DIGESTS)

        resolved = await spec.resolve_digests(client=client)
        readonly_resolved = MappingProxyType(resolved)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            df_from_resolved = spec.to_dockerfile(resolved_digests=readonly_resolved)
            hash_from_resolved = spec.content_hash(resolved_digests=readonly_resolved)
            tag_from_resolved = spec.tag("warden/app", resolved_digests=readonly_resolved)

        assert log_records(caplog, "containerspec.hash.pin_digest_skipped") == []

        hash_from_client = spec.content_hash(client=client)
        tag_from_client = spec.tag("warden/app", client=client)
        assert hash_from_resolved == hash_from_client
        assert tag_from_resolved == tag_from_client

        backend = FakeBackend(supports_buildkit=True)
        built = await spec.build("warden/app", client=client, backend=backend)

        assert built.tag == tag_from_resolved
        assert backend.calls[0]["dockerfile"] == df_from_resolved
        py_digest = _MULTISTAGE_DIGESTS["python:3.12-slim"]
        node_digest = _MULTISTAGE_DIGESTS["node:22-slim"]
        tools_digest = _MULTISTAGE_DIGESTS["ghcr.io/acme/tools:1.2"]
        runtime_digest = _MULTISTAGE_DIGESTS["ghcr.io/acme/runtime:2.0"]
        uv_digest = _MULTISTAGE_DIGESTS["ghcr.io/astral-sh/uv:0.14.0"]
        assert f"FROM python:3.12-slim@{py_digest} AS pybase\n" in df_from_resolved
        assert f"FROM node:22-slim@{node_digest} AS assets\n" in df_from_resolved
        assert "FROM pybase AS derived\n" in df_from_resolved
        assert f"FROM python:3.12-slim@{py_digest}\n" in df_from_resolved
        assert f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{uv_digest} /uv /uvx /bin/" in (
            df_from_resolved
        )
        assert (
            f"COPY --from=ghcr.io/acme/tools:1.2@{tools_digest} /bin/tool /usr/local/bin/tool"
            in df_from_resolved
        )
        assert (
            f"COPY --from=ghcr.io/acme/runtime:2.0@{runtime_digest} /lib/ext.so /usr/lib/ext.so"
            in df_from_resolved
        )

    @pytest.mark.asyncio
    async def test_buildkit_false_parity_with_client_and_build(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .add_python("3.12")
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
        )
        digests = {
            "python:3.12-slim": _sha256_digest("aa"),
            "ghcr.io/acme/tools:1.0": _sha256_digest("bb"),
        }
        client = FakeDockerClient(registry_digests=digests)
        resolved = await spec.resolve_digests(client=client, buildkit=False)

        assert spec.content_hash(buildkit=False, resolved_digests=resolved) == spec.content_hash(
            client=client, buildkit=False
        )
        assert spec.tag("app", buildkit=False, resolved_digests=resolved) == spec.tag(
            "app", client=client, buildkit=False
        )

        backend = FakeBackend(supports_buildkit=False)
        built = await spec.build("app", client=client, backend=backend)
        assert built.tag == spec.tag("app", buildkit=False, resolved_digests=resolved)
        assert backend.calls[0]["dockerfile"] == spec.to_dockerfile(
            buildkit=False, resolved_digests=resolved
        )

    def test_extra_valid_entries_are_allowed_and_do_not_change_output(self) -> None:
        stage = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("builder")
        spec = (
            ImageSpec.from_registry(_PINNED_BASE, pin_digest=True)
            .copy_from_stage(stage, "/dist", "/dist")
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
        )
        minimal = {
            "node:22-slim": _sha256_digest("11"),
            "ghcr.io/acme/tools:1.0": _sha256_digest("22"),
        }
        shared_lockfile = {
            **minimal,
            "unused:latest": _sha256_digest("99"),
            "builder": _sha256_digest("88"),
            _PINNED_BASE: _sha256_digest("77"),
        }

        assert spec.to_dockerfile(resolved_digests=shared_lockfile) == spec.to_dockerfile(
            resolved_digests=minimal
        )
        assert spec.content_hash(resolved_digests=shared_lockfile) == spec.content_hash(
            resolved_digests=minimal
        )
        assert spec.tag("app", resolved_digests=shared_lockfile) == spec.tag(
            "app", resolved_digests=minimal
        )

    @pytest.mark.asyncio
    async def test_accepts_oci_digests_with_plus_and_equals(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
            .add_python("3.12", uv_version="0.14.0")
        )
        digests = {
            "python:3.12-slim": "sha256+b64:AbCdEf0123_-=",
            "ghcr.io/acme/tools:1.0": "sha512.v2:0123456789abcdef==",
            "ghcr.io/astral-sh/uv:0.14.0": _sha256_digest("12"),
        }

        resolved = await spec.resolve_digests(resolver=lambda ref: digests[ref])
        df = spec.to_dockerfile(resolved_digests=resolved)
        h = spec.content_hash(resolved_digests=resolved)

        assert "FROM python:3.12-slim@sha256+b64:AbCdEf0123_-=\n" in df
        assert (
            "COPY --from=ghcr.io/acme/tools:1.0@sha512.v2:0123456789abcdef== /bin/tool /usr/local/bin/tool"
            in df
        )
        assert len(h) == 64

    def test_missing_eligible_ref_raises_value_error_naming_missing_refs(self) -> None:
        spec = _multistage_spec()
        partial = {"python:3.12-slim": _sha256_digest("11")}

        for call in (
            lambda: spec.to_dockerfile(resolved_digests=partial),
            lambda: spec.content_hash(resolved_digests=partial),
            lambda: spec.tag("app", resolved_digests=partial),
            lambda: spec.to_dockerfile(resolved_digests={}),
        ):
            with pytest.raises(ValueError, match=re.escape("ghcr.io/acme/runtime:2.0")) as exc_info:
                call()
            assert "node:22-slim" in str(exc_info.value)
            assert "ghcr.io/astral-sh/uv:0.14.0" in str(exc_info.value)

    @pytest.mark.parametrize(
        "bad_mapping",
        [
            pytest.param([("python:3.12-slim", "sha256:abc123")], id="list"),
            pytest.param("sha256:abc123", id="str"),
            pytest.param(42, id="int"),
        ],
    )
    def test_non_mapping_resolved_digests_raises_value_error(self, bad_mapping: Any) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)

        with pytest.raises(ValueError, match="resolved_digests must be a mapping"):
            spec.to_dockerfile(resolved_digests=bad_mapping)
        with pytest.raises(ValueError, match="resolved_digests must be a mapping"):
            spec.content_hash(resolved_digests=bad_mapping)
        with pytest.raises(ValueError, match="resolved_digests must be a mapping"):
            spec.tag("app", resolved_digests=bad_mapping)

    @pytest.mark.parametrize(
        "bad_ref",
        [
            pytest.param("", id="empty"),
            pytest.param(123, id="non-str"),
            pytest.param("python:3.12\nUSER root", id="newline-injection"),
            pytest.param("python:3.12 --platform=linux", id="space-injection"),
        ],
    )
    def test_malformed_key_in_resolved_digests_raises_value_error(self, bad_ref: Any) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        bad_map: Any = {bad_ref: _sha256_digest("ab")}

        with pytest.raises(ValueError):
            spec.to_dockerfile(resolved_digests=bad_map)
        with pytest.raises(ValueError):
            spec.content_hash(resolved_digests=bad_map)
        with pytest.raises(ValueError):
            spec.tag("app", resolved_digests=bad_map)

    @pytest.mark.parametrize("bad_digest", _MALFORMED_DIGESTS)
    def test_malformed_digest_in_resolved_digests_raises_value_error(self, bad_digest: Any) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        bad_map: Any = {
            "python:3.12-slim": _sha256_digest("11"),
            "extra:1.0": bad_digest,
        }

        with pytest.raises(ValueError):
            spec.to_dockerfile(resolved_digests=bad_map)
        with pytest.raises(ValueError):
            spec.content_hash(resolved_digests=bad_map)
        with pytest.raises(ValueError):
            spec.tag("app", resolved_digests=bad_map)

    def test_rejects_passing_both_client_and_resolved_digests(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
        client = FakeDockerClient(registry_error=_CustomRegistryError("should not run"))

        with pytest.raises(ValueError, match="not both"):
            spec.content_hash(client=client, resolved_digests={})
        with pytest.raises(ValueError, match="not both"):
            spec.tag("app", client=client, resolved_digests={})
        assert client.images.registry_calls == []

    def test_no_spurious_pin_digest_skipped_warning_when_resolved_digests_provided(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = (
            ImageSpec.from_registry(_PINNED_BASE, pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
        )
        digests = {
            "ghcr.io/astral-sh/uv:0.14.0": _sha256_digest("22"),
            "ghcr.io/acme/tools:1.0": _sha256_digest("33"),
        }

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            spec.content_hash(resolved_digests=digests)
            spec.tag("app", resolved_digests=digests)
        assert log_records(caplog, "containerspec.hash.pin_digest_skipped") == []

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            spec.content_hash(client=None)
        assert len(log_records(caplog, "containerspec.hash.pin_digest_skipped")) == 1

    @pytest.mark.asyncio
    async def test_daemonless_build_with_pin_digest_true_degrades_to_tag_only(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool"
        )
        backend = FakeBackend(on_export=write_oci_archive)
        oci_path = tmp_path / "app.tar"

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            artifact = await spec.build(OciTarget(path=str(oci_path)), backend=backend)

        assert artifact.path == str(oci_path)
        assert backend.calls[0]["dockerfile"] == spec.to_dockerfile()
        assert len(log_records(caplog, "containerspec.hash.pin_digest_skipped")) == 1

    @pytest.mark.asyncio
    async def test_daemonless_build_with_resolved_digests_pins_refs_without_warnings(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        digests = {
            "python:3.12-slim": _sha256_digest("11"),
            "ghcr.io/acme/tools:1.0": _sha256_digest("33"),
        }
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool"
        )
        backend = FakeBackend(on_export=write_oci_archive)
        oci_path = tmp_path / "app.tar"

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            artifact = await spec.build(
                OciTarget(path=str(oci_path)), backend=backend, resolved_digests=digests
            )

        assert artifact.path == str(oci_path)
        assert artifact.hash == spec.content_hash(resolved_digests=digests)[:16]
        dockerfile = backend.calls[0]["dockerfile"]
        assert dockerfile == spec.to_dockerfile(resolved_digests=digests)
        assert f"FROM python:3.12-slim@{digests['python:3.12-slim']}\n" in dockerfile
        assert (
            f"COPY --from=ghcr.io/acme/tools:1.0@{digests['ghcr.io/acme/tools:1.0']} "
            "/bin/tool /usr/local/bin/tool"
        ) in dockerfile
        assert log_records(caplog, "containerspec.hash.pin_digest_skipped") == []

    @pytest.mark.asyncio
    async def test_daemonless_rootfs_build_with_resolved_digests_pins_base_without_warnings(
        self,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        digest = _sha256_digest("44")
        resolved = {"python:3.12-slim": digest}
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        rootfs_path = tmp_path / "app.ext4"
        backend = FakeBackend()
        monkeypatch.setattr("containerspec.targets.check_mke2fs", lambda: None)
        monkeypatch.setattr("containerspec.targets.create_ext4", write_ext4_image)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            artifact = await spec.build(
                FirecrackerRootfsTarget(path=str(rootfs_path), size_mb=64),
                backend=backend,
                resolved_digests=resolved,
            )

        assert artifact.path == str(rootfs_path)
        assert artifact.hash == spec.content_hash(resolved_digests=resolved)[:16]
        assert f"FROM python:3.12-slim@{digest}\n" in backend.calls[0]["dockerfile"]
        assert log_records(caplog, "containerspec.hash.pin_digest_skipped") == []


class TestTargetStageDigestScope:
    """Digest work follows the selected target's reachable subgraph."""

    _DIGESTS: ClassVar[dict[str, str]] = {
        "alpine:3.20": _sha256_digest("11"),
        "python:3.12-slim": _sha256_digest("22"),
        "node:22-slim": _sha256_digest("33"),
        "golang:1.23": _sha256_digest("44"),
    }

    @staticmethod
    def _spec() -> ImageSpec:
        """A runtime image whose sibling and own base refs are unreachable from ``builder``."""
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .apk_install("git")
            .with_stage("builder")
        )
        worker = ImageSpec.from_registry("node:22-slim", pin_digest=True).with_stage("worker")
        return (
            ImageSpec.from_registry("golang:1.23", pin_digest=True, stage_name="final")
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )

    @pytest.mark.asyncio
    async def test_resolve_digests_scopes_to_the_targets_reachable_refs(self) -> None:
        spec = self._spec()
        client = FakeDockerClient(registry_digests=self._DIGESTS)

        resolved = await spec.resolve_digests(client=client, target_stage="Builder")

        assert resolved == {"python:3.12-slim": _sha256_digest("22")}
        assert client.images.registry_calls == ["python:3.12-slim"]

    @pytest.mark.asyncio
    async def test_scoped_resolution_includes_ancestors_and_reachable_layer_refs(self) -> None:
        base = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .with_stage("base")
        )
        builder = (
            ImageSpec.from_stage(base)
            .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
            .run_commands(
                "ls /assets",
                mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")],
            )
            .with_stage("builder")
        )
        worker = (
            ImageSpec.from_registry("node:22-slim", pin_digest=True)
            .copy_from_image("ghcr.io/acme/sibling:1", "/bin/tool", "/usr/local/bin/tool")
            .with_stage("worker")
        )
        spec = (
            ImageSpec.from_registry("golang:1.23", pin_digest=True)
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
            .copy_from_image("ghcr.io/acme/runtime:2", "/lib/ext.so", "/usr/lib/ext.so")
        )
        digests = {
            "alpine:3.20": _sha256_digest("11"),
            "ghcr.io/astral-sh/uv:0.14.0": _sha256_digest("22"),
            "ghcr.io/acme/tools:1.2": _sha256_digest("33"),
            "ghcr.io/acme/assets:1": _sha256_digest("44"),
        }
        client = FakeDockerClient(registry_digests=digests)

        resolved = await spec.resolve_digests(client=client, target_stage="builder")

        assert resolved == digests
        assert client.images.registry_calls == list(digests)

    @pytest.mark.asyncio
    async def test_scoped_pins_match_client_identity_without_unreachable_lookups(self) -> None:
        spec = self._spec()
        client = FakeDockerClient(registry_digests=self._DIGESTS)

        resolved = await spec.resolve_digests(client=client, target_stage="builder")
        expected_hash = spec.content_hash(client=client, target_stage="builder")

        assert (
            spec.content_hash(client=None, target_stage="builder", resolved_digests=resolved)
            == expected_hash
        )
        assert spec.tag(
            "app", client=None, target_stage="builder", resolved_digests=resolved
        ) == spec.tag("app", client=client, target_stage="builder")
        # Neither the runtime base nor the sibling target is queried for a scoped hash.
        assert set(client.images.registry_calls) == {"python:3.12-slim"}

    @pytest.mark.asyncio
    async def test_superset_pins_are_accepted_and_stay_inert(self) -> None:
        spec = self._spec()
        exact = await spec.resolve_digests(client=FakeDockerClient(registry_digests=self._DIGESTS))

        assert spec.content_hash(
            client=None, target_stage="builder", resolved_digests=self._DIGESTS
        ) == spec.content_hash(client=None, target_stage="builder", resolved_digests=exact)
        assert spec.tag(
            "app", client=None, target_stage="builder", resolved_digests=self._DIGESTS
        ) == spec.tag("app", client=None, target_stage="builder", resolved_digests=exact)

    @pytest.mark.asyncio
    async def test_unreachable_refs_are_not_required_by_a_targeted_hash(self) -> None:
        spec = self._spec()
        scoped = await spec.resolve_digests(
            client=FakeDockerClient(registry_digests=self._DIGESTS), target_stage="builder"
        )

        assert "golang:1.23" not in scoped
        assert "node:22-slim" not in scoped
        spec.content_hash(client=None, target_stage="builder", resolved_digests=scoped)

        with pytest.raises(ValueError, match=re.escape("python:3.12-slim")):
            spec.content_hash(
                client=None,
                target_stage="builder",
                resolved_digests={"alpine:3.20": _sha256_digest("11")},
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "target_stage",
        [
            pytest.param("missing", id="unknown-stage"),
            pytest.param("1builder", id="invalid-syntax"),
        ],
    )
    async def test_invalid_targets_fail_before_registry_io(self, target_stage: str) -> None:
        spec = self._spec()
        client = FakeDockerClient(
            registry_digests=self._DIGESTS,
            registry_error=_CustomRegistryError("registry must not be consulted"),
        )

        with pytest.raises(SpecValidationError, match="target_stage"):
            await spec.resolve_digests(client=client, target_stage=target_stage)

        assert client.images.registry_calls == []

    @pytest.mark.asyncio
    async def test_portable_checks_ignore_unreachable_buildkit_only_layers(self) -> None:
        builder = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
            .apk_install("git")
            .with_stage("builder")
        )
        worker = (
            ImageSpec.from_registry("node:22-slim", pin_digest=True)
            .copy("assets/app.js", "/dist/", content_hash=_sha256_digest("ab"), parents=True)
            .with_stage("worker")
        )
        spec = (
            ImageSpec.from_registry("golang:1.23", pin_digest=True, stage_name="final")
            .copy_from_stage(builder, "/out", "/out")
            .copy_from_stage(worker, "/dist", "/dist")
        )
        client = FakeDockerClient(registry_digests=self._DIGESTS)

        resolved = await spec.resolve_digests(client=client, buildkit=False, target_stage="builder")

        assert resolved == {"python:3.12-slim": _sha256_digest("22")}
        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            await spec.resolve_digests(client=client, buildkit=False)
        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            await spec.resolve_digests(client=client, buildkit=False, target_stage="worker")

    @pytest.mark.asyncio
    async def test_conflicting_full_graph_fails_before_registry_io(self) -> None:
        first = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=True)
            .apk_install("curl")
            .with_stage("shared")
        )
        second = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=True).with_stage(
            "shared"
        )
        target = ImageSpec.from_registry("alpine:3.20", pin_digest=True).with_stage("target")
        spec = replace(
            ImageSpec.from_registry("alpine:3.20", pin_digest=True),
            stages=(first, second, target),
        )
        client = FakeDockerClient(
            registry_digests=self._DIGESTS,
            registry_error=_CustomRegistryError("registry must not be consulted"),
        )

        with pytest.raises(SpecValidationError, match="Conflicting duplicate stage name 'shared'"):
            await spec.resolve_digests(client=client, target_stage="target")

        assert client.images.registry_calls == []

    def test_malformed_pins_are_rejected_for_a_targeted_hash(self) -> None:
        spec = self._spec()
        non_mapping: Any = [("a", "b")]

        with pytest.raises(ValueError, match="resolved_digests must be a mapping"):
            spec.content_hash(client=None, target_stage="builder", resolved_digests=non_mapping)
        with pytest.raises(ValueError, match="resolved_digests digest"):
            spec.content_hash(
                client=None,
                target_stage="builder",
                resolved_digests={"python:3.12-slim": "not-a-digest"},
            )
        with pytest.raises(ValueError, match="node:22-slim"):
            spec.content_hash(
                client=None,
                target_stage="builder",
                resolved_digests={
                    "python:3.12-slim": _sha256_digest("22"),
                    "node:22-slim": "not-a-digest",
                },
            )


class TestBindMountImageDigests:
    def _spec(self) -> ImageSpec:
        base = ImageSpec.from_registry(f"base@{_sha256_digest('aa')}", pin_digest=False).with_stage(
            "base"
        )
        return ImageSpec.from_stage(base, pin_digest=True).run_script(
            "ls /assets\n", mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")]
        )

    @pytest.mark.asyncio
    async def test_resolve_digests_resolves_and_pins_the_bind_image(self) -> None:
        spec = self._spec()
        calls: list[str] = []

        async def resolver(ref: str) -> str:
            calls.append(ref)
            return _sha256_digest("bc")

        resolved = await spec.resolve_digests(resolver=resolver)

        assert resolved == {"ghcr.io/acme/assets:1": _sha256_digest("bc")}
        assert calls == ["ghcr.io/acme/assets:1"]
        assert f"from=ghcr.io/acme/assets:1@{_sha256_digest('bc')}" in spec.to_dockerfile(
            resolved_digests=resolved
        )

    def test_unpinned_bind_image_requests_a_pull(self) -> None:
        from containerspec._digests import has_unpinned_external_refs
        from containerspec._graph import resolve_target_stage

        spec = self._spec()
        resolved = resolve_target_stage(spec, None)

        assert has_unpinned_external_refs(resolved, resolved_digests=None, buildkit=True) is True
        assert (
            has_unpinned_external_refs(
                resolved,
                resolved_digests={"ghcr.io/acme/assets:1": _sha256_digest("bc")},
                buildkit=True,
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_uv_sync_bind_image_is_resolved_and_pinned(self) -> None:
        spec = ImageSpec.from_registry(f"base@{_sha256_digest('aa')}", pin_digest=True).uv_sync(
            mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")]
        )

        async def resolver(ref: str) -> str:
            assert ref == "ghcr.io/acme/assets:1"
            return _sha256_digest("bc")

        resolved = await spec.resolve_digests(resolver=resolver)

        assert resolved == {"ghcr.io/acme/assets:1": _sha256_digest("bc")}
        assert f"from=ghcr.io/acme/assets:1@{_sha256_digest('bc')}" in spec.to_dockerfile(
            resolved_digests=resolved
        )

    @pytest.mark.asyncio
    async def test_pnpm_install_lockfile_bind_image_is_resolved_and_pinned(self) -> None:
        spec = ImageSpec.from_registry(
            f"base@{_sha256_digest('aa')}", pin_digest=True
        ).pnpm_install_lockfile(mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")])

        async def resolver(ref: str) -> str:
            assert ref == "ghcr.io/acme/assets:1"
            return _sha256_digest("bc")

        resolved = await spec.resolve_digests(resolver=resolver)

        assert resolved == {"ghcr.io/acme/assets:1": _sha256_digest("bc")}
        assert f"from=ghcr.io/acme/assets:1@{_sha256_digest('bc')}" in spec.to_dockerfile(
            resolved_digests=resolved
        )

    @pytest.mark.asyncio
    async def test_bind_mount_fails_closed_for_portable_digest_resolution(self) -> None:
        client = FakeDockerClient(registry_error=_CustomRegistryError("should not run"))

        with pytest.raises(SpecValidationError, match="BindMount"):
            await self._spec().resolve_digests(client=client, buildkit=False)

        assert client.images.registry_calls == []

    @pytest.mark.asyncio
    async def test_daemonless_build_warns_once_for_an_unpinned_bind_image(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        spec = self._spec()
        backend = FakeBackend(on_export=write_oci_archive)

        with caplog.at_level(logging.WARNING, logger="containerspec"):
            await spec.build(OciTarget(path=str(tmp_path / "app.tar")), backend=backend)

        assert len(log_records(caplog, "containerspec.hash.pin_digest_skipped")) == 1


_PINNED_DOCKERFILE = (
    "# syntax=docker/dockerfile:1.7\n"
    f"FROM python:3.12-slim@{_sha256_digest('c1')} AS runtime\n"
    "RUN echo ready\n"
    f"COPY --from=ghcr.io/acme/tools:1.2@{_sha256_digest('c2')} /bin/tool /usr/local/bin/tool\n"
    f"RUN --mount=type=bind,from=ghcr.io/acme/assets:3@{_sha256_digest('c3')},target=/assets true\n"
)

_PINNED_DOCKERFILE_DIGESTS = {
    "python:3.12-slim": _sha256_digest("c1"),
    "ghcr.io/acme/tools:1.2": _sha256_digest("c2"),
    "ghcr.io/acme/assets:3": _sha256_digest("c3"),
}

_PATCH_BUMPED_DOCKERFILE = (
    f"FROM python:3.14.3-slim@{_sha256_digest('d4')}\n"
    f"COPY --from=ghcr.io/acme/tools:1.2@{_sha256_digest('c2')} /bin/tool /usr/local/bin/tool\n"
)


def _dockerfile_pin_consumer() -> ImageSpec:
    """Build the spec whose rendered references the pinned Dockerfile names."""
    return (
        ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        .copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool")
        .run_commands(
            "true", mounts=[BindMount(target="/assets", from_image="ghcr.io/acme/assets:3")]
        )
    )


class TestDockerfilePinsFeedResolvedDigests:
    """Pins read from a Dockerfile are a complete, ready-to-use ``resolved_digests``."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("source", ["text", "file"])
    async def test_pins_render_hash_and_build_without_registry_io(
        self, tmp_path: Path, source: str
    ) -> None:
        spec = _dockerfile_pin_consumer()
        if source == "text":
            pins = parse_dockerfile_pins(_PINNED_DOCKERFILE)
        else:
            dockerfile = tmp_path / "Dockerfile"
            dockerfile.write_text(_PINNED_DOCKERFILE, encoding="utf-8")
            pins = load_dockerfile_pins(dockerfile)

        assert pins == _PINNED_DOCKERFILE_DIGESTS

        dockerfile_text = spec.to_dockerfile(resolved_digests=pins)
        content_hash = spec.content_hash(resolved_digests=pins)
        backend = FakeBackend(supports_buildkit=True)
        client = FakeDockerClient(registry_error=_CustomRegistryError("registry must not be read"))
        built = await spec.build("app", client=client, backend=backend, resolved_digests=pins)

        assert f"FROM python:3.12-slim@{_sha256_digest('c1')}\n" in dockerfile_text
        assert (
            f"COPY --from=ghcr.io/acme/tools:1.2@{_sha256_digest('c2')} "
            "/bin/tool /usr/local/bin/tool\n" in dockerfile_text
        )
        assert f"from=ghcr.io/acme/assets:3@{_sha256_digest('c3')}" in dockerfile_text
        assert len(content_hash) == 64
        assert backend.calls[0]["dockerfile"] == dockerfile_text
        assert built.tag == spec.tag("app", resolved_digests=pins)
        assert client.images.registry_calls == []

    @pytest.mark.parametrize("source", ["text", "file"])
    def test_exact_patch_tag_follows_the_refreshed_dockerfile_key(
        self, tmp_path: Path, source: str
    ) -> None:
        if source == "text":
            pins = parse_dockerfile_pins(_PATCH_BUMPED_DOCKERFILE)
        else:
            dockerfile = tmp_path / "Dockerfile"
            dockerfile.write_text(_PATCH_BUMPED_DOCKERFILE, encoding="utf-8")
            pins = load_dockerfile_pins(dockerfile)

        base = match_dockerfile_pin(
            pins, "python", r"3\.14\.\d+-slim", default="python:3.14.2-slim"
        )
        spec = ImageSpec.from_registry(base, pin_digest=True).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool"
        )

        dockerfile_text = spec.to_dockerfile(resolved_digests=pins)

        assert base == "python:3.14.3-slim"
        assert f"FROM python:3.14.3-slim@{_sha256_digest('d4')}\n" in dockerfile_text
        assert len(spec.content_hash(resolved_digests=pins)) == 64

    def test_a_spec_that_keeps_the_previous_patch_tag_fails_closed(self) -> None:
        pins = parse_dockerfile_pins(_PATCH_BUMPED_DOCKERFILE)
        stale = ImageSpec.from_registry("python:3.14.2-slim", pin_digest=True).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool"
        )

        with pytest.raises(SpecValidationError, match=r"python:3\.14\.2-slim"):
            stale.to_dockerfile(resolved_digests=pins)
