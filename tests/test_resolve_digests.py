"""Behavioral tests for public digest resolution and resolved-digest rendering/hashing."""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Awaitable
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest

from containerspec import ImageSpec, OciTarget
from tests.conftest import FakeBackend, FakeDockerClient, log_records, write_oci_archive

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
]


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
    "python:3.12-slim": "sha256:1111aaaa",
    "ghcr.io/astral-sh/uv:0.14.0": "sha256:" + "22" * 32,
    "node:22-slim": "sha256:3333cccc",
    "ghcr.io/acme/tools:1.2": "sha256:4444dddd",
    "ghcr.io/acme/runtime:2.0": "sha256:5555eeee",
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
        assert len(client.images.registry_calls) == len(_MULTISTAGE_DIGESTS)
        assert set(client.images.registry_calls) == set(_MULTISTAGE_DIGESTS)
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
        assert len(calls) == len(_MULTISTAGE_DIGESTS)
        assert set(calls) == set(_MULTISTAGE_DIGESTS)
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
        assert len(calls) == len(_MULTISTAGE_DIGESTS)
        assert set(calls) == set(_MULTISTAGE_DIGESTS)
        assert all(thread is loop_thread for thread in call_threads)

    @pytest.mark.asyncio
    async def test_accepts_callable_objects_and_awaitable_returning_sync_wrapper(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=True)
        seen: list[str] = []

        class _AsyncCallable:
            async def __call__(self, ref: str) -> str:
                seen.append(f"async:{ref}")
                return "sha256:async_1111"

        class _SyncCallable:
            def __call__(self, ref: str) -> str:
                seen.append(f"sync:{ref}")
                return "sha256:sync_2222"

        async def _inner(ref: str) -> str:
            seen.append(f"wrapped:{ref}")
            return "sha256:wrapped_3333"

        def _sync_returning_coro(ref: str) -> Awaitable[str]:
            return _inner(ref)

        assert await spec.resolve_digests(resolver=_AsyncCallable()) == {
            "python:3.12-slim": "sha256:async_1111"
        }
        assert await spec.resolve_digests(resolver=_SyncCallable()) == {
            "python:3.12-slim": "sha256:sync_2222"
        }
        assert await spec.resolve_digests(resolver=_sync_returning_coro) == {
            "python:3.12-slim": "sha256:wrapped_3333"
        }
        assert seen == [
            "async:python:3.12-slim",
            "sync:python:3.12-slim",
            "wrapped:python:3.12-slim",
        ]

    @pytest.mark.asyncio
    async def test_returns_fresh_dict_and_skips_already_pinned_or_unpinned_specs(self) -> None:
        pinned_spec = (
            ImageSpec.from_registry("python:3.12-slim@sha256:deadbeef", pin_digest=True)
            .copy_from_image("ghcr.io/acme/tools:1.0@sha256:cafe1234", "/a", "/b")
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
            registry_digests={"python:3.12-slim": "sha256:abc123"}
        )
        d1 = await mutable_spec.resolve_digests(client=client_with_digest)
        d1["python:3.12-slim"] = "sha256:tampered"
        d2 = await mutable_spec.resolve_digests(client=client_with_digest)
        assert d2 == {"python:3.12-slim": "sha256:abc123"}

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
        assert "FROM python:3.12-slim@sha256:1111aaaa AS pybase\n" in df_from_resolved
        assert "FROM node:22-slim@sha256:3333cccc AS assets\n" in df_from_resolved
        assert "FROM pybase AS derived\n" in df_from_resolved
        assert "FROM python:3.12-slim@sha256:1111aaaa\n" in df_from_resolved
        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@{_MULTISTAGE_DIGESTS['ghcr.io/astral-sh/uv:0.14.0']} /uv /uvx /bin/"
            in df_from_resolved
        )
        assert (
            "COPY --from=ghcr.io/acme/tools:1.2@sha256:4444dddd /bin/tool /usr/local/bin/tool"
            in df_from_resolved
        )
        assert (
            "COPY --from=ghcr.io/acme/runtime:2.0@sha256:5555eeee /lib/ext.so /usr/lib/ext.so"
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
            "python:3.12-slim": "sha256:aaaa1111",
            "ghcr.io/acme/tools:1.0": "sha256:bbbb2222",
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
            ImageSpec.from_registry("python:3.12-slim@sha256:deadbeef", pin_digest=True)
            .copy_from_stage(stage, "/dist", "/dist")
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
        )
        minimal = {
            "node:22-slim": "sha256:1111aaaa",
            "ghcr.io/acme/tools:1.0": "sha256:2222bbbb",
        }
        shared_lockfile = {
            **minimal,
            "unused:latest": "sha256:9999ffff",
            "builder": "sha256:8888eeee",
            "python:3.12-slim@sha256:deadbeef": "sha256:7777dddd",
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
            "ghcr.io/astral-sh/uv:0.14.0": "sha256:11223344",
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
        partial = {"python:3.12-slim": "sha256:1111aaaa"}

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
        bad_map: Any = {bad_ref: "sha256:abc123"}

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
            "python:3.12-slim": "sha256:1111aaaa",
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
            ImageSpec.from_registry("python:3.12-slim@sha256:deadbeef", pin_digest=True)
            .add_python("3.12", uv_version="0.14.0")
            .copy_from_image("ghcr.io/acme/tools:1.0", "/bin/tool", "/usr/local/bin/tool")
        )
        digests = {
            "ghcr.io/astral-sh/uv:0.14.0": "sha256:" + "11" * 32,
            "ghcr.io/acme/tools:1.0": "sha256:2222bbbb",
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

    def test_private_to_build_dockerfile_removed(self) -> None:
        assert not hasattr(ImageSpec, "_to_build_dockerfile")
