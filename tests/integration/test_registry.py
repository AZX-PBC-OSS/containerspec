"""Real private-registry pushes and content-label cache behaviour."""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import cast

import pytest

from tests.integration.helpers import (
    _CACHE_MARKER_COMMAND,
    _DOCKER_MANIFEST_LIST,
    _DOCKER_V2_MANIFEST,
    _OCI_IMAGE_INDEX,
    _docker,
    _EphemeralRegistry,
    _FailOnRebuildBackend,
    _local_image_labels,
    _ManifestResponse,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _provisioned_registry,
    _require_docker_ok,
)

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


def _json_object(payload: bytes, *, context: str) -> dict[str, object]:
    """Parse a JSON object from a registry response, naming it when it is not one."""
    document = json.loads(payload)
    assert isinstance(document, dict), f"{context} is not a JSON object"
    return cast("dict[str, object]", document)


def _descriptor_digest(descriptor: dict[str, object], *, context: str) -> str:
    """Return the digest a manifest descriptor points at."""
    digest = descriptor.get("digest")
    assert isinstance(digest, str), f"{context} has no string digest"
    return digest


def _image_config_labels(
    registry: _EphemeralRegistry, image_ref: str, image_manifest: dict[str, object]
) -> dict[str, object]:
    """Return the labels baked into a pushed image's config blob."""
    config_descriptor = image_manifest.get("config")
    assert isinstance(config_descriptor, dict), "image manifest has no config descriptor"
    config_digest = _descriptor_digest(
        cast("dict[str, object]", config_descriptor), context="config descriptor"
    )
    image_config = _json_object(
        registry.blob(image_ref, config_digest), context=f"image config {config_digest}"
    )
    config = image_config.get("config")
    assert isinstance(config, dict), "image config has no config object"
    labels = cast("dict[str, object]", config).get("Labels")
    assert isinstance(labels, dict), "image config has no Labels object"
    return cast("dict[str, object]", labels)


async def _build_spec_labeled_parent(
    ephemeral_registry: _EphemeralRegistry, *, syntax: str | None
) -> tuple[str, str]:
    """Push a minimal parent image carrying its own canonical spec label.

    Publishing the parent into ``ephemeral_registry`` and building child images
    with ``ephemeral_registry.builder`` keeps the ``FROM`` reference reachable
    regardless of the host's default Buildx driver (a ``docker-container``
    builder cannot pull daemon-local images). Returns ``(digest_ref, label)``.
    """
    from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

    parent_spec = ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")).entrypoint([])
    parent_target = RegistryTarget(
        name=ephemeral_registry.image_ref("labeled-parent"),
        oci_mediatypes=False,
        attach_spec_label=True,
    )
    pushed = await parent_spec.build(
        parent_target,
        backend=BuildKitBackend(builder=ephemeral_registry.builder, provenance=False, sbom=False),
        syntax=syntax,
    )
    manifest = ephemeral_registry.manifest(pushed.tag)
    document = _json_object(manifest.body, context="pushed parent manifest")
    parent_spec_label = _image_config_labels(ephemeral_registry, pushed.tag, document).get(
        SPEC_LABEL
    )
    assert isinstance(parent_spec_label, str), "pushed parent image is missing SPEC_LABEL"
    return pushed.digest_ref, parent_spec_label


def _is_attestation_descriptor(descriptor: dict[str, object]) -> bool:
    """Whether an index descriptor points at a Buildx attestation manifest."""
    annotations = descriptor.get("annotations")
    return isinstance(annotations, dict) and (
        cast("dict[str, object]", annotations).get("vnd.docker.reference.type")
        == "attestation-manifest"
    )


def _image_manifest_descriptor(index: dict[str, object]) -> dict[str, object]:
    """Return the single image manifest descriptor from a pushed OCI image index.

    A Buildx index also lists the attestation manifest, which carries the
    ``attestation-manifest`` reference annotation rather than the image itself.
    """
    entries = index.get("manifests")
    assert isinstance(entries, list), "image index has no manifests list"
    image_entries: list[dict[str, object]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        descriptor = cast("dict[str, object]", entry)
        if not _is_attestation_descriptor(descriptor):
            image_entries.append(descriptor)
    assert len(image_entries) == 1, f"expected one image manifest, found {len(image_entries)}"
    return image_entries[0]


def _manifest_shared_by_every_tag(
    registry: _EphemeralRegistry, name: str, primary_ref: str, extra_tags: Sequence[str]
) -> _ManifestResponse:
    """Return the primary tag's manifest, requiring every extra tag to serve it exactly.

    A multi-tag Buildx export must point every published name at one manifest,
    so each extra tag must serve the same content type, digest header, and raw
    bytes as the primary reference or the push did not share one export.
    """
    primary = registry.manifest(primary_ref)
    for extra_tag in extra_tags:
        served = registry.manifest(f"{name}:{extra_tag}")
        assert served.digest == primary.digest, (
            f"extra tag {extra_tag!r} serves {served.digest}, not the primary {primary.digest}"
        )
        assert served.content_type == primary.content_type, (
            f"extra tag {extra_tag!r} serves {served.content_type}, "
            f"not the primary {primary.content_type}"
        )
        assert served.body == primary.body, (
            f"extra tag {extra_tag!r} serves different manifest bytes"
        )
    return primary


def _attestation_descriptors(index: dict[str, object]) -> list[dict[str, object]]:
    """Return the attestation-manifest descriptors listed in a pushed image index."""
    descriptors = index.get("manifests")
    assert isinstance(descriptors, list), "image index has no manifests list"
    return [
        cast("dict[str, object]", descriptor)
        for descriptor in descriptors
        if isinstance(descriptor, dict)
        and _is_attestation_descriptor(cast("dict[str, object]", descriptor))
    ]


def _local_docker_tags() -> set[str]:
    """Return every ``repository:tag`` reference loaded in the local Docker daemon."""
    listing = _docker("image", "ls", "--format", "{{.Repository}}:{{.Tag}}", timeout=30)
    _require_docker_ok(listing, action="`docker image ls`")
    return set(listing.stdout.decode().splitlines())


def _assert_refs_not_loaded_locally(refs: set[str]) -> None:
    """Require pushed registry references to stay out of the local Docker daemon."""
    loaded = refs & _local_docker_tags()
    assert not loaded, f"pushed references were loaded into local Docker: {sorted(loaded)}"


@pytest.fixture(scope="module")
def ephemeral_registry(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_EphemeralRegistry]:
    """Provision one private registry and its builder for this module's push tests."""
    with _provisioned_registry(tmp_path_factory.mktemp("registry")) as registry:
        yield registry


@pytest.fixture(scope="module")
def spec_labeled_parent(ephemeral_registry: _EphemeralRegistry) -> tuple[str, str]:
    """Push one parent image carrying its own canonical spec label."""
    return asyncio.run(_build_spec_labeled_parent(ephemeral_registry, syntax=_pin_e2e_syntax()))


class TestRegistryPushIntegration:
    """Real Buildx pushes to an ephemeral registry through the production entry point.

    These prove what subprocess doubles cannot: that the rendered export options
    make a real registry serve the claimed manifest media types, digests, and
    image-config labels, and that a push never loads the image locally.
    """

    @pytest.mark.asyncio
    async def test_single_manifest_push_publishes_one_docker_v2_manifest(
        self, ephemeral_registry: _EphemeralRegistry
    ) -> None:
        from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

        spec = ImageSpec.from_registry("scratch", pin_digest=False).entrypoint([])
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("single-manifest"),
            tag=f"ci-{uuid.uuid4().hex[:8]}",
            oci_mediatypes=False,
            labels={"com.example.ci": "42"},
            attach_spec_label=False,
        )

        pushed = await spec.build(
            target,
            backend=BuildKitBackend(
                builder=ephemeral_registry.builder, provenance=False, sbom=False
            ),
            syntax=_pin_e2e_syntax(),
            pull=False,
        )

        assert pushed.tag == f"{target.name}:{target.tag}"
        manifest = ephemeral_registry.manifest(pushed.tag)
        assert manifest.content_type == _DOCKER_V2_MANIFEST
        document = _json_object(manifest.body, context="pushed manifest")
        assert document.get("mediaType") == _DOCKER_V2_MANIFEST
        assert pushed.media_type == _DOCKER_V2_MANIFEST
        assert "manifests" not in document
        assert manifest.digest == f"sha256:{hashlib.sha256(manifest.body).hexdigest()}"
        assert pushed.digest == manifest.digest
        assert pushed.digest_ref == f"{target.name}@{pushed.digest}"

        labels = _image_config_labels(ephemeral_registry, pushed.tag, document)
        assert labels.get("com.example.ci") == "42"
        assert SPEC_LABEL not in labels
        assert pushed.tag not in _local_docker_tags()

    @pytest.mark.asyncio
    async def test_attested_push_publishes_an_oci_image_index_with_the_spec_label(
        self, ephemeral_registry: _EphemeralRegistry, tmp_path: Path
    ) -> None:
        from containerspec import SPEC_LABEL, BuildKitBackend, ImageSpec, RegistryTarget

        marker = tmp_path / "attested"
        marker.write_text("attested\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("scratch", pin_digest=False)
            .copy(str(marker), "/attested")
            .entrypoint([])
        )
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("attested"),
            oci_mediatypes=None,
            attach_spec_label=True,
        )

        expected_builder_id = "https://containerspec.example/e2e"
        syntax = _pin_e2e_syntax()
        pushed = await spec.build(
            target,
            backend=BuildKitBackend(
                builder=ephemeral_registry.builder,
                provenance=f"mode=max,builder-id={expected_builder_id}",
            ),
            syntax=syntax,
            pull=False,
        )

        # With no explicit tag the pushed reference follows the content hash.
        assert pushed.tag == spec.tag(target.name, syntax=syntax)
        manifest = ephemeral_registry.manifest(pushed.tag)
        assert manifest.content_type == _OCI_IMAGE_INDEX
        index = _json_object(manifest.body, context="pushed image index")
        assert index.get("mediaType") == _OCI_IMAGE_INDEX
        assert pushed.digest == manifest.digest
        assert pushed.media_type == _OCI_IMAGE_INDEX

        descriptors = index.get("manifests")
        assert isinstance(descriptors, list), "image index has no manifests list"
        attestation_descriptors = [
            cast("dict[str, object]", descriptor)
            for descriptor in descriptors
            if isinstance(descriptor, dict)
            and _is_attestation_descriptor(cast("dict[str, object]", descriptor))
        ]
        assert attestation_descriptors, "provenance published no attestation manifest"

        attestation_manifest = _json_object(
            ephemeral_registry.manifest_by_digest(
                pushed.tag,
                _descriptor_digest(attestation_descriptors[0], context="attestation descriptor"),
            ).body,
            context="attestation manifest",
        )
        attestation_layers = attestation_manifest.get("layers")
        assert isinstance(attestation_layers, list), "attestation manifest has no layers list"
        provenance_layers = [
            cast("dict[str, object]", layer)
            for layer in attestation_layers
            if isinstance(layer, dict)
            and isinstance(layer.get("annotations"), dict)
            and isinstance(
                cast("dict[str, object]", layer["annotations"]).get("in-toto.io/predicate-type"),
                str,
            )
            and cast(
                "str", cast("dict[str, object]", layer["annotations"])["in-toto.io/predicate-type"]
            ).startswith("https://slsa.dev/provenance/")
        ]
        assert provenance_layers, "attestation manifest has no SLSA provenance layer"

        statement = _json_object(
            ephemeral_registry.blob(
                pushed.tag,
                _descriptor_digest(provenance_layers[0], context="provenance layer"),
            ),
            context="SLSA provenance statement",
        )
        predicate = statement.get("predicate")
        assert isinstance(predicate, dict), "SLSA provenance statement has no predicate object"
        predicate_map = cast("dict[str, object]", predicate)
        run_details = predicate_map.get("runDetails")
        run_details_builder = (
            cast("dict[str, object]", run_details).get("builder")
            if isinstance(run_details, dict)
            else None
        )
        legacy_builder = predicate_map.get("builder")
        builder_id = (
            cast("dict[str, object]", run_details_builder).get("id")
            if isinstance(run_details_builder, dict)
            else None
        ) or (
            cast("dict[str, object]", legacy_builder).get("id")
            if isinstance(legacy_builder, dict)
            else None
        )
        assert builder_id == expected_builder_id

        image_descriptor = _image_manifest_descriptor(index)
        image_manifest = _json_object(
            ephemeral_registry.manifest_by_digest(
                pushed.tag, _descriptor_digest(image_descriptor, context="image descriptor")
            ).body,
            context="pushed image manifest",
        )
        labels = _image_config_labels(ephemeral_registry, pushed.tag, image_manifest)
        spec_label = labels.get(SPEC_LABEL)
        assert isinstance(spec_label, str), "pushed image config has no canonical spec label"
        assert hashlib.sha256(spec_label.encode()).hexdigest()[:16] == pushed.spec_hash

    @pytest.mark.asyncio
    async def test_single_manifest_request_rejects_a_pushed_manifest_list(
        self, ephemeral_registry: _EphemeralRegistry
    ) -> None:
        from containerspec import BuildError, BuildKitBackend, ImageSpec, RegistryTarget

        spec = ImageSpec.from_registry("scratch", pin_digest=False).entrypoint([])
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("forced-index"),
            tag=f"ci-{uuid.uuid4().hex[:8]}",
            oci_mediatypes=False,
        )

        # BuildKit publishes an index wrapper for this push even though the
        # export asked for one manifest, so the guard must fail closed afterwards.
        with pytest.raises(
            BuildError, match="oci_mediatypes=False requires a single manifest"
        ) as exc_info:
            await spec.build(
                target,
                backend=BuildKitBackend(
                    builder=ephemeral_registry.builder, provenance=False, sbom=False
                ),
                build_args={"BUILDKIT_MULTI_PLATFORM": "1"},
                syntax=_pin_e2e_syntax(),
                pull=False,
            )

        manifest = ephemeral_registry.manifest(f"{target.name}:{target.tag}")
        document = _json_object(manifest.body, context="pushed manifest list")
        assert isinstance(document.get("manifests"), list), "the push published no image index"
        assert manifest.content_type in (_DOCKER_MANIFEST_LIST, _OCI_IMAGE_INDEX)
        assert document.get("mediaType") == manifest.content_type
        # The guard quotes the canonical media type the registry actually published.
        assert manifest.content_type in str(exc_info.value)


class TestMultiTagRegistryPush:
    """Multi-tag pushes through the production entry point against a real registry.

    These prove what subprocess doubles cannot: that a real ``docker buildx
    build`` parses the quoted multi-name export option and publishes one
    manifest for every tag, both as a single Docker v2 manifest and as an
    attested OCI image index, and that no tag is loaded into the local daemon.
    """

    @pytest.mark.asyncio
    async def test_multi_tag_push_publishes_one_docker_v2_manifest_on_every_tag(
        self, ephemeral_registry: _EphemeralRegistry
    ) -> None:
        from containerspec import BuildKitBackend, ImageSpec, RegistryTarget

        extra_tags = ("latest", f"ci-{uuid.uuid4().hex[:8]}")
        spec = ImageSpec.from_registry("scratch", pin_digest=False).entrypoint([])
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("multi-tag-single-manifest"),
            tag=f"ci-{uuid.uuid4().hex[:8]}",
            oci_mediatypes=False,
            attach_spec_label=False,
            extra_tags=extra_tags,
        )

        pushed = await spec.build(
            target,
            backend=BuildKitBackend(
                builder=ephemeral_registry.builder, provenance=False, sbom=False
            ),
            syntax=_pin_e2e_syntax(),
            pull=False,
        )

        assert pushed.tag == f"{target.name}:{target.tag}"
        manifest = _manifest_shared_by_every_tag(
            ephemeral_registry, target.name, pushed.tag, extra_tags
        )
        assert manifest.content_type == _DOCKER_V2_MANIFEST
        document = _json_object(manifest.body, context="pushed manifest")
        assert document.get("mediaType") == _DOCKER_V2_MANIFEST
        assert "manifests" not in document
        assert manifest.digest == f"sha256:{hashlib.sha256(manifest.body).hexdigest()}"
        assert pushed.digest == manifest.digest
        assert pushed.digest_ref == f"{target.name}@{pushed.digest}"
        assert pushed.media_type == _DOCKER_V2_MANIFEST

        pushed_refs = {pushed.tag, *(f"{target.name}:{tag}" for tag in extra_tags)}
        _assert_refs_not_loaded_locally(pushed_refs)

    @pytest.mark.asyncio
    async def test_multi_tag_attested_push_publishes_one_oci_image_index_on_every_tag(
        self, ephemeral_registry: _EphemeralRegistry, tmp_path: Path
    ) -> None:
        from containerspec import BuildKitBackend, ImageSpec, RegistryTarget

        marker = tmp_path / "multi-tag-attested"
        marker.write_text("attested\n", encoding="utf-8")
        extra_tags = ("latest", f"ci-{uuid.uuid4().hex[:8]}")
        syntax = _pin_e2e_syntax()
        spec = (
            ImageSpec.from_registry("scratch", pin_digest=False)
            .copy(str(marker), "/attested")
            .entrypoint([])
        )
        target = RegistryTarget(
            name=ephemeral_registry.image_ref("multi-tag-attested"),
            oci_mediatypes=None,
            extra_tags=extra_tags,
        )

        pushed = await spec.build(
            target,
            backend=BuildKitBackend(builder=ephemeral_registry.builder, provenance=True),
            syntax=syntax,
            pull=False,
        )

        # With no explicit tag the pushed reference follows the content hash.
        assert pushed.tag == spec.tag(target.name, syntax=syntax)
        manifest = _manifest_shared_by_every_tag(
            ephemeral_registry, target.name, pushed.tag, extra_tags
        )
        assert manifest.content_type == _OCI_IMAGE_INDEX
        index = _json_object(manifest.body, context="pushed image index")
        assert index.get("mediaType") == _OCI_IMAGE_INDEX
        assert pushed.digest == manifest.digest
        assert pushed.digest_ref == f"{target.name}@{pushed.digest}"
        assert pushed.media_type == _OCI_IMAGE_INDEX
        attestation_descriptors = _attestation_descriptors(index)
        assert attestation_descriptors, "provenance published no attestation manifest"
        for descriptor in attestation_descriptors:
            digest = _descriptor_digest(descriptor, context="attestation descriptor")
            attestation = ephemeral_registry.manifest_by_digest(pushed.tag, digest)
            assert attestation.digest == digest

        pushed_refs = {pushed.tag, *(f"{target.name}:{tag}" for tag in extra_tags)}
        _assert_refs_not_loaded_locally(pushed_refs)


class TestSpecLabelInheritance:
    @pytest.mark.asyncio
    async def test_attach_spec_label_true_to_false_misses_then_hits_cache(
        self,
        docker_tag_factory: Callable[[str], str],
        ephemeral_registry: _EphemeralRegistry,
        spec_labeled_parent: tuple[str, str],
    ) -> None:
        """Dropping the spec label misses once, then caches despite an inherited parent label."""
        from containerspec import SPEC_LABEL, BuildKitBackend, DockerTarget, ImageSpec

        syntax = _pin_e2e_syntax()
        backend = BuildKitBackend(builder=ephemeral_registry.builder)
        parent_ref, parent_spec_label = spec_labeled_parent

        child_spec = (
            ImageSpec.from_registry(parent_ref).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-label-toggle")
        attached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=backend,
            syntax=syntax,
        )
        assert attached.cached is False
        # The child overwrites the inherited label with its own canonical payload.
        attached_labels = _local_image_labels(attached.tag)
        assert SPEC_LABEL in attached_labels
        assert attached_labels[SPEC_LABEL] != parent_spec_label

        detached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=backend,
            syntax=syntax,
        )
        assert detached.cached is False
        detached_labels = _local_image_labels(detached.tag)
        assert detached_labels.get(SPEC_LABEL) == parent_spec_label

        cached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == detached.tag

    @pytest.mark.asyncio
    async def test_attach_spec_label_false_to_true_restores_matching_spec_label(
        self,
        docker_tag_factory: Callable[[str], str],
        ephemeral_registry: _EphemeralRegistry,
        spec_labeled_parent: tuple[str, str],
    ) -> None:
        """Re-attaching the spec label misses an inherited parent label, then caches warm."""
        from containerspec import SPEC_LABEL, BuildKitBackend, DockerTarget, ImageSpec

        syntax = _pin_e2e_syntax()
        backend = BuildKitBackend(builder=ephemeral_registry.builder)
        parent_ref, parent_spec_label = spec_labeled_parent

        child_spec = (
            ImageSpec.from_registry(parent_ref).run_commands(_CACHE_MARKER_COMMAND).entrypoint([])
        )
        name = docker_tag_factory("containerspec-test-label-restore")
        detached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=False),
            backend=backend,
            syntax=syntax,
        )
        assert detached.cached is False
        # Only the inherited parent label is present; the image has no self label.
        assert _local_image_labels(detached.tag).get(SPEC_LABEL) == parent_spec_label

        restored = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=backend,
            syntax=syntax,
        )
        assert restored.cached is False
        restored_labels = _local_image_labels(restored.tag)
        assert SPEC_LABEL in restored_labels
        assert restored_labels[SPEC_LABEL] != parent_spec_label
        # The restored label hashes to this build's own content hash, which the
        # content-hashed tag already spells out.
        restored_hash = hashlib.sha256(restored_labels[SPEC_LABEL].encode()).hexdigest()[:16]
        assert restored.tag.endswith(f":sha-{restored_hash}")

        cached = await child_spec.build(
            DockerTarget(name=name, attach_spec_label=True),
            backend=_FailOnRebuildBackend(),
            syntax=syntax,
        )
        assert cached.cached is True
        assert cached.tag == restored.tag
