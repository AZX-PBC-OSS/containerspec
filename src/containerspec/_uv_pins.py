"""Built-in pinned ``uv`` release metadata.

``uv_pins.json`` is the source of truth. It is validated once at import into
``DEFAULT_UV_PIN``, and this module imports only the standard library so every
other module can depend on it without creating a cycle.
"""

from __future__ import annotations

import importlib.resources
import json
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, cast

_UV_IMAGE_REPOSITORY: Final[str] = "ghcr.io/astral-sh/uv"


def uv_image_ref(version: str) -> str:
    """Return the tag-only OCI reference for a uv release version."""
    return f"{_UV_IMAGE_REPOSITORY}:{version}"


@dataclass(frozen=True, slots=True, kw_only=True)
class UvPin:
    """Immutable metadata for the built-in pinned ``uv`` release.

    ``tarball_sha256`` is copied into a read-only mapping, so neither the
    caller's dictionary nor the instance can change it after construction.
    ``image_ref`` and ``pinned_image`` are derived from the stored fields.
    """

    version: str
    image_digest: str
    tarball_sha256: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "tarball_sha256", MappingProxyType(dict(self.tarball_sha256)))

    @property
    def image_ref(self) -> str:
        """Tag-only image reference, keyed the way ``parse_dockerfile_pins()`` keys pins."""
        return uv_image_ref(self.version)

    @property
    def pinned_image(self) -> str:
        """Digest-pinned image reference, the value a ``COPY --from=`` renders."""
        return f"{self.image_ref}@{self.image_digest}"

    def __hash__(self) -> int:
        return hash((self.version, self.image_digest, tuple(sorted(self.tarball_sha256.items()))))


def _json_object(value: object, *, name: str) -> dict[str, object]:
    """Narrow a decoded JSON value to a string-keyed object."""
    if not isinstance(value, dict):
        raise ValueError(f"uv_pins.json {name} must be a JSON object")
    entries = cast(dict[object, object], value)
    result: dict[str, object] = {}
    for key, entry in entries.items():
        if not isinstance(key, str):
            raise ValueError(f"uv_pins.json {name} keys must be strings")
        result[key] = entry
    return result


def _parse_uv_pin_document(data: object) -> UvPin:
    """Validate a decoded ``uv_pins.json`` object and return a :class:`UvPin`."""
    document = _json_object(data, name="document")
    version = document.get("version")
    if not isinstance(version, str):
        raise ValueError("uv_pins.json 'version' must be a string")
    image_digest = document.get("image_digest")
    if not isinstance(image_digest, str):
        raise ValueError("uv_pins.json 'image_digest' must be a string")
    raw_checksums = _json_object(document.get("tarball_sha256"), name="tarball_sha256")
    tarball_sha256: dict[str, str] = {}
    for target, checksum in raw_checksums.items():
        if not isinstance(checksum, str):
            raise ValueError(f"uv_pins.json tarball_sha256[{target!r}] must be a string")
        tarball_sha256[target] = checksum
    return UvPin(version=version, image_digest=image_digest, tarball_sha256=tarball_sha256)


def _load_default_uv_pin() -> UvPin:
    """Load and validate the committed ``uv_pins.json`` release metadata."""
    package = __package__ or "containerspec"
    raw: object = json.loads(
        importlib.resources.files(package).joinpath("uv_pins.json").read_text(encoding="utf-8")
    )
    return _parse_uv_pin_document(raw)


DEFAULT_UV_PIN: Final[UvPin] = _load_default_uv_pin()
