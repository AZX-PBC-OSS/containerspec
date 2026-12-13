"""Fixtures shared by the Docker integration modules."""

from __future__ import annotations

import subprocess
import uuid
from collections.abc import Callable, Iterator

import pytest

from tests.integration.helpers import _docker_rmi, _ensure_docker_available


@pytest.fixture(scope="session")
def _require_docker() -> None:
    """Gate a Docker integration module on one daemon availability check per worker."""
    _ensure_docker_available()


@pytest.fixture
def docker_tag_factory() -> Iterator[Callable[[str], str]]:
    """Generate unique per-test image repository prefixes and remove built tags on teardown."""
    created_prefixes: list[str] = []

    def _make(prefix: str) -> str:
        name = f"{prefix}-{uuid.uuid4().hex[:8]}"
        created_prefixes.append(name)
        return name

    try:
        yield _make
    finally:
        for name in created_prefixes:
            listed = subprocess.run(  # noqa: S603
                ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", name],  # noqa: S607
                capture_output=True,
                timeout=30,
                check=False,
            )
            if listed.returncode == 0:
                for line in listed.stdout.decode(errors="replace").splitlines():
                    tag = line.strip()
                    if tag and tag != "<none>:<none>":
                        _docker_rmi(tag)
