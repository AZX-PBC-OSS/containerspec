# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Smoke-check an installed containerspec artifact in an environment without ``docker``.

Run by ``scripts/verify_dist.py`` inside the isolated wheel and sdist install
environments it creates, for both local ``make build-check`` builds and release
artifact verification. Proves that a core (no ``build`` extra) install keeps
``docker`` out of the environment while the pure APIs (``to_dockerfile()``,
``content_hash()``, and ``tag()``) still execute, since ``docker`` is only a
lazy import inside ``build()``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import sys
from pathlib import Path


def main() -> int:
    if importlib.util.find_spec("docker") is not None:
        raise SystemExit(
            "smoke check failed: 'docker' is installed in an isolated core-runtime "
            "environment; it must only arrive via the 'build' extra"
        )

    import containerspec

    package_file: object = getattr(containerspec, "__file__", None)
    if not isinstance(package_file, str):
        raise SystemExit(
            "smoke check failed: containerspec.__file__ is missing; expected an installed package"
        )
    package_path = Path(package_file).resolve()
    env_prefix = Path(sys.prefix).resolve()
    if not package_path.is_relative_to(env_prefix):
        raise SystemExit(
            f"smoke check failed: containerspec loaded from {package_path}, "
            f"outside isolated environment {env_prefix}"
        )

    installed_version = importlib.metadata.version("containerspec")
    if containerspec.__version__ != installed_version:
        raise SystemExit(
            f"smoke check failed: containerspec.__version__ "
            f"({containerspec.__version__}) != installed distribution ({installed_version})"
        )

    spec = containerspec.ImageSpec.from_registry("python:3.12-slim", pin_digest=False).run_commands(
        "echo smoke"
    )
    dockerfile = spec.to_dockerfile()
    if "FROM python:3.12-slim" not in dockerfile:
        raise SystemExit(f"smoke check failed: unexpected Dockerfile:\n{dockerfile}")
    if not spec.content_hash():
        raise SystemExit("smoke check failed: content_hash() returned an empty digest")
    tag = spec.tag("example/smoke")
    if not tag.startswith("example/smoke:sha-"):
        raise SystemExit(f"smoke check failed: unexpected tag {tag!r}")

    print(f"OK: no-docker smoke check passed (version {installed_version}, tag {tag})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
