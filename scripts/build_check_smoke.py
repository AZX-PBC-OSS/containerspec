# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Smoke-check an installed containerspec artifact in an environment without ``docker``.

Run by ``make build-check`` inside the isolated wheel and sdist install
environments. Proves that a core (no ``build`` extra) install keeps ``docker``
out of the environment while the pure APIs — ``to_dockerfile()``,
``content_hash()``, and ``tag()`` — still execute, since ``docker`` is only a
lazy import inside ``build()``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util


def main() -> int:
    if importlib.util.find_spec("docker") is not None:
        raise SystemExit(
            "smoke check failed: 'docker' is installed in an isolated core-runtime "
            "environment; it must only arrive via the 'build' extra"
        )

    import containerspec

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
