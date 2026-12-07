# containerspec

Fluent, content-hashed image builder for Docker, Firecracker, and OCI.

ContainerSpec gives you a fluent, immutable `ImageSpec` API that mirrors Modal's
Image builder but targets any Docker daemon, BuildKit instance, or Buildah
(daemonless) for producing Docker images, Firecracker rootfs ext4 images, and
OCI tarballs. Every method returns a new frozen spec, and the spec is
content-hashed so the same configuration never rebuilds from scratch.

## Features

- **Fluent, immutable `ImageSpec`** — every method returns a new frozen spec.
- **Three output targets** — Docker image, Firecracker rootfs ext4, OCI tarball.
- **Three build backends** — `docker buildx` (BuildKit), `buildah` (daemonless),
  docker-py (fallback).
- **Multi-stage builds** — `with_stage()`, `from_stage()`, and
  `copy_from_stage()` compose build stages into a runtime image (with
  `copy_from_image()` for external registry images); stage changes bust the
  runtime cache.
- **Portable Dockerfile rendering** — `to_dockerfile()` emits BuildKit syntax
  and cache mounts by default; pass `buildkit=False` for plain portable
  Dockerfiles compatible with non-BuildKit builders (such as Modal, Beam, or
  legacy Docker).
- **Content-hashed `copy()`** — local files are hashed automatically; CI
  pipelines can pass pre-computed `content_hash=` values to skip construction-time
  hashing. Builds still require local sources.
- **All package managers** — apt, apk, dnf, brew, pip, uv pip, plus language
  toolchains: nvm/npm/pnpm (Node), rustup/cargo (Rust), uvx (Python tools).
- **Context-aware rendering** — cache mounts follow the active `USER`; `chown`
  gets a `USER root` sandwich under non-root users.
- **Content-hash caching** — same spec, same hash, no rebuild. The hash is the
  cache key across all targets.
- **Error diagnostics** — `ImageSpec.build()` wraps build failures in
  `BuildError`, preserving the underlying backend error (including `.cmd` and
  `.stderr`) on `__cause__` and recording the saved failed Dockerfile path on
  `.dockerfile_path` when written so you can inspect the exact generated
  instructions (and reproduce directly when no local `copy()` sources were
  staged). Do not put secrets in `.env()` or build layers, as Docker layers and
  saved debug Dockerfiles store values in plain text.

## Next steps

- [Installation](getting-started/installation.md) — runtime requirements matrix.
- [Quick Start](getting-started/quick-start.md) — Docker, OCI, Firecracker,
  multi-stage, and error handling examples.
- [API Reference](api-reference/containerspec.md) — auto-generated from
  docstrings.
