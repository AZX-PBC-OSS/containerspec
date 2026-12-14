# Installation

```bash
pip install containerspec          # spec generation, hashing, dockerfile rendering
pip install containerspec[build]   # + Docker image building (docker-py)
```

Requires Python 3.12+. The `build` extra installs `docker>=7.2.0` (docker-py),
needed for Docker daemon operations: local target cache lookups, `extra_tags`
aliasing, `pin_digest=True` digest resolution, and the `DockerBackend`
classic-builder fallback. A built-in `DockerTarget` build with
`BuildKitBackend` that needs no digest resolution (all references are pinned or
supplied through `resolved_digests=`, or `pin_digest=False`), bypasses the local
cache, and has no effective `extra_tags` needs only the buildx CLI and does not
import `docker` at all.

## Python dependencies

ContainerSpec always installs `tors>=0.23.4`, which backs fast linear-time
build-output redaction and sensitive-key matching for `ENV`/`ARG` names.
Prebuilt wheels are published for macOS (x86_64 and arm64), Linux (glibc and
musl, x86_64 and aarch64), and Windows (x64 and arm64). A platform without a
matching wheel builds `tors` from its source distribution, which requires a Rust
toolchain.

## Runtime requirements

ContainerSpec splits cleanly between local spec operations and build
operations. You can generate Dockerfiles and content hashes with nothing
installed but ContainerSpec and its Python dependencies; building requires
external tools depending on the target and backend.

| Operation | Requires | Docker daemon? |
|-----------|----------|----------------|
| `to_dockerfile()`, `content_hash()`, `tag()` | In-process (no Docker, no buildx) | No |
| `build(str)` / `build(DockerTarget)` | `docker buildx` CLI; `containerspec[build]` (docker-py) for daemon operations (cache lookup, `extra_tags`, digest resolution) and the classic-builder fallback | Yes (image is loaded into the daemon) |
| `build(RegistryTarget)` | `docker buildx` CLI (BuildKit) + credentials for the destination registry | A local builder needs one; a remote builder does not. No image is loaded locally |
| `build(FirecrackerRootfsTarget)` with `converter="mke2fs"` | `e2fsprogs` (`mke2fs`) + a build backend (`buildah` or `docker buildx`) | No |
| `build(FirecrackerRootfsTarget)` with `converter="oci2rootfs"` | Docker daemon + `oci2rootfs` container image (default `oci2rootfs:latest`) | Yes |
| `build(OciTarget)` | `docker buildx` CLI or `buildah` | No |

### Build backends

The backend executes the build. If you do not pass `backend=` to `build()`,
`auto_detect_backend(target=...)` selects one by checking `docker buildx version`
(and checking for `buildah` on `PATH` for non-Docker targets), falling back to
`DockerBackend` when `docker` or `buildx` is unavailable:

| Backend | How it builds | Default for | Requires |
|---------|---------------|-------------|----------|
| `BuildKitBackend` | `docker buildx build` CLI | `DockerTarget` and `RegistryTarget` (when `docker buildx version` succeeds) | `docker` CLI with `buildx` |
| `BuildahBackend` | `buildah bud` + `buildah push` | `FirecrackerRootfsTarget`, `OciTarget` (when `buildah` is on `PATH`) | `buildah` (Linux, daemonless) |
| `DockerBackend` | docker-py `client.images.build` | `DockerTarget` fallback (when `docker` or `buildx` is unavailable) | `containerspec[build]` (docker-py); declares `supports_buildkit = False` so `build()` automatically renders a non-BuildKit Dockerfile. `build()` reuses a client held here, forwards its own client when none is held, and raises `ValueError` if both are supplied and differ. |

For non-Docker targets, `auto_detect_backend()` prefers `BuildahBackend`, then
`BuildKitBackend` (when `docker buildx version` succeeds), then `DockerBackend`
(which will error for non-Docker output types — install `buildah` or
`docker buildx`). `RegistryTarget` is the exception: it requires
`BuildKitBackend` and raises an actionable `BuildError` instead of falling back.

On rootless Linux, `BuildahBackend` runs filesystem exports, `mke2fs` ext4
creation, and temporary-tree cleanup inside a Buildah user namespace, so
container UIDs/GIDs (including container-owned `0600`/`0700` files) are
preserved in the rootfs image. Rootful Linux and non-Linux hosts keep the
direct mount/copy path. Direct callers of
`BuildahBackend.solve_and_export(output_type="local")` on a rootless host must
remove the destination with `buildah unshare -- rm -rf -- <dest>`;
`FirecrackerRootfsTarget` performs that cleanup itself.

### Firecracker rootfs converters

`FirecrackerRootfsTarget` supports two `converter` modes for producing the ext4
image:

- `"mke2fs"` (default) — builds a local filesystem export, then packs it into
  ext4 with `mke2fs -d`. Requires `e2fsprogs` on the host. No Docker daemon.
- `"oci2rootfs"` — builds an OCI tarball, then converts it to ext4 inside an
  `oci2rootfs` container via `docker run`. Requires a Docker daemon and the
  `converter_image` (default `oci2rootfs:latest`). No host `e2fsprogs`. Handles
  full OCI whiteout semantics. Build an `oci2rootfs` image from
  [oci2rootfs](https://github.com/arcboxlabs/oci2rootfs) or provide your own via
  `converter_image=`.

## Notes

- `pin_digest=True` (the default) resolves the base image digest via docker-py
  (`client.images.get_registry_data`), so it needs the `docker` Python package
  when resolving against a Docker daemon. For daemonless targets (or when no
  Docker client is available), it gracefully degrades to the tag string; use
  `pin_digest=False` to disable digest resolution explicitly.
- `build()` is `async` — `await` it or wrap with `asyncio.run()`.
- `RegistryTarget` pushes through the built-in `BuildKitBackend` only: registry
  credentials come from the same Docker config `docker push` uses
  (`~/.docker/config.json`, or the `buildx` builder's own configuration), and
  auto-detection raises a `BuildError` instead of falling back to Buildah or the
  classic Docker builder.
- `MissingToolError` is raised when `mke2fs` or `buildah` is required but not
  on `PATH`. On a cache miss, `build()` checks the target's prerequisites
  (file-target locking, `mke2fs` for the `mke2fs` converter, `buildah` for
  `BuildahBackend`) before staging, so a missing tool fails fast; cache hits skip
  these preflights. `ImageSpec.build()` wraps build and export failures in
  `BuildError` with a concise failure reason in the message, exposing `.cmd`,
  `.stderr`, and `.returncode` for subprocess failures (`docker buildx`,
  `buildah`, `mke2fs`, `tar`, `oci2rootfs`) and `docker-py` `build_log` output
  on `DockerBackend`, plus `.dockerfile_path` (when written), while keeping the
  underlying exception chained on `__cause__`.

## Installing host tools

```bash
# e2fsprogs (for Firecracker rootfs mke2fs converter)
sudo apt-get install e2fsprogs          # Debian/Ubuntu
sudo dnf install e2fsprogs              # Fedora/RHEL

# buildah (daemonless builds for rootfs/OCI — BuildahBackend)
sudo apt-get install buildah            # Debian/Ubuntu
sudo dnf install buildah                # Fedora/RHEL

# docker buildx (default backend for Docker targets — BuildKitBackend)
# Install Docker Engine, which ships buildx: https://docs.docker.com/engine/install/

# oci2rootfs container image (for Firecracker rootfs oci2rootfs converter)
# Build from source: https://github.com/arcboxlabs/oci2rootfs
docker build -t oci2rootfs:latest https://github.com/arcboxlabs/oci2rootfs.git
```
