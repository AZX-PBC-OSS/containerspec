# ContainerSpec

Fluent, content-hashed image builder for Docker, Firecracker, and OCI.

ContainerSpec gives you a fluent, immutable `ImageSpec` API that mirrors Modal's
Image builder but targets any Docker daemon, BuildKit instance, or Buildah
(daemonless) for producing Docker images, Firecracker rootfs ext4 images, and
OCI tarballs, or for pushing an image straight to an OCI registry. Every method
returns a new frozen spec, and the spec is content-hashed so the same
configuration never rebuilds from scratch.

## Quick start

Build a Docker image and a Firecracker rootfs from fluent specs. `pin_digest=False`
keeps the examples offline (no registry digest resolution, no `docker` Python
package needed to compute the hash):

```python
import asyncio
from containerspec import ImageSpec, FirecrackerRootfsTarget

# --- Docker image ---
docker_image = (
    ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", pin_digest=False)
    .add_python("3.12")
    .uv_pip_install("vllm")
    .env({"HF_HOME": "/home/warden/.cache/huggingface"})
    .user(uid=1001, gid=1001, name="warden")
    .chown("/home/warden/.cache/huggingface")
    .entrypoint([])
)

# Local only, no Docker required:
print(docker_image.to_dockerfile())  # BuildKit Dockerfile (default)
print(docker_image.to_dockerfile(buildkit=False))  # plain portable Dockerfile
print(docker_image.tag("warden/vllm"))  # warden/vllm:sha-<16 hex chars>

# Build it (requires `pip install containerspec[build]` + docker buildx):
built = asyncio.run(docker_image.build("warden/vllm"))
print(built.tag, built.hf_home, built.uid)

# --- Firecracker rootfs (ext4) ---
rootfs_spec = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .apk_install("openrc", "util-linux")
    .run_commands("ln -s agetty /etc/init.d/agetty.ttyS0")
    .env({"TERM": "linux"})
    .user(uid=1000, gid=1000, name="warden")
    .entrypoint([])
)

rootfs = asyncio.run(rootfs_spec.build(FirecrackerRootfsTarget(path="./rootfs.ext4", size_mb=256)))
print(rootfs.path, rootfs.hash, rootfs.size_mb)
```

## Why

Building images for different package combinations (vLLM + flashinfer + torch
pins, SGLang + custom kernels, Alpine + openrc rootfs images, Rust CLI tools,
Node frontends, etc.) is repetitive. ContainerSpec gives you a fluent API that
mirrors Modal's Image builder but targets any Docker daemon, BuildKit instance,
or Buildah — and content-hashes the spec so cached targets can reuse the same
configuration without rebuilding from scratch.

Two specs that build the same layers in the same order produce the same content
hash whenever `pin_digest` / `client` digest resolution, `buildkit` mode,
`build_args`, `platform`, `target_stage`, and BuildKit `syntax` match (in portable
`buildkit=False` mode, `# syntax=` is omitted so portable hashes stay
syntax-neutral). The hash is the cache key for each locally cached target:
`build()` skips the build entirely when the artifact already exists, while a
`RegistryTarget` push always exports fresh. Note that with default
`pin_digest=True`, `DockerTarget` resolves the base image digest via the Docker
client (unlike daemonless file targets or a bare `spec.tag()` without `client`,
which hash the tag string), and `build()` derives `buildkit` from the selected
backend (`DockerBackend` sets `buildkit=False`) whereas `tag()` and
`content_hash()` default to `buildkit=True`. Pass the same `client` (or
`resolved_digests`), `buildkit` mode, `build_args`, `platform`, `syntax`, and
`target_stage` as `build()`, or read `BuiltImage.tag` directly, when you need an
exact tag match.

## Install

```bash
pip install containerspec          # spec generation, hashing, dockerfile rendering
pip install containerspec[build]   # + Docker image building (docker-py)
```

Requires Python 3.12+. The `build` extra installs `docker>=7.2.0` (docker-py),
needed for Docker daemon operations: local target cache lookups, `extra_tags`
aliasing, `pin_digest=True` digest resolution, and the `DockerBackend`
classic-builder fallback. ContainerSpec also installs `tors`, which backs fast
linear-time build-output redaction and sensitive-key matching for `ENV`/`ARG` names;
prebuilt wheels cover macOS (x86_64 and arm64), Linux (glibc and musl, x86_64
and aarch64), and Windows (x64 and arm64), while other platforms build it from
the source distribution and need a Rust toolchain. See
[Installation](https://AZX-PBC-OSS.github.io/containerspec/getting-started/installation/)
for the full runtime requirements matrix (buildx, buildah, e2fsprogs, oci2rootfs).

## API reference

See the generated
[API Reference](https://AZX-PBC-OSS.github.io/containerspec/api-reference/containerspec/)
for complete docstring-level signatures and types.

### `ImageSpec` methods

Every method returns a new frozen `ImageSpec` (the original is never mutated).
Install/package layers sort their package requirements within the layer so
reordering arguments does not change the hash, while `index_url` sources passed
as `extra_index_url`/`find_links` and `run_commands` preserve caller order.
Methods that take packages raise `ValueError` if called with no arguments.
Package URLs may not embed credentials (a passwordless SSH username such as
`git+ssh://git@host/repo` names the remote account and is allowed); pass build
secrets with `run_commands(..., mounts=[SecretMount(...)])` instead. Rejected
package operands are never echoed in the error message.

#### Construction

| Method | Returns | Notes |
|--------|---------|-------|
| `from_registry(base, *, pin_digest=True, distro=None, stage_name=None, context_dir=None, hash_copies=True, comment=None)` | `ImageSpec` | Classmethod. Start of a registry-backed chain. `pin_digest=True` pins `FROM` to the registry digest when a Docker client is available (degrades to the tag string when no client or `resolved_digests` is provided). `distro` declares the base distro family (`"debian"`, `"alpine"`, `"rhel"`, `"fedora"`, `"arch"`, `"opensuse"`, `"busybox"`) when `.user()` precedes package installs. `stage_name` optionally names the stage (`FROM <base> AS <stage_name>`). `context_dir` sets the default host root that later `copy()` sources and host `BindMount` sources resolve against, so a monorepo service directory can be used without changing the process working directory; it is inherited by `from_stage()` and overridable per `copy()` call or bind mount (see [Copying a subdirectory](#copying-a-subdirectory-with-an-explicit-context-root)). `hash_copies=False` skips construction-time host hashing for every auto-hashed `copy()` and host `BindMount(source=...)`, so a spec can be constructed and rendered without the local files (see [copy() with content hashing](#copy-with-content-hashing)); it is inherited by `from_stage()` and overridable there. Raises `ValueError` if `base` is not a `str`, is empty/whitespace, or is not a valid image reference (including a malformed `@<digest>` payload) or if `distro` is not a known family. `comment` attaches presentation-only rationale lines rendered directly above this stage's `FROM`; see [Stage and instruction comments](#stage-and-instruction-comments). |
| `from_stage(stage, *, stage_name=None, distro=None, pin_digest=None, context_dir=None, hash_copies=None, comment=None)` | `ImageSpec` | Classmethod. Start a stage inheriting `FROM <stage.name>` from an existing `StageSpec` (automatically registers the parent stage; the parent `FROM` is never treated as a registry image). `pin_digest` inherits `stage.spec.pin_digest` when omitted, so a child of a pinned stage pins its own `copy_from_image()` / `BindMount(from_image=...)` / custom-`uv` refs without forcing `--pull`, while a child of an unpinned stage still pulls; pass an explicit boolean to override. `stage_name` names the final stage and `distro` overrides the parent's distro. `context_dir` likewise inherits `stage.spec.context_dir` when omitted. `hash_copies` likewise inherits `stage.spec.hash_copies`, and an explicit boolean overrides it in either direction without rewriting the parent stage's layers. `comment` attaches this stage's own rationale above its `FROM` and never inherits the parent stage's comment, so one comment never labels two `FROM` lines. Raises `TypeError` if `stage` is not a `StageSpec`. |
| `with_stage(name, *, comment=None)` | `StageSpec` | Create a named build stage (`StageSpec`) from this spec for use in multi-stage builds. `comment` attaches presentation-only rationale above the stage's `FROM`, replacing any stage comment the spec already carries; `None` keeps it. See [Multi-stage builds](#multi-stage-builds) and [Stage and instruction comments](#stage-and-instruction-comments). |

#### Package managers / system installs

| Method | Returns | Notes |
|--------|---------|-------|
| `apt_install(*packages)` | `ImageSpec` | Debian/Ubuntu. Packages sorted and passed as positional argv. One atomic `RUN` running `apt-get update && apt-get install -y --no-install-recommends` with `DEBIAN_FRONTEND=noninteractive` scoped to that layer and `/var/cache/apt` + `/var/lib/apt` cache mounts; while mounted it also removes APT's `docker-clean` hook so the mount is not emptied, and when unmounted it chains a same-layer `apt-get clean && rm -rf /var/lib/apt/lists/*`. |
| `apt_update(*, no_cache=False, cache_bust_arg=None)` | `ImageSpec` | Debian/Ubuntu. One atomic `RUN` running `apt-get update && apt-get upgrade -y --no-install-recommends` with layer-scoped `DEBIAN_FRONTEND=noninteractive` and the same apt cache mounts (same mounted `docker-clean` removal, same-layer clean when unmounted). `no_cache=True` drops the mounts and the `docker-clean` removal so the base image's cleanup hooks survive, chaining a same-layer clean instead. `cache_bust_arg` names an `ARG` whose value re-runs the update layer, as described in [System update cache controls](#system-update-cache-controls). |
| `apk_install(*packages)` | `ImageSpec` | Alpine. Packages sorted and passed as positional argv. One exec-form `RUN` running `apk add`, with a `/var/cache/apk` cache mount; while mounted it passes `--cache-dir /var/cache/apk --update-cache` so apk caches indexes and `.apk` files in the mount instead of writing nothing (`--no-cache` bypasses the cache entirely), and when unmounted it passes `--no-cache`. |
| `dnf_install(*packages)` | `ImageSpec` | RPM distros (RHEL, Fedora, UBI). Packages sorted and passed as positional argv. One atomic `RUN` running `dnf install -y` with a `/var/cache/dnf` cache mount; while mounted it passes `--setopt=keepcache=True` (DNF otherwise deletes downloaded RPMs even inside the mount), and when unmounted it chains a same-layer `dnf clean all`. |
| `dnf_update(*, no_cache=False, cache_bust_arg=None)` | `ImageSpec` | RPM distros. One atomic `RUN` running `dnf upgrade -y` with the same dnf cache mount (`--setopt=keepcache=True` while mounted, same-layer `dnf clean all` when unmounted). `no_cache=True` drops the mount and that override, so dnf's own `keepcache=False` default applies. `cache_bust_arg` as for `apt_update()`. |
| `pacman_install(*packages)` | `ImageSpec` | Arch Linux. Packages sorted and passed as positional argv. One atomic `RUN` running `pacman -Syu --needed --noconfirm` with a `/var/cache/pacman/pkg` cache mount that drops `package-cleanup.hook` (same-layer `pacman -Scc --noconfirm` when unmounted). `-Syu` (not `-Sy`) because a partial upgrade against refreshed sync databases is unsupported on Arch. |
| `pacman_update(*, no_cache=False, cache_bust_arg=None)` | `ImageSpec` | Arch Linux. One atomic `RUN` running `pacman -Syu --noconfirm` with the same mounted cache handling (same-layer `pacman -Scc --noconfirm` when unmounted). `no_cache=True` drops the mount and the `package-cleanup.hook` removal. `cache_bust_arg` as for `apt_update()`. |
| `aur_install(*packages)` | `ImageSpec` | Arch User Repository (AUR). Packages sorted. Runs `yay -S --noconfirm` (requires `yay` in the image). |
| `zypper_install(*packages)` | `ImageSpec` | openSUSE. Packages sorted and passed as positional argv. One atomic `RUN` running `zypper --non-interactive install --no-recommends` with a `/var/cache/zypp` cache mount (same-layer `zypper clean -a` when unmounted). While mounted it prepends `zypper --non-interactive modifyrepo --all --keep-packages`, which rewrites every repository definition to keep downloaded packages — that `keeppackages` setting is written to `/etc/zypp/repos.d` and persists in the built image beyond the layer. |
| `zypper_update(*, no_cache=False, cache_bust_arg=None)` | `ImageSpec` | openSUSE. One atomic `RUN` running `zypper --non-interactive update` with the same mounted cache handling (the persistent repository-rewriting `modifyrepo --all --keep-packages` prelude while mounted, same-layer `zypper clean -a` when unmounted). `no_cache=True` drops the mount and the prelude, so `/etc/zypp/repos.d` is left untouched. `cache_bust_arg` as for `apt_update()`. |
| `brew_install(*packages)` | `ImageSpec` | Homebrew/Linuxbrew. Installs brew if missing by fetching the upstream `Homebrew/install` `HEAD` script (unpinned). Packages sorted. |
| `add_python(version, *, uv_version=None, uv_digest=None)` | `ImageSpec` | Installs Python via `uv` into `/opt/venv` (when running as root) or `{home}/.venv` (when a non-root user is active) and prepends it to `PATH`. By default, with `buildkit=True`, copies `uv`/`uvx` from a digest-pinned `ghcr.io/astral-sh/uv:<version>@sha256:...` image; with `buildkit=False`, downloads a pinned, SHA-256-verified `uv` release tarball instead of `COPY --from` so the Dockerfile stays single-stage and avoids external-image `COPY --from` for hosted remote builders (such as Modal — where `Image.from_dockerfile(..., registry_secret=...)` rejects multi-stage Dockerfiles — and Beam) (infers distro family from the base image when `distro=` is unset; installs `curl` only when `curl`, `wget`, and `python3` are all absent; non-root portable mode requires one of those three in the image). Pass `uv_version=` to select a specific `uv` release (tag-only unless its manifest digest is resolved through `pin_digest=True` or pinned explicitly with `uv_digest=`, which requires `uv_version=` and always stays pinned); explicit `uv_version=` is rejected with `buildkit=False`. Rendering raises `ValueError` on BusyBox bases — uv-managed Python needs a glibc or musl loader BusyBox lacks — so use an Alpine or Debian/Ubuntu base. |
| `uv_pip_install(*packages, index_url=None, extra_index_url=None, find_links=None, no_deps=False, no_build_isolation=False, pre=False)` | `ImageSpec` | Fast pip via `uv pip install` (targeting the active venv / environment) with `UV_LINK_MODE=copy`. Accepts PEP 508 requirements (specifiers, extras, markers), local wheel/directory specs, and direct URL/VCS references, sorted within the layer. `index_url`, `extra_index_url`, and URL `find_links` entries must be absolute `http`/`https`/`file` URLs without embedded userinfo, query strings, or fragments; `extra_index_url` and `find_links` keep the caller's order and duplicates. Renders `--index-url`, `--extra-index-url`, `--find-links`, `--no-deps`, `--no-build-isolation`, then `--prerelease=allow` when `pre=True`. Uses a uv cache mount when BuildKit is enabled and the active home is known; passes `--no-cache` whenever no mount is emitted. |
| `pip_install(*packages, index_url=None, extra_index_url=None, find_links=None, no_deps=False, no_build_isolation=False, pre=False)` | `ImageSpec` | Standard `pip install` with the same requirement and option contract as `uv_pip_install()`, rendering `--pre` instead of `--prerelease=allow`. Uses a pip cache mount when BuildKit is enabled and the active home is known; passes `--no-cache-dir` whenever no mount is emitted. |
| `uv_sync(*, locked=None, frozen=False, no_dev=False, no_install_project=False, no_install_workspace=False, no_editable=False, no_cache=False, compile_bytecode=False, active=False, group=None, only_group=None, no_group=None, extra=None, all_extras=False, package=None, all_packages=False, mounts=())` | `ImageSpec` | Installs a project's locked dependencies with `uv sync`, run from the `WORKDIR` that holds `pyproject.toml` and `uv.lock`. Renders one exec-form `RUN ["uv", "sync", ...]`, so an active `SHELL` cannot change it. `locked` defaults to `--locked` (requiring an up-to-date lockfile) unless `frozen=True` selects `--frozen` instead; `locked=False` passes `--no-locked --no-frozen` so uv can update the lockfile even when `UV_LOCKED` or `UV_FROZEN` is set on the image. Rejects the four uv flag conflicts (`locked=True` with `frozen`, `group` with `only_group`, `extra` with `all_extras`, `package` with `all_packages`) at construction. `group`/`only_group`/`no_group`/`extra` accept a name or a sequence, are validated against the PEP 508/735 name grammar, and are sorted and deduplicated so reordering never changes the argv or hash. `package` selects workspace members to sync for (`--package`) with the same name-or-sequence rules, and `all_packages=True` syncs every workspace package (`--all-packages`); with neither, uv's own default install set applies (the root project, or every member of a virtual workspace root). Never bootstraps `uv` and never adds `--active` implicitly. Uses a uv cache mount with `--link-mode=copy` and an explicit `--cache-dir` pointing at that mount when BuildKit is enabled and the active home is known (so `UV_CACHE_DIR` or `XDG_CACHE_HOME` cannot redirect uv into an image layer); a caller `CacheMount` on that same directory replaces the derived mount, and `--no-cache` is passed whenever no uv cache mount is emitted. `no_cache=True` bypasses the cache even when one is available, so a non-editable local package whose source changed is rebuilt instead of reinstalled from a stale cached wheel; it does not force a reinstall of dependencies already in the target `.venv`, it is unrelated to `build(no_cache=True)`, and a `CacheMount` on the active user's uv cache directory is rejected while it is set. `mounts` follows the same `CacheMount`/`SecretMount`/`BindMount` contract and `build()` secret rejection as `run_commands()`. See [Lockfile-driven dependency layers](#lockfile-driven-dependency-layers). |

Python requirements and indexes. `uv_pip_install()` and `pip_install()` pass
each requirement to `pip`/`uv` as a single exec-form argument, so PEP 508
requirements — specifiers, extras, environment markers, local wheels and
directories, and direct URL/VCS references — need no shell quoting:

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .copy("wheels/", "/app/wheels/")
    .copy("app/", "/app/")
    .pip_install(
        "/app/wheels/pkg-1.0-py3-none-any.whl[extra]",
        "./app",
        'httpx; python_version >= "3.12"',
        index_url="https://pypi.internal/simple",
        extra_index_url=["https://mirror.internal/simple"],
        find_links=["/app/wheels"],
        no_deps=True,
    )
)
```

Requirements are sorted within the layer so reordering arguments keeps the
content hash stable, while `extra_index_url` and `find_links` keep the caller's
order and duplicates because uv resolves indexes by priority. `index_url`,
`extra_index_url`, and URL `find_links` entries must be absolute `http`,
`https`, or `file` URLs and reject embedded userinfo, query strings, and
fragments (blocking presigned tokens and SAS keys). Requirement URLs reject
embedded userinfo (allowing passwordless SSH usernames such as
`git+ssh://git@host/repo`), while query strings and fragments (such as
`#sha256=` or `#subdirectory=`) pass through verbatim into the rendered
Dockerfile and `content_hash()` — do not put presigned wheel URLs with secret
query tokens directly in requirements.

For a project that already pins its dependencies in `pyproject.toml` and
`uv.lock`, `uv_sync()` installs the lockfile instead of a repeated package list
(see [Lockfile-driven dependency layers](#lockfile-driven-dependency-layers)).

#### System update cache controls

`apt_update()`, `dnf_update()`, `pacman_update()`, and `zypper_update()` attach
the manager's BuildKit cache mount and a cache-enabling prelude by default, so
repeated builds reuse downloaded packages. Two keyword-only options change that
for security-driven rebuilds:

```python
import asyncio

from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .arg("SECURITY_UPDATE", "2026-12-01")
    .apt_update(cache_bust_arg="SECURITY_UPDATE")
)

# A new value re-runs the update, leaving the layers above the ARG cached:
built = asyncio.run(spec.build("myapp", build_args={"SECURITY_UPDATE": "2026-12-14"}))
```

- **`cache_bust_arg="NAME"`** requires `NAME` to be declared with `.arg()` in the
  same stage that calls the update. Docker and BuildKit include active in-stage
  `ARG` values in subsequent `RUN` cache keys, and the rendered `RUN` leads with
  a `: "${NAME}"` no-op to make that dependency explicit (and avoid unused-`ARG`
  linter warnings). Because active in-stage `ARG` values also reach later `RUN`
  steps in the stage, a new value rebuilds those `RUN` steps too, while a `COPY`
  in between keeps its cache. `.arg("NAME")` therefore belongs directly above
  the update: everything before it in that stage stays cached, and parent stages
  follow the same rule if they also declare the same `ARG`. The no-op command
  runs under an explicit `/bin/sh -c` exec form, so a custom `SHELL` cannot
  break or hijack it. `ARG` scope resets at `FROM` in Buildah and classic Docker
  (`buildkit=False`), so a stage that builds `FROM` another stage must redeclare
  `.arg("NAME")`; a name that is undeclared, or declared only in a parent stage,
  raises `SpecValidationError` when the update method is called. Any active
  `ENV` of the same name emitted before the update (whether from `.env()` or
  from another layer such as `uv_pip_install()` or `add_python()`) shadows the
  `ARG` inside `RUN` and is rejected the same way. Offline validation cannot
  inspect an external base image's `Config.Env`, so use a dedicated token name
  not set by the base image (a base-image `ENV` of the same name shadows the
  `ARG` and can leave the update cached).
- **`no_cache=True`** leaves BuildKit cache mounts out entirely and skips the
  cache-enabling prelude, so the base image's own cleanup hooks stay intact
  (`/etc/apt/apt.conf.d/docker-clean`, pacman's `package-cleanup.hook`, zypper's
  repository `keeppackages` settings, dnf's `keepcache=False` default) and the
  update chains a same-layer cache clean instead. It is local to the layer that
  sets it: it cannot restore a file an earlier layer already removed, so an
  earlier mounted apt update in the same image has already deleted
  `docker-clean`. `no_cache=True` also cannot inspect an external base image's
  own package-manager config files, because those live in the registry image
  rather than in the spec.
Both options keep their keys out of the canonical payload and off the rendered
comment when they stay at their defaults, so existing specs keep their `v0.8.1`
hashes and build caches.

#### Language toolchains

| Method | Returns | Notes |
|--------|---------|-------|
| `nvm_install(version)` | `ImageSpec` | Installs Node.js via nvm using the version-tagged upstream `nvm` install script (not SHA-256 pinned; unlike `add_python()`, upstream script bytes are fetched floating at build time). Symlinks node/npm/npx to `/usr/local/bin` (or `{home}/.local/bin` when non-root). |
| `npm_install(*packages)` | `ImageSpec` | `npm install -g`. Packages sorted. Requires node on PATH (e.g. after `nvm_install`). |
| `pnpm_setup(pnpm_version=None, *, package_json=None)` | `ImageSpec` | Installs the pnpm CLI on its own, without installing a global package, for images that already provide Node and npm. As root it installs into the image's npm global prefix with `PNPM_HOME=/opt/pnpm` and both `/opt/pnpm/bin` and `/opt/pnpm` on `PATH`; as a non-root user it installs under `{home}/.local` with an explicit `--prefix` and puts `{home}/.local/share/pnpm/bin`, `{home}/.local/share/pnpm`, and `{home}/.local/bin` on `PATH`, so it works on `node:*-slim` after `user()` without `nvm_install()`. `pnpm_version` pins the bootstrap to an exact SemVer 2.0.0 release. `package_json` names a `package.json` already in the image whose `packageManager` field declares that release, so the pin lives in one place: a relative path resolves against the active `WORKDIR`, the host is never read, and the two arguments are mutually exclusive. A subsequent `pnpm_install()` runs its own pnpm bootstrap, so pass `pnpm_version=` to `pnpm_install()` or use `pnpm_install_lockfile()` to avoid replacing a manifest-derived release. The bootstrap always passes `--no-fund --no-audit`. A non-root account whose home cannot be resolved fails closed at render time. With BuildKit and a statically known home and owner, the `npm install -g` bootstrap mounts `$HOME/.npm` as a cache, so npm's `_cacache` stays out of the image layer. See [Lockfile-driven dependency layers](#lockfile-driven-dependency-layers). |
| `pnpm_install(*packages, pnpm_version=None)` | `ImageSpec` | Installs pnpm globally, then `pnpm add -g`. Packages sorted. pnpm store is cache-mounted with an explicit `--store-dir` in BuildKit mode, and its `npm install -g` bootstrap mounts `$HOME/.npm` as a cache too. `pnpm_version` pins the bootstrapped pnpm release to an exact SemVer 2.0.0 version such as `"9.12.0"`; without it, the latest release is installed. |
| `pnpm_install_lockfile(*, frozen_lockfile=True, prod=False, offline=False, ignore_scripts=False, store_dir=None, mounts=())` | `ImageSpec` | Installs a project's locked dependencies with `pnpm install`, run from the `WORKDIR` that holds `package.json` and `pnpm-lock.yaml`. Renders one exec-form `RUN ["pnpm", "install", ...]`, so an active `SHELL` cannot change it. Always names the lockfile mode: `--frozen-lockfile`, or an explicit `--no-frozen-lockfile` when `frozen_lockfile=False` so an image with `CI=true` cannot force a frozen install. Uses a pnpm store cache mount and an explicit `--store-dir` when BuildKit is enabled and the active home is known, so a preceding `PNPM_HOME=/opt/pnpm` cannot move the store into the image layer, and mounts pnpm's registry metadata cache beside it (`$XDG_CACHE_HOME/pnpm` from an active literal `ENV XDG_CACHE_HOME` declared in the spec or an ancestor stage, else `$HOME/.cache/pnpm`) so cold metadata lookups stay out of the image layer; `PNPM_HOME` never moves that cache, an expanded or unsafe `XDG_CACHE_HOME` omits the metadata mount rather than guessing, base-image `ENV XDG_CACHE_HOME` and runtime `.npmrc` `cacheDir` / `PNPM_CONFIG_CACHE_DIR` stay outside static scope (pass `mounts=[CacheMount(...)]` or declare `.env({"XDG_CACHE_HOME": ...})`), and an explicit `store_dir=` names the store directly (independent of home discovery), while a caller mount on either directory replaces the derived mount. Whenever the store is mounted, `--config.enable-global-virtual-store=false` is passed too so a workspace `enableGlobalVirtualStore: true` setting on pnpm >= 11 cannot symlink `node_modules` into the unmounted cache mount. pnpm's own store default applies whenever no store mount or `store_dir=` is given. `mounts` follows the same `CacheMount`/`SecretMount`/`BindMount` contract and `build()` secret rejection as `run_commands()`. See [Lockfile-driven dependency layers](#lockfile-driven-dependency-layers). |
| `yarn_install(*packages, yarn_version=None)` | `ImageSpec` | Installs yarn globally via `npm`, then `yarn global add`. Packages sorted. Requires node/npm on PATH. Yarn cache is cache-mounted, and its `npm install -g` bootstrap mounts `$HOME/.npm` as a cache in BuildKit mode. `yarn_version` pins the bootstrapped yarn release to an exact Yarn Classic `1.x` SemVer 2.0.0 release such as `"1.22.22"` (Yarn 2+ removed `yarn global`); without it, the latest release is installed. |
| `rust_install()` | `ImageSpec` | Installs Rust via upstream `https://sh.rustup.rs` (unpinned floating installer script). Sets `PATH` for `cargo`/`rustc`. |
| `cargo_install(*packages)` | `ImageSpec` | `cargo install`. Packages sorted. Requires rust on PATH (e.g. after `rust_install`). Cargo registry + git are cache-mounted. |
| `gem_install(*packages)` | `ImageSpec` | RubyGems (`gem install`). Packages sorted. Requires Ruby on PATH. |
| `go_install(*packages)` | `ImageSpec` | Go packages (`go install`, supports version pins such as `pkg@v1.2.3` and git URLs without embedded credentials). Packages sorted. Requires Go on PATH. Go build cache is cache-mounted. |
| `uvx_install(*packages)` | `ImageSpec` | Installs CLI tools persistently via `uv tool install <pkg>` (one call per package) into rootless-safe tool directories (`UV_TOOL_DIR`/`UV_TOOL_BIN_DIR`). Packages sorted. Uses a uv cache mount when BuildKit is enabled and the active home is known; passes `--no-cache` whenever no mount is emitted. |

Node package-manager pins. `pnpm_install()` and `yarn_install()` bootstrap the
manager itself with `npm install -g`, so pin it to make rebuilds reproducible:

```python
spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .apt_install("curl", "ca-certificates")
    .nvm_install("22")
    .pnpm_install("typescript", pnpm_version="9.12.3")
    .yarn_install("prettier", yarn_version="1.22.22")
)
```

Only an exact SemVer 2.0.0 release is accepted — dist-tags (`latest`), ranges
(`^9.12.0`), partial versions (`9.12`), and `v`/`=` prefixes are rejected at
construction because they would float the build away from the pin. For
`yarn_install()`, `yarn_version` must also be a Yarn Classic `1.x` release
because `yarn_install()` renders `yarn global add` (removed in Yarn 2+). The pin
is part of `layer_payload()` and therefore of `content_hash()`, so changing it
rebuilds the layer; omitting it selects the unpinned bootstrap. A
pinned pnpm install also passes `--config.global-bin-dir=PNPM_HOME/bin`, because
pnpm releases before 11 install global binaries into `PNPM_HOME` itself; the
override is scoped to that one `pnpm add` command. For a project that pins its
dependencies in `package.json` and `pnpm-lock.yaml`, `pnpm_setup()` installs the
CLI on its own and `pnpm_install_lockfile()` installs the lockfile (see
[Lockfile-driven dependency layers](#lockfile-driven-dependency-layers)).

#### Filesystem / metadata

| Method | Returns | Notes |
|--------|---------|-------|
| `arg(name, default=None, *, expand=False)` | `ImageSpec` | In-stage `ARG` build argument (`ARG <name>` or `ARG <name>=<default>`) declared after `FROM`. `$` in `default` is escaped as `\$` by default so literal values survive Docker build-time expansion; pass `expand=True` to opt in to build-time variable expansion such as `arg("SUB", "$BASE/app", expand=True)`. `build(build_args=...)` forwards values as `--build-arg`, so `expand=True` references resolve from an `ARG` default, a preceding `ENV`, a value passed to `build_args=`, or `--build-arg` passed to an external builder via `to_dockerfile()`. This is also the explicit declaration that brings a [file-global `ARG`](#file-global-build-arguments) into a stage's scope. Build arguments are **not** a secret channel: Docker records them in image history and provenance, so keep credentials out of `arg()`/`build_args` and use `SecretMount` with an external `--secret` instead. |
| `global_arg(name, default=None, *, expand=False)` | `ImageSpec` | File-global `ARG` declaration rendered once before the first `FROM`, after `# syntax=` and any `header`. Shared by every stage the file emits but never injected into one: a stage that reads the value still declares `.arg("NAME")`. `default` and `expand` behave as for `arg()`. Declaring a name twice with a different default or expansion raises `ValueError` without echoing either value. The prelude is root identity, so changing a global `ARG` invalidates every target that renders the file, including targeted builds. `ARG` is not a secret channel; see [File-global build arguments](#file-global-build-arguments). |
| `env(vars, *, expand=False)` | `ImageSpec` | `ENV`. Keys sorted for hash stability. `$` is escaped as `\$` by default so literal values survive Docker build-time expansion; pass `expand=True` to allow intentional build-time expansion such as `PATH=/app/.venv/bin:$PATH`. Do not put secrets in `.env()` — Docker layers and saved debug Dockerfiles store values in plain text. |
| `label(labels, *, expand=False)` | `ImageSpec` | `LABEL` metadata (`LABEL key="value"`, one sorted line per key). Keys follow an OCI-compatible allowlist (alphanumeric segments separated by `.`, `_`, `-`, or `/`) and reject the reserved `containerspec` prefix (any key starting with `containerspec`, case-insensitively); values are always double-quoted with `\` and `"` escaped, and `$` escaped too unless `expand=True` leaves `$VAR` / `${VAR}` references intact for `ARG`-backed metadata such as `GIT_SHA` or `BUILD_VERSION`. References then resolve from an `ARG` default, a preceding `ENV`, a value passed to `build(build_args=...)`, or `--build-arg` passed to an external builder via `to_dockerfile()`. Labels participate in `content_hash()` — compute the hash on the unlabeled spec first when stamping a version label (`base = ...; base.label({"org.opencontainers.image.version": f"sha-{base.content_hash()[:16]}"})`). Do not store secrets in `.label()`. |
| `comment(text)` | `ImageSpec` | Attach presentation-only rationale (a `str` or a sequence of lines) directly above the instruction that follows in the fluent chain. Consecutive calls share one slot, and a comment attached after the last layer trails the stage instead of being dropped. Lines are normalized like `to_dockerfile(header=...)`: blank lines become a bare `#`, lines already starting with `#` are kept, the rest are prefixed with `# `, and a line that would declare a parser directive (`syntax=`, `escape=`, `check=`) is rejected. Comments render in `to_dockerfile()` even with `comments=False`, which suppresses only the generated `# method(...)` annotations, and they never reach `content_hash()`, `tag()`, `build()`, the canonical payload, or a build-context Dockerfile. See [Stage and instruction comments](#stage-and-instruction-comments). |
| `run_commands(*commands, *, mounts=())` | `ImageSpec` | Chains multiple commands in one call into a single `RUN cmd1 && cmd2` layer (preserving order); call `.run_commands(...)` multiple times for separate `RUN` layers. `mounts` attaches typed BuildKit mounts in the order given, rendered before the commands: `CacheMount(target, *, sharing="locked", id=None, uid=None, gid=None, mode=None)` persists a cache directory (omitted from `buildkit=False` output), `SecretMount(id, *, target=None, required=False, mode=None, uid=None, gid=None)` exposes a caller-supplied build secret at `/run/secrets/<id>` (requires BuildKit; `build()` raises `ValueError` because it does not forward build secrets — render with `to_dockerfile()` and build externally with `--secret`), and `BindMount(target, *, source=None, from_stage=None, from_image=None, rw=False, content_hash=None, ignore=(), context_dir=None)` exposes host build-context files, an earlier stage, or an external image to the `RUN` without copying them into the image. Cache and secret mounts inherit the active non-root user's `uid`/`gid` unless set explicitly; an explicit value wins, and without explicit ownership an unknown non-root user omits cache mounts and rejects non-world-readable secret mounts at render time. A raw `--mount` or `--mount=...` flag in the leading Dockerfile `RUN` option region is rejected: pass `mounts=[...]` instead. Raises `ValueError` if called with no commands or an invalid mount field, and `TypeError` for a value that is not a `CacheMount`/`SecretMount`/`BindMount`. See [BuildKit mounts](#buildkit-mounts-cache-secret-and-bind). |
| `run_script(script, *, shell=None, mounts=())` | `ImageSpec` | One multiline `RUN` executed as a single program. BuildKit renders a quoted heredoc (`RUN <<'EOF' ... EOF`) whose delimiter is chosen so no script line can close it early; `buildkit=False` passes the script (or the heredoc expression naming an explicit interpreter) to the active shell as one argument. The body is verbatim content (indentation, blank lines, comments, and a leading `#!` are preserved), with only a missing trailing newline normalized so equal scripts hash equally; multi-line scripts follow ordinary shell exit-status rules (add `set -eu` for fail-fast), and non-string `script` raises `ValueError` (`SpecValidationError`). `shell=` names the stdin-reading interpreter argv (for example `"python3"` or `["/bin/bash", "-euo", "pipefail"]`); with `shell=None` the active `SHELL` applies (`/bin/sh -c` by default). A leading `#!` body requires BuildKit unless an explicit `shell=` is given, because the classic builder would treat it as a comment. `mounts` follows the same `CacheMount`/`SecretMount`/`BindMount` contract, validation, and `build()` secret rejection as `run_commands()`; the raw `--mount` guard applies to commands only, never to script bodies. |
| `workdir(path)` | `ImageSpec` | `WORKDIR`. |
| `chown(path, *, uid=None, gid=None)` | `ImageSpec` | `chown -R`. Both uid/gid must be set, or both omitted; numeric values must not exceed `2_147_483_647`. If omitted, resolved from the active user established by the nearest preceding `.user()` or `.switch_user()` layer, including a selection inherited from a parent stage. Raises `ValueError` when `.chown()` is called if no user has been selected — naming `switch=False` when an earlier `.user(..., switch=False)` created an account without activating it — or if the active user's numeric uid/gid is not statically known. Renders a `USER root` sandwich when a non-root user is active. |
| `user(*, uid, gid, name, alpine=False, create_home=True, home=None, shell=None, switch=True, system=False, on_conflict="error")` | `ImageSpec` | Creates group + user and sets the numeric `USER uid:gid`. Pass `alpine=True` for Alpine/BusyBox images (`addgroup`/`adduser -D` instead of `groupadd`/`useradd`) when `.user()` precedes package installs and `distro` was not set on `from_registry()`. Pass `system=True` to create a system account (`groupadd -r`/`useradd -r`, or `addgroup -S`/`adduser -S` on BusyBox); `uid`/`gid` are used verbatim rather than clamped, and a custom distro profile without the pure creation templates fails closed with a `SpecValidationError` naming the missing fields. Pass `on_conflict="reuse"` when the base image already occupies `uid`/`gid` (for example `ubuntu:24.04` and `node:22-slim` both ship `1000:1000`): a pure-POSIX preflight scans `/etc/group` and `/etc/passwd` completely before creating anything, reuses the group and account that already own `gid`/`uid` (which may carry different names), and creates only what is missing; a same-named group/user with different ids or an explicit mismatched `shell=` fails closed before any mutation. Direct reuse emits `ENV HOME` for the account's effective home unless one is already active (even with `create_home=False`, without creating that directory, while home caches and `BuiltImage.hf_home` stay disabled), while `switch=False` emits neither `USER` nor `ENV HOME` and requires the numeric spelling (`.switch_user("uid:gid")`) to activate. Hardened accounts can pass `create_home=False`, an absolute `home=` such as `/var/lib/app`, and an absolute `shell=` such as `/usr/sbin/nologin`; custom options render an idempotent `/etc/passwd` check and require a distro profile that defines them (all built-ins do). With `create_home=False`, creation still records `home` in `/etc/passwd` (driving runtime `$HOME`), while reuse leaves an existing entry untouched; render-time optional home cache mounts are omitted (pass an explicit `store_dir=` to `pnpm_install_lockfile()` to keep a BuildKit store cache mount and `--store-dir`, and an active literal `ENV XDG_CACHE_HOME` still mounts the metadata cache), `BuiltImage.hf_home` is `None`, and installers that render the home path raise `ValueError` until the directory is provisioned and opted into via `switch_user(..., home=...)` with matching `home` or explicit `ENV HOME`. Pass `switch="name"` to emit `USER <name>` instead of the numeric `USER uid:gid` default (`switch="numeric"` is an explicit alias for the default, with the same Dockerfile and content hash); numeric mount ownership, home resolution, `BuiltImage.uid`, and `BuiltImage.hf_home` are unchanged, and the name is restored after every `.chown()` root sandwich, including across `from_stage()` stages. Kubernetes cannot resolve a named `USER` before startup, so pair `runAsNonRoot: true` with an explicit numeric `runAsUser` (and `runAsGroup`). Pass `switch=False` to create and register the account without leaving the active user (root stays active, so root-privileged install steps continue): the `RUN` line emits account creation only, and a later `.switch_user(name)` (or numeric `"uid:gid"`, which is required for `on_conflict="reuse"`) activates it for ownership resolution, cache mounts, and `BuiltImage.uid` / `BuiltImage.hf_home`. After initial root with no user selected, bare `.chown()` fails eagerly and names `switch=False`; an earlier active user remains valid for ownership resolution. |
| `switch_user(user, *, home=None)` | `ImageSpec` | Bare `USER <user>` switch without creating an account; `home` must be an absolute path and must agree with any active `ENV HOME` or earlier `.user()` `/etc/passwd` home (mismatches raise `ValueError` at render time because bare `USER` does not change runtime `$HOME`). Passing `home=` for `root` or any zero uid spelling (`root`, `0`, `00`, `root:1000`, `0:1000`) raises `ValueError` at construction. Named users without a known numeric uid omit BuildKit cache mounts (preventing root-owned `EACCES` errors). Numeric switches such as `switch_user("1000:1000")` followed by cache/tool installers need a known home: an explicit `home=` or a preceding `.user(create_home=True)`. A deferred `on_conflict="reuse"` account must be activated by numeric `uid:gid`; because its existing `/etc/passwd` home is unknown, passing `home=` also requires a matching active `ENV HOME`. |
| `entrypoint(commands)` | `ImageSpec` | `ENTRYPOINT`. `None` omits it; `[]` renders `ENTRYPOINT []`. |
| `expose(*ports)` | `ImageSpec` | `EXPOSE`. Ports sorted. |
| `cmd(commands)` | `ImageSpec` | `CMD`. `None` omits it; `[]` renders `CMD []`. |
| `volume(*paths)` | `ImageSpec` | `VOLUME`. Paths sorted. |
| `healthcheck(cmd, *, interval=None, timeout=None, start_period=None, start_interval=None, retries=None)` | `ImageSpec` | `HEALTHCHECK`. `cmd` may be an exec-form sequence, a shell string, or `None` for `HEALTHCHECK NONE`. |
| `stopsignal(signal)` | `ImageSpec` | `STOPSIGNAL`. Accepts a Linux signal name (`"SIGTERM"`, `"term"`, optional single `SIG` prefix, case-insensitive) or an integer `1..64`; names and numbers are never cross-mapped (use the spelling the runtime expects). Rejects `bool`, `0`, `"09"`, `"SIGSIGTERM"`, `RTMIN+16`, Unicode digits, and control characters at construction. |
| `shell(commands)` | `ImageSpec` | `SHELL` as an exec-form JSON argv, applied to later shell-form `RUN` steps; its final argument must consume the command string (such as `"-c"` or `"/C"`). Built-in POSIX layers (`add_python()`, `chown()`, `user()`) are insulated from `Shell` layers declared in the spec or an ancestor stage: once one is active they render as an explicit `["/bin/sh", "-c", ...]` exec form, so a non-POSIX shell never breaks account creation or ownership fixes (base-image `Config.Shell` is not inspected). |
| `copy(src, dest, *, content_hash=None, chown=None, chmod=None, parents=False, ignore=None, context_dir=None)` | `ImageSpec` | `COPY` with content hashing. Supports a single path or sequence of paths (`COPY s1 s2 ... dest`); a sequence of two or more sources requires a directory destination ending in `/` (`docker build` rejects `COPY a b .`), while single-source destinations need not end in `/`. Optional `--chown=`, `chmod=` (three or four octal digits such as `"755"`/`"0755"`, canonicalized to four digits so both spellings render and hash alike; requires BuildKit, so `buildkit=False` rendering raises `ValueError`), `ignore` (glob exclusion patterns excluded from both content hashing and build-context staging: slash-free patterns like `"__pycache__"` or `"*.pyc"` match entry basenames at any depth; patterns with a leading `/` or `./` such as `"/dist"` or `"./out.txt"` or an internal `/` such as `"sub/*.py"` or `"sub/**/*.py"` are root-anchored and match relative POSIX paths with segment-aware `*` and recursive `**`; patterns ending in `/` like `"build/"` or `"/dist/"` exclude directories only, leaving same-named regular files intact; a leading `!` negates a pattern and rules apply in order with the last match winning, so `("*", "!app/")` keeps only the `app` tree; malformed or empty patterns like `"/"` or `"!"` raise `ValueError`), and `context_dir` (host root that resolves every source, defaulting to the spec's `from_registry()`/`from_stage()` root; absolute sources and `..` segments are rejected, symlinked sources and escaping symlinked directories fail closed, and the root never reaches the Dockerfile, staged names, or `content_hash()`). Invalid `src`, `dest`, `chown`, `chmod`, `ignore`, `context_dir`, or a non-`str` `content_hash` raise `ValueError` (a wrong container shape raises `TypeError`) when `copy()` is called, before any disk access; `content_hash` stays opaque and is never parsed as an OCI digest. Auto-hashed sources include file mode bits and empty dirs; a flat directory copy ignores its own root mode, while `parents=True` includes it, along with the mode of every directory preserved above the source, because BuildKit places them all in the image. `build()` re-verifies their staged bytes. Symlinks inside a copied directory must be relative and stay inside it; absolute targets, escaping targets, targets whose resolved intermediate prefixes leave the copied directory even if the final target re-enters it (such as `a -> .` with `link -> a/../<copied dir name>/file.txt`), and symlinked copy sources raise `ValueError`. Every source must exist locally for a cache-miss build. A spec constructed with `hash_copies=False` records an empty content hash for each auto-hashed source instead of reading it, so construction, rendering, hashing, and tagging never touch the disk (see [copy() with content hashing](#copy-with-content-hashing)). Pass `ignore=load_dockerignore(path)` to reuse a Docker-style `.dockerignore` file; `load_dockerignore(path, subdir=...)` rebases a repository-root file onto a subdirectory (see [Loading .dockerignore rules](#loading-dockerignore-rules)). `parents=True` renders `COPY --parents` so each source keeps its relative parent directories under a destination that must end in `/` (even for one source); an auto-hashed `parents=True` source may also be a glob (`*`, `?`, `[abc]`/`[a-z]`, a whole-segment `**`, and a trailing `/` matching directories only) that expands at construction time into the sorted, deduplicated literal paths it matches, so `copy("packages/*/pyproject.toml", "/app/", parents=True)` caches the matched manifests, a spelling that exists on disk stays literal, a glob that matches nothing raises `FileNotFoundError`, and cache-miss builds revalidate the match set before staging while warm cache hits return the cached artifact for the construction-time hash without disk I/O; sources must be relative paths below the context root without `..`, an absolute prefix, or an internal/trailing `.` segment, and an omitted `syntax=` promotes the directive to `docker/dockerfile:1.20`. Requires BuildKit: `buildkit=False` and `BuildahBackend` reject it, while `build()` stages fallback sources as `ctx_<sha256>/./<relative path>` so the synthetic prefix never reaches the image. See [copy() with content hashing](#copy-with-content-hashing) and [Preserving parent directories](#preserving-parent-directories-with-copyparentstrue). |
| `copy_from_stage(stage, src, dest, *, chown=None, chmod=None, expand=False)` | `ImageSpec` | `COPY --from=<stage>`. Supports single or multi-source paths and optional `--chown=` and `chmod=`; a multi-source destination must end in `/`, and `chmod=` requires BuildKit. `expand=True` opts `src` into strict `$NAME` / `${NAME}` build-time variable expansion (`dest` and the stage name stay literal). Raises `TypeError` if `stage` is not a `StageSpec`; a `ValueError` if a duplicate stage name has a conflicting spec. See [Multi-stage builds](#multi-stage-builds). |
| `copy_from_image(image, src, dest, *, chown=None, chmod=None, expand=False)` | `ImageSpec` | `COPY --from=<image>` from an external registry image without registering a build stage. Supports single or multi-source paths and optional `--chown=` and `chmod=`, which requires BuildKit; a multi-source destination must end in `/`. `expand=True` opts `src` into strict `$NAME` / `${NAME}` build-time variable expansion (`dest` and `image` stay literal). Rejects an `image` that matches a defined stage name (including a case variant or the final stage name) to prevent stage/registry ambiguity; use `copy_from_stage()` instead. Emits `COPY --from=<image>` in both `buildkit=True` and `buildkit=False` modes (or `COPY --from=<image>@sha256:...` when `pin_digest=True` and digests are supplied via `to_dockerfile(resolved_digests=...)` or resolved by a Docker client at build time). Supported by BuildKit and classic Docker / `DockerBackend`, but rejected by remote builders that disallow external-image `COPY --from`. |

#### Introspection / build

| Method | Returns | Notes |
|--------|---------|-------|
| `parent_stage()` | `StageSpec` (or `None`) | The registered stage whose `FROM` this spec builds on, resolved when the spec was started with `from_stage()`; `None` for a registry-backed spec. |
| `resolve_digests(*, client=None, resolver=None, buildkit=True, target_stage=None)` | awaitable (`dict[str, str]`) | **Async.** Resolves manifest digests once for every eligible unpinned image reference across the specs emitted for the selected target (the full graph by default), including base images, `copy_from_image()`, `BindMount(from_image=...)`, and custom `add_python(uv_version=...)` images when `buildkit=True` for specs with `pin_digest=True`. `target_stage` restricts collection, the `buildkit=False` compatibility check, and resolution to one named stage (matched case-insensitively and canonicalized to its declared spelling) and its transitive upstream stages, so unreachable references are never resolved or required; an invalid or unknown name raises `ValueError` before any I/O, and the full stage graph is still validated. Requires **exactly one** of `client` (Docker SDK client, offloaded via `asyncio.to_thread`) or `resolver` (sync or async callable `ref -> digest`; sync callables are offloaded via `asyncio.to_thread`). Fails closed with `RuntimeError` on `None`, empty, non-string, or malformed OCI digests (registered `sha256`/`sha512`/`blake3` digests require their exact lowercase hex payload); provider exceptions propagate unchanged. Pass the returned mapping into `to_dockerfile()`, `content_hash()`, `tag()`, or `build()` via `resolved_digests=`. When `target_stage` is set, pass that same target to `content_hash()`, `tag()`, or `build()`; a scoped mapping may not be complete for `to_dockerfile()`, which always renders and requires pins for the full stage graph. |
| `to_dockerfile(*, buildkit=True, syntax="docker/dockerfile:1.7", resolved_digests=None, header=None, comments=True)` | `str` | Renders a Dockerfile. Pure: no Docker or network I/O. With `resolved_digests=None` (default), renders tag-only references; pass `resolved_digests=` (for example from `await spec.resolve_digests(...)`) to emit digest-pinned `FROM`, `COPY --from`, and bind-mount `from=` references across all stages and layers where `pin_digest=True` (validates every entry and requires coverage of all eligible unpinned refs; extra valid entries are allowed). Default `buildkit=True` emits `# syntax=docker/dockerfile:1.7` (promoted to `docker/dockerfile:1.20` while any transitive stage copies with `parents=True`), BuildKit `--mount=type=cache` and `--mount=type=bind` flags, and, for `add_python()` without a custom `uv_version`, `COPY --from=ghcr.io/astral-sh/uv:<version>@sha256:...` (digest-pinned); pass `buildkit=False` to omit `# syntax=docker/dockerfile:1.7`, omit `--mount=type=cache` flags, and switch `add_python()` from `COPY --from=ghcr.io/astral-sh/uv:...` to a SHA-256-verified tarball download (avoiding implicit BuildKit directives, external-image `COPY --from`, and an implicit multi-stage `uv` bootstrap for single-stage remote builders such as Modal `Image.from_dockerfile(..., registry_secret=...)`; explicit `with_stage()`/`copy_from_stage()` graphs still emit multi-stage `FROM` blocks). A spec containing a `BindMount` is rejected in `buildkit=False` mode with `ValueError`, because silently dropping a bind mount would change what the command reads. `syntax=` overrides the `# syntax=` parser directive (for example `syntax="docker/dockerfile:1.10"` or a digest-pinned `syntax="docker/dockerfile:1.7@sha256:..."`); `syntax=None` omits the directive entirely for air-gapped builds where BuildKit's built-in frontend already supports the emitted features. Non-`None` values are validated as image references in both `buildkit` modes and reject injection or malformed digests with `ValueError`; `buildkit=False` omits the directive regardless of `syntax`, so callers forwarding both flags never break when they toggle the portable switch. The same `syntax` value participates in `content_hash()`, `tag()`, and `build()` identity in BuildKit mode when passed to those methods; passing it here alone never changes a hash computed without it. Explicit `copy_from_image()` layers still emit `COPY --from=<image>` (supported by BuildKit and classic Docker / `DockerBackend`, but rejected by remote builders that disallow external-image `COPY --from`). `header=` prepends presentation-only comment lines (a `str` or a sequence of lines) once per Dockerfile: after `# syntax=` when it is emitted, otherwise at line 1, always followed by a blank line before the first `FROM`. Blank lines become a bare `#`, lines already starting with `#` are kept, all other lines are prefixed with `# `, and parser-directive lines (`syntax=`, `escape=`, `check=`) are rejected (pass `syntax=` for the real directive). `comments=False` drops the generated per-layer `# ...` annotations (including layers whose only output is one) while keeping `# syntax=`, the header, stage comments declared on `from_registry()`, `from_stage()`, or `with_stage()`, instruction comments declared with `comment()`, and `#`/`#!` lines inside a `run_script()` body. These presentation controls never reach `content_hash()`, `tag()`, the canonical payload, `build()`, or the build-context Dockerfile a backend sends to a builder. See [Build backends](#build-backends) for backend-selected rendering during `build()`. |
| `content_hash(*, client=None, buildkit=True, resolved_digests=None, build_args=None, platform=None, syntax="docker/dockerfile:1.7", target_stage=None)` | `str` | Full sha256 hex (64 chars) of the canonical payload. `client`/`resolved_digests` and `buildkit` affect the hash: when `pin_digest=True` (the default), passing a Docker `client` resolves registry digests (matching `DockerTarget`), passing `resolved_digests=` uses pre-resolved digests directly with no network I/O (producing the exact same hash as `client=` returning those digests; passing both raises `ValueError`), and omitting both degrades to the tag string (matching daemonless targets); `buildkit=True` is the default, while `buildkit=False` produces a distinct hash matching `DockerBackend` (`supports_buildkit=False`). `build_args`, `platform`, and `syntax` shape the **root** identity only: build-argument values enter as sorted `sha256:<hex>` fingerprints (never raw, so credentials do not land in labels or sidecars), `platform` enters verbatim, and `syntax` enters through the rendered `# syntax=` directive in BuildKit mode while portable (`buildkit=False`) hashes stay syntax-neutral (a non-`None` `syntax` is still validated). Nested stage hashes stay invocation-independent. `target_stage` selects one named stage for the identity (looked up case-insensitively and resolved to its declared spelling): that stage and its transitive upstream stages hash, with any suppressed inner `stage_name` removed, and the file-global `ARG` prelude joins the identity too. With no global `ARG`, this matches direct standalone hashing for the standard `stage_name=None` `.with_stage(...)` idiom (while differing if a nested spec carries its own `stage_name`). No extra identity entry is recorded, so targeting the spec's own root stage equals the untargeted hash, and editing a downstream or sibling stage's layers leaves an upstream stage's hash unchanged. A global `ARG` declaration is the exception: it belongs to the whole file, so editing it on any stage changes every target's hash. Digest resolution, syntax promotion, and portable-rendering checks scope to the same reachable stages. An unknown or invalid stage raises `ValueError`, and the full stage graph is still validated first. `build()` derives `buildkit` from the selected backend (`True` by default for third-party `BuildBackend` implementations). Callers needing an exact match with `build()` should pass the same `client` (or `resolved_digests`), `buildkit` mode, `build_args`, `platform`, `syntax`, and `target_stage`, or read `BuiltImage.tag` directly. |
| `tag(name, *, client=None, buildkit=True, resolved_digests=None, build_args=None, platform=None, syntax="docker/dockerfile:1.7", target_stage=None)` | `str` | `{name}:sha-{hash[:16]}` without building. `name` must be an untagged repository name (`distribution/reference` grammar: lowercase path components, optional registry domain, at most 255 characters), so tags and digests are rejected with `ValueError`. Accepts the same `client`, `buildkit`, `resolved_digests`, `build_args`, `platform`, `syntax`, and `target_stage` inputs as `content_hash()` (`client` and `resolved_digests` are mutually exclusive). For content-hashed targets, `tag(name, ...)` matches `build(target, ...).tag` when given the same invocation inputs (and a targeted tag matches hashing the selected stage's spec with any suppressed inner `stage_name` removed and the file-global `ARG` prelude included, matching a standalone build for the standard `stage_name=None` `.with_stage(...)` idiom when the file declares no global `ARG`); an explicit `DockerTarget` or `RegistryTarget` tag takes precedence instead. |
| `build(target, *, client=None, backend=None, build_args=None, platform=None, syntax="docker/dockerfile:1.7", resolved_digests=None, pull=None, target_stage=None, no_cache=False, no_cache_filter=())` | awaitable | **Async.** Builds a Docker image, rootfs, OCI tarball, or registry-pushed image. Skips the build when a locally cached artifact already exists; registry pushes always export fresh. `build_args` are forwarded as `--build-arg` values (or docker-py `buildargs`) and change the root identity by value fingerprint only; they are **not** a secret channel, so use `SecretMount` with an external `--secret` for build secrets. `platform` selects the build platform for `--platform`-capable builders and joins the root identity. `syntax` stages the Dockerfile with the same `# syntax=` directive whose identity `tag()`/`content_hash()` compute. `resolved_digests` supplies pre-resolved manifests and, unlike `tag()`/`content_hash()`, may be combined with `client`: the digests replace `get_registry_data()` while the client still serves cache lookup, inspection, and `DockerBackend`, and a complete mapping pins daemonless `OciTarget`/`FirecrackerRootfsTarget` builds too. `pull=True`/`False` governs `--pull` when a build runs (on cache misses), overriding the default policy (pull only when the build still carries a tag-only external reference, scoped to `target_stage`'s reachable references when one is selected); `pull=None` keeps that policy. Because `pull` never affects identity, cache hits still return the existing artifact; use `pin_digest=True` (or `resolved_digests`) to invalidate caches on moving base tags. `target_stage` builds one named stage of a multi-stage spec, joins the identity exactly as in `tag()` (the selected stage and its transitive upstream stages, with any suppressed inner `stage_name` removed plus the file-global `ARG` prelude, matching a standalone build for the standard `stage_name=None` `.with_stage(...)` idiom when the file declares no global `ARG`), and enriches the returned `BuiltImage` (`uid`, `hf_home`) from that stage instead of the final runtime stage. The build then stages and renders only that reachable subgraph (whose final stage is `FROM ... AS <selected stage>`) and evaluates digest completeness, secret mounts, `COPY --parents` support, output redactions, the default pull policy, and the logged `base` against it, so an unreachable stage's local `copy()`/host bind sources are never stat'd or staged. `no_cache=True` and `no_cache_filter=(...)` bypass ContainerSpec's target cache and force a fresh export without changing the tag; every filtered stage must be reachable from `target_stage` or `SpecValidationError` is raised before any daemon, registry, or staging work, and the two controls are mutually exclusive, with `BuildahBackend`/`DockerBackend` rejecting a non-empty `no_cache_filter` with `ValueError` because `BuildKitBackend` is the only built-in backend that supports per-stage cache bypass. Invalid invocation values (`build_args`, `platform`, `syntax`, `pull`, `target_stage`, `no_cache`, and `no_cache_filter`) and malformed `resolved_digests` entries raise `ValueError`/`TypeError` before a Docker client is opened or a backend is detected; incomplete `resolved_digests` fails once the backend's rendering mode is known. If auto-detection selects `BuildahBackend` or `DockerBackend`, an unsupported non-empty `no_cache_filter` is rejected immediately afterwards, before any Docker client is opened. A build that emits a copy with `parents=True` is rejected on `BuildahBackend` the same way, before digest lookup, cache lookup, or staging. Raises `ValueError` immediately if the spec, or any stage a targeted build reaches, contains a `SecretMount`, because `build()` does not forward build secrets; render with `to_dockerfile()` and build externally with `docker buildx build --secret ...` or `buildah build --secret ...`. A client `build()` creates for a client-requiring target is closed on every exit path, after any in-flight Docker worker still leasing it finishes; a caller-supplied client (or one held by a supplied `DockerBackend`) is reused and never closed, and conflicting clients raise `ValueError`. Every build, including one with no `copy()` sources, runs against an isolated temporary build context that is removed afterwards. See [Build targets](#build-targets) and [Error handling](#error-handling-and-debugging). |

### `StageSpec`

A named build stage for multi-stage Dockerfiles, created by `with_stage()`:

```python
@dataclass(frozen=True)
class StageSpec:
    name: str
    spec: ImageSpec
```

Pass a `StageSpec` to `copy_from_stage()` to compose a build stage into a
runtime image. The stage's content hash is included in the canonical payload,
so changes to the stage's spec bust the cache. Both fields are validated when
the stage is constructed: an invalid stage name or a non-`ImageSpec` body
raises immediately.

### `DockerfileSpec`

A frozen, multi-target Dockerfile composed from named stages, created by
`DockerfileSpec.from_stages(...)`:

```python
@dataclass(frozen=True)
class DockerfileSpec:
    targets: tuple[StageSpec, ...]
    global_args: tuple[Arg, ...] = ()
```

| Member | Returns | Notes |
|--------|---------|-------|
| `from_stages(*stages, global_args=())` | `DockerfileSpec` | Compose one or more `StageSpec` targets into a single Dockerfile. `global_args` declares file-global `ARG` defaults rendered once before the first `FROM`. Raises `TypeError` for a non-`StageSpec` target or a malformed `global_args` sequence, and `ValueError` for an empty `targets`, a target name repeated in any casing, a global `ARG` name declared with conflicting values, or a union graph that would resolve ambiguously. See [Multi-target Dockerfiles](#multi-target-dockerfiles) and [File-global build arguments](#file-global-build-arguments). |
| `global_args` | `tuple[Arg, ...]` | The merged file-global `ARG` prelude: the declarations passed to `from_stages()` followed by every declaration on an emitted stage, deduplicated in first-seen order. |
| `global_arg(name, default=None, *, expand=False)` | `DockerfileSpec` | Return a new Dockerfile with one more file-global `ARG`. Behaves as `ImageSpec.global_arg()`, including fail-closed conflict detection and the non-secret warning. |
| `stages` | `tuple[StageSpec, ...]` | Every emitted stage in deterministic depth-first topological order, deduplicated case-insensitively. |
| `stage(name)` | `StageSpec` | Look an emitted stage up by name, matched case-insensitively; an unknown or invalid name raises `ValueError`. |
| `to_dockerfile(*, buildkit=True, syntax="docker/dockerfile:1.7", resolved_digests=None, header=None, comments=True)` | `str` | Render every stage once. Pure: no Docker or network I/O. Arguments behave as they do for `ImageSpec.to_dockerfile()`, and `resolved_digests` must cover every eligible unpinned reference in the file. The rendered file emits the merged global `ARG` prelude once before the first `FROM`. |
| `resolve_digests(*, client=None, resolver=None, buildkit=True, target_stage=None)` | awaitable | **Async.** Resolve each unique unpinned reference in the file once. `target_stage` narrows resolution to one target and its transitive upstream stages (a scoped pin map may be incomplete for whole-file `to_dockerfile()`). |

`DockerfileSpec` strips any suppressed inner `stage_name` recursively across
`targets`, `stages`, `stage(name)`, and nested stages so every handle in the
composed file shares one emitted identity. Construction also binds the merged
global `ARG` prelude to every target handle, so `df.stage("api").spec` renders
and hashes exactly the prelude `df.to_dockerfile()` emits. It deliberately has
no `build()`, `content_hash()`, or `tag()`: build a target with
`await df.stage("api").spec.build(...)`, so an image's identity stays the
identity of the stage it was built from.

## Build targets

`build()` accepts a target that determines the output format and result type.
Passing a bare string is a shortcut for `DockerTarget(name=...)`.

| Target | Constructor | Result type | Fields |
|--------|-------------|-------------|--------|
| `DockerTarget` | `DockerTarget(name, labels=None, *, tag=None, extra_tags=(), attach_spec_label=True)` (or `build("name")`) | `BuiltImage` | `tag`, `digest`, `hf_home`, `uid`, `cached` |
| `RegistryTarget` | `RegistryTarget(name, tag=None, oci_mediatypes=None, labels=None, attach_spec_label=True, *, extra_tags=())` | `PushedImage` | `tag`, `digest`, `digest_ref`, `spec_hash`, `hf_home`, `uid`, `cached`, `media_type` |
| `FirecrackerRootfsTarget` | `FirecrackerRootfsTarget(path, size_mb=1024, converter="mke2fs", converter_image="oci2rootfs:latest")` | `FirecrackerRootfs` | `path`, `hash`, `size_mb`, `cached` |
| `OciTarget` | `OciTarget(path)` | `OciArtifact` | `path`, `hash`, `cached` |

Targets validate their inputs when constructed: `DockerTarget.name` must be an
untagged repository name, its optional `tag` must be a valid OCI tag,
`extra_tags` must be a sequence of valid OCI tags (a bare string or other
non-sequence container is rejected), its `attach_spec_label` must be a bool, and
its optional runtime `labels` must be a
valid label mapping outside the reserved `containerspec*` namespace,
`RegistryTarget.name` must be an untagged repository name (a registry host and
`:port` are allowed), its optional `tag` must be a valid OCI tag, its
`extra_tags` must be a sequence of valid OCI tags, and `path` must be a
non-blank artifact path whose final component is not `.` or `..` and that
contains no NUL/CR/LF characters, and
`FirecrackerRootfsTarget.converter_image` must be a valid image reference. On a
cache miss, `build()` runs target preflights (file-target locking, `mke2fs` for
the `mke2fs` converter, `buildah` for `BuildahBackend`) before staging a build
context; cache hits skip them.

`BuiltImage` fields: `tag` (the resolved local reference: `{name}:{tag}` for an
explicit `DockerTarget` tag, otherwise `{name}:sha-{hash[:16]}`), `digest` (the
built image's ID in the local Docker daemon, `sha256:...`, or `None` when the
daemon did not report one, including a build that opened no docker-py client
and therefore never asked for the ID through docker-py; this is not a registry
digest), `hf_home` (`str |
None`, resolved from a statically known `HF_HOME` env var else
`{home}/.cache/huggingface` for the active user; `None` when the winning
`HF_HOME` uses variable expansion or a non-root user's home directory is not
statically known, including accounts created with `create_home=False`), `uid`
(`int | None`, resolved from the active user; `0` for root and `None` when the
numeric uid is not statically known), and `cached` (`True` when the build was
served from an existing artifact and `False` when it was exported fresh; custom
targets returning one of the built-in result dataclasses from a cache hit are
reported as `cached=True` too).

`DockerTarget.labels` attaches runtime-only image labels such as CI metadata.
They are applied when the image is exported, but never enter the content hash or
tag, so changing them alone reuses the cached image without relabeling it.
`attach_spec_label` (default `True`) applies the canonical
`containerspec.image_spec` label (exported as `SPEC_LABEL`) last so it cannot be
overridden; `False` exports only `labels` and leaves labels inherited from a
parent image in place.

`DockerTarget.extra_tags` adds further local daemon aliases beside the resolved
primary tag. Each `{name}:{extra_tag}` is applied on a fresh export and again on
a cache hit, so a mutable alias such as `latest` or `dev` can follow a
content-hashed image without making the primary tag mutable or bypassing the
cache. An alias already pointing at the image costs no tag request, an alias
that spells the resolved primary tag is skipped, and a failed tag fails the
build rather than returning a partly tagged image. `BuiltImage.tag` stays the
primary reference, and `extra_tags` never enters `content_hash()` or `tag()`.

`RegistryTarget.extra_tags` publishes further registry tags beside the resolved
primary reference from the same Buildx image export. Each `{name}:{extra_tag}`
resolves to the same manifest or image index, so `PushedImage` reports one
`digest`, `digest_ref`, and `media_type` for the primary reference and every extra tag. A
tag that spells the resolved primary tag is skipped, and `extra_tags` never
enters `content_hash()`, `spec_hash`, or the resolved tag. Buildx publishes the
references one after another when the build finalizes, so a failed or cancelled
push can leave a subset of the tags updated; ContainerSpec performs no rollback.

The local cache decision follows `tag` and `attach_spec_label`:

| `tag` | `attach_spec_label` | Primary reference | Local cache |
|-------|---------------------|-------------------|-------------|
| `None` | `True` | `{name}:sha-{hash[:16]}` | Hit only when the image carries this build's own `SPEC_LABEL` |
| `None` | `False` | `{name}:sha-{hash[:16]}` | Hit when the image does not carry that self `SPEC_LABEL`, including an image with an inherited parent `SPEC_LABEL` |
| explicit | `True` | `{name}:{tag}` | Never consulted; every build exports fresh |
| explicit | `False` | `{name}:{tag}` | Never consulted; every build exports fresh |

Switching `attach_spec_label` in either direction therefore exports exactly once
instead of reusing an image with the wrong label state, and any effective
`extra_tags` are then applied to the image the build exports or reuses. A Docker
image export needs `BuildKitBackend` or `DockerBackend`; `BuildahBackend` does
not support `output_type="docker"`.

`DockerTarget.needs_client` stays `True`, because a daemon connection is what
its cache and alias work needs and subclasses may rely on it. `build()` still
defers opening that client for the built-in `DockerTarget` + `BuildKitBackend`
pair, and opens one only for a daemon operation the build actually performs:
resolving tag-only image references, a local cache lookup, or applying
`extra_tags`. Backend detection and its compatibility preflights run
first and never open a client. A build with no digest resolution to perform
(all references pinned or supplied through `resolved_digests=`, or
`pin_digest=False`), that bypasses the local cache (an explicit `tag=`,
`no_cache=True`, or `no_cache_filter=...`), and that has no effective
`extra_tags` never imports the `docker` package and reports
`BuiltImage(tag=..., digest=None)`. Subclasses of `DockerTarget` or
`BuildKitBackend`, custom targets, and custom backends keep the conservative
`needs_client` behaviour.

`PushedImage` describes a registry push. `tag` is the full pushed reference
(`{name}:{tag}`), `digest` is the manifest or image-index digest Buildx reported
for the push, and `digest_ref` pins that digest as `{name}@{digest}` for
reproducible deploys; `spec_hash` is the 16-character content hash the image was
built from (the same value `content_hash()[:16]` returns for the same inputs).
`media_type` is the manifest media type the builder reported for the push, or
`None` when it reported none (older Buildx releases and custom backends may omit
`containerimage.descriptor`), so a caller can tell a single image manifest from
an image index without querying the registry. A present but malformed descriptor
or media type fails the build instead of being treated as `None`. `hf_home` and
`uid` follow the same enrichment and `None` semantics as `BuiltImage`. A `RegistryTarget` push is
never served from ContainerSpec's local target cache, so those results always
report `cached=False`.

## Push to a registry

`RegistryTarget` pushes the built image straight to an OCI registry instead of
loading it into the local Docker daemon. The digest and manifest media type are
read back from an isolated, bounded Buildx `--metadata-file` that is removed on
success, error, and cancellation, so callers get a verified, immutable reference
rather than a tag they would have to resolve themselves:

```python
import asyncio
from containerspec import BuildKitBackend, ImageSpec, RegistryTarget

spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).entrypoint([])

pushed = asyncio.run(
    spec.build(
        RegistryTarget(
            "registry.example.com/team/app",
            tag="1.4.0",
            extra_tags=("latest",),
            oci_mediatypes=False,
            labels={"org.opencontainers.image.revision": "3f9a1c"},
        ),
        backend=BuildKitBackend(provenance=False, sbom=False),
    )
)

print(pushed.tag)  # registry.example.com/team/app:1.4.0
print(pushed.digest)  # sha256:...
print(pushed.digest_ref)  # registry.example.com/team/app@sha256:...
print(pushed.media_type)  # application/vnd.docker.distribution.manifest.v2+json
```

`extra_tags=("latest",)` publishes `latest` beside `1.4.0` in the same export,
so every published reference resolves to the reported digest and `digest_ref`.

- **Backend**: through the built-in backends, a registry push runs only on
  `BuildKitBackend` (`docker buildx`).
  `auto_detect_backend()` selects it when `docker buildx version` succeeds and
  raises an actionable `BuildError` otherwise; a push never falls back to
  `BuildahBackend` or `DockerBackend`, which cannot publish an image reference.
- **Tag**: `tag=` names the pushed reference explicitly. When it is omitted the
  image is pushed as `sha-{hash[:16]}`, matching `DockerTarget`'s naming, and
  `PushedImage.tag` is the full pushed reference either way.
- **`extra_tags`**: publishes further tags beside the primary reference, as full
  `{name}:{extra_tag}` references in the same Buildx export, so a
  content-hashed primary tag and a mutable alias such as `latest` share one
  manifest or image index. `PushedImage` still reports the primary `tag` once,
  and every published tag resolves to the same `digest`, `digest_ref`, and `media_type`. A
  tag that spells the resolved primary tag is skipped. Buildx publishes the
  references one after another when the build finalizes, so a failed or
  cancelled push can leave a subset of them updated and ContainerSpec performs
  no rollback.
- **`oci_mediatypes`**: `None` (the default) keeps Buildx's media types, `True`
  forces OCI media types, and `False` forces a single Docker v2 manifest. A
  single manifest cannot carry attestations, so `oci_mediatypes=False` requires
  `BuildKitBackend(provenance=False, sbom=False)` and fails with
  `SpecValidationError` otherwise. Because a push cannot be undone, the result
  is also checked after the push: when the builder reports an image index or
  Docker manifest list media type, `oci_mediatypes=False` fails with
  `BuildError` naming that media type and warning that the image may already be
  in the registry as an index.
- **Attestations**: `BuildKitBackend(provenance=..., sbom=...)` controls the
  Buildx attestation flags. Enabling `provenance` or `sbom` (`True` or an
  attribute string) is supported only for `RegistryTarget` and `OciTarget`
  (rejected on `DockerTarget` and `FirecrackerRootfsTarget`) and bypasses
  ContainerSpec's local target cache without changing `content_hash()` or
  `tag()`. Passing `False` disables BuildKit defaults without bypassing local
  target caching, and omitting both (`None`) keeps BuildKit defaults without
  bypassing caching.
- **Base digest pinning**: `RegistryTarget` does not open a Docker client
  (`needs_client=False`), so `pin_digest=True` degrades to the tag string unless
  `resolved_digests=` or `client=` is supplied.
- **`attach_spec_label`**: `True` (the default) attaches the canonical
  `containerspec.image_spec` label last so it cannot be overridden; `False`
  pushes only `labels`. Runtime `labels` never enter `content_hash()`,
  `spec_hash`, or the resolved tag, though changing them changes the pushed
  image config and manifest digest.
- **No local cache**: a `RegistryTarget` push always exports fresh
  (`PushedImage.cached` is `False`), because the registry, not the local daemon,
  owns the artifact.

`FirecrackerRootfsTarget` and `OciTarget` write a sidecar
`{artifact}.containerspec.json` recording the hash, canonical spec, artifact
integrity metadata, and target parameters, alongside a persistent sibling
lockfile `.{artifact}.containerspec.lock` (used with POSIX `fcntl.flock` to
serialize cross-process artifact and sidecar publication). Subsequent builds
skip only when the artifact file exists with non-zero size and sidecar
verification passes — cache hits perform a full SHA-256 verification read of the
artifact, and sidecars fail closed (forcing a rebuild) if `artifact_size`,
`artifact_sha256`, or required target parameters (`size_mb`, `converter`, and
`converter_image` for `oci2rootfs`) are missing or mismatched. Cache-hit
verification logs `containerspec.cache.verify_start` and
`containerspec.cache.verify_complete` at `DEBUG`, and emits a
`containerspec.cache.verify_slow` `WARNING` (with `artifact`, `hash`, `size`, and
`elapsed_seconds`) when the verification read takes 5 seconds or longer.
File-target publication locking requires a POSIX platform; do not delete
`.{artifact}.containerspec.lock` during active builds (unlinking breaks `flock`
exclusion across inode swaps), and ignore `.*.containerspec.lock` /
`*.containerspec.lock` in `.gitignore` and build contexts.

`converter` selects how the Firecracker rootfs ext4 is produced:

- `"mke2fs"` (default) — builds a local filesystem export, then packs it into
  ext4 with `mke2fs -d`. Requires `e2fsprogs` on the host. No Docker daemon.
- `"oci2rootfs"` — builds an OCI tarball, then converts it to ext4 inside an
  `oci2rootfs` container via `docker run`. Requires a Docker daemon and the
  `converter_image` (default `oci2rootfs:latest`). No host `e2fsprogs`. Handles
  full OCI whiteout semantics.

Custom output targets can implement the `BuildTarget` protocol (`name`,
`needs_client`, `exists`, `export`, `result_from_cache`). Prefer implementing
`AtomicCacheTarget` (which adds `lookup_cache(*, hash, client) -> result | None`)
so cache lookup and result construction are race-free without a check-then-read
race between `exists()` and `result_from_cache()` (returned filesystem paths
remain mutable on disk after return). The locally cached built-in targets implement
`AtomicCacheTarget`; `RegistryTarget` always exports fresh and has no local lookup.
Legacy `BuildTarget` implementations without `lookup_cache()` continue to work
via `exists()` + `result_from_cache()`.
`BuildTarget.export()` also defines optional keyword-only `build_args`,
`platform`, `target_stage`, `no_cache`, and `no_cache_filter` parameters;
`build()` omits every one of them at its default (`None`, `False`, or empty) at
runtime on default builds so existing custom targets keep working without
changes, while custom implementers under strict static type checking should add
`build_args: Mapping[str, str] | None = None`,
`platform: str | None = None`, `target_stage: str | None = None`,
`no_cache: bool = False`, and `no_cache_filter: Sequence[str] = ()`.

## Build backends

The backend executes the build. If you do not pass `backend=` to `build()`,
`auto_detect_backend(target=...)` checks `docker buildx version` (and checks for
`buildah` on `PATH` for non-Docker targets), falling back to `DockerBackend`
when `docker` or `buildx` is unavailable:

| Backend | How it builds | Default for | Notes |
|---------|---------------|-------------|-------|
| `BuildKitBackend` | `docker buildx build` CLI | `DockerTarget` and `RegistryTarget` (when `docker buildx version` succeeds) | Supports all output types (`docker`, `oci`, `local`, `image`). Constructor: `BuildKitBackend(builder=None, cache_from=(), cache_to=(), provenance=None, sbom=None)`; `cache_from`/`cache_to` take Buildx cache specifications (`type=...` CSV records or registry references) emitted as repeated `--cache-from` / `--cache-to` flags. Exporting caches with `cache_to` requires a `docker-container` or `remote` buildx driver rather than the stock `docker` driver. `provenance`/`sbom` are Buildx attestation policies: `None` omits the flag and keeps Buildx's default, `False` disables BuildKit defaults without bypassing local target caching, and `True` or a CSV attribute string enables attestations (supported only for `RegistryTarget` and `OciTarget`, rejected on `DockerTarget` and `FirecrackerRootfsTarget`, and bypasses local target caching without changing `content_hash()` or `tag()`). Passing `url=` raises `NotImplementedError`; configure a remote `docker buildx` builder (e.g. `docker buildx create --driver remote ...`) and pass its name via `builder=`. |
| `BuildahBackend` | `buildah bud` + `buildah push` | `FirecrackerRootfsTarget`, `OciTarget` (when `buildah` is on `PATH`) | Daemonless. Does **not** support `output_type="docker"`. Linux-only. |
| `DockerBackend` | docker-py `client.images.build` | `DockerTarget` fallback (when `docker` or `buildx` is unavailable) | Docker target only; raises `BuildError` for non-Docker output types. Declares `supports_buildkit = False`, so `build()` automatically renders a non-BuildKit Dockerfile (`buildkit=False`) and uses the matching `buildkit=False` content hash/tag. Constructor: `DockerBackend(client=None)`; `build()` reuses a client held here, forwards its own client when none is held, and raises `ValueError` if both are supplied and differ. |

`BuildahBackend` supports rootless Linux. Filesystem exports, `mke2fs` ext4
creation, and temporary-tree cleanup run inside a Buildah user namespace, so
container UIDs/GIDs (including container-owned `0600`/`0700` files) are
preserved in the rootfs image instead of failing on host subordinate IDs.
Rootful Linux and non-Linux hosts keep the direct mount/copy path. Direct
callers of `BuildahBackend.solve_and_export(output_type="local")` on a rootless
host must remove the destination with
`buildah unshare -- rm -rf -- <dest>`; host-side removal can fail on
subordinate-UID files and directories. `FirecrackerRootfsTarget` performs that cleanup itself.

`build()` selects `buildkit` rendering and content-hash identity from the
backend's `supports_buildkit` setting (`True` by default for third-party
`BuildBackend` implementations). Built-in targets omit `build_args`,
`platform`, `target_stage`, `no_cache`, `no_cache_filter`, `push`,
`oci_mediatypes`, `metadata_file`, and `extra_tags` when calling
`BuildBackend.solve_and_export()` unless the target needs them, so existing
custom backends remain runtime-compatible with the other built-in targets on
default builds. A `RegistryTarget` always needs `push=True` and a
`metadata_file`, passes `oci_mediatypes` when configured, and passes
`extra_tags` only when the target has effective extras; a custom backend
for registry pushes must accept and honour those options. Custom `BuildBackend`
implementers under strict static type checking should add optional keyword-only
`build_args: Mapping[str, str] | None = None`,
`platform: str | None = None`, `target_stage: str | None = None`,
`no_cache: bool = False`, `no_cache_filter: Sequence[str] = ()`,
`push: bool = False`, `oci_mediatypes: bool | None = None`,
`metadata_file: str | None = None`, and
`extra_tags: Sequence[str] = ()`. The last option carries further
`<repository>:<tag>` references to publish from the same image export.
For non-Docker targets, `auto_detect_backend()`
prefers `BuildahBackend`, then `BuildKitBackend` (when `docker buildx version`
succeeds), then `DockerBackend` (which will error for non-Docker output types —
install `buildah` or `docker buildx`). `RegistryTarget` is the exception: it
requires `BuildKitBackend` and raises an actionable `BuildError` instead of
falling back.

## Build invocation options

Beyond the spec itself, `build()` (and `content_hash()` / `tag()`) accepts inputs
that describe *how* the image is built:

```python
import asyncio
from containerspec import BuildKitBackend, DockerTarget, ImageSpec

spec = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .arg("GREETING", "world")
    .run_commands('echo "hello $GREETING" > /etc/greeting')
)

built = asyncio.run(
    spec.build(
        DockerTarget("myapp", labels={"com.example.ci": "42"}),
        backend=BuildKitBackend(),
        build_args={"GREETING": "containerspec"},
        platform="linux/amd64",
        pull=False,
    )
)
# Matches BuildKit identity (pass buildkit=False to tag() when using DockerBackend):
assert built.tag == spec.tag(
    "myapp", build_args={"GREETING": "containerspec"}, platform="linux/amd64"
)
```

- **`build_args=`** is forwarded as `--build-arg`/`buildargs`. The root identity
  records a sorted `sha256:<hex>` fingerprint per value, never the raw value, so
  `content_hash()`/`tag()` match `build()` while image labels and artifact
  sidecars stay free of the argument. Nested stage hashes stay
  invocation-independent. Build arguments are **not** a secret channel: Docker
  records them in image history and provenance. Use `SecretMount` with an
  external `--secret` for build secrets. Non-empty build arguments are still
  scrubbed from command logs, build stderr, and `BuildError` diagnostics.
- **`platform=`** is validated as lowercase `os/arch[/variant]` (`linux/amd64`,
  `linux/arm64/v8`) and forwarded to `--platform`-capable builders. It joins the
  root identity and appears in the `containerspec.build.start` log.
- **`syntax=`** is the `# syntax=` frontend used to stage the Dockerfile, and in
  BuildKit mode it is part of the root `render_sha256`/tag, so
  `build(syntax=s).tag == tag(..., syntax=s)`. Portable (`buildkit=False`)
  rendering omits the directive, so portable hashes stay syntax-neutral. When
  the argument is omitted, a spec that uses `copy(parents=True)` promotes the
  directive to `docker/dockerfile:1.20` (where `COPY --parents` is stable); an
  explicit value, including `syntax=None`, is never promoted.
- **`resolved_digests=`** supplies pre-resolved manifests (for example from
  `await spec.resolve_digests(...)`). On `build()` it may be combined with
  `client=`: the digests replace `get_registry_data()` while the client still
  serves cache lookup, image inspection, and `DockerBackend`. A complete mapping
  also pins daemonless `OciTarget`/`FirecrackerRootfsTarget` builds. Entries are
  validated before any daemon work; completeness is checked once the backend's
  rendering mode is known.
- **`pull=`** governs `--pull` when a build runs (on cache misses), overriding
  the default policy of pulling only when the build still contains a tag-only
  external image reference (a targeted build evaluates only the references
  reachable from `target_stage`). Because `pull` never affects the content
  hash, cache hits still return the existing artifact — use `pin_digest=True`
  (or `resolved_digests`) to invalidate caches when a moving base tag updates.
- **`target_stage=`** builds one named stage of a multi-stage spec, forwarding
  `--target` (or docker-py's `target=`) and enriching `BuiltImage.uid` /
  `BuiltImage.hf_home` (and the same fields on `PushedImage` for a registry
  push) from that stage. The selected stage and its transitive upstream stages
  form the identity with any suppressed inner `stage_name` removed, plus the
  file-global `ARG` prelude, so a targeted build matches a standalone build of
  the stage for the standard `stage_name=None` `.with_stage(...)` idiom when the
  file declares no global `ARG` (while differing if a nested spec carries its
  own `stage_name` or another stage declares a global `ARG`). The build also
  stages and renders only that reachable subgraph, so a downstream or sibling
  stage's `copy()` sources, host bind mounts, references, and BuildKit-only
  layers are never read. See [Stage targeting and cache
  bypass](#stage-targeting-and-cache-bypass).
- Build-level **`no_cache=True`** and **`no_cache_filter=(...)`** force a fresh
  export instead of serving ContainerSpec's cached artifact. Neither changes
  `content_hash()`/`tag()`. See [Stage targeting and cache
  bypass](#stage-targeting-and-cache-bypass).

Runtime `DockerTarget.labels` and `DockerTarget.extra_tags` are non-hashing: a
labels-only change returns the cached image unchanged because the tag is
unchanged and the image is not relabeled, while extra aliases are applied to
whichever image the build exports or reuses.

### Stage targeting and cache bypass

`build()` can stop at a named stage and can force layers to rebuild:

```python
import asyncio
from containerspec import BuildKitBackend, ImageSpec

builder = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .run_commands("mkdir -p /out && printf 'compiled\\n' > /out/app")
    .with_stage("builder")
)
runtime = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy_from_stage(
    builder, "/out/app", "/usr/local/bin/app"
)

# Build only the builder stage; the runtime stage is not built.
built = asyncio.run(
    runtime.build("myapp-builder", backend=BuildKitBackend(), target_stage="BUILDER")
)
assert built.tag == runtime.tag("myapp-builder", client=None, target_stage="builder")

# Rebuild every layer while keeping the same tag.
rebuilt = asyncio.run(runtime.build("myapp", backend=BuildKitBackend(), no_cache=True))
assert rebuilt.cached is False
```

`target_stage` selects any stage reachable from the spec through `with_stage()`
and `copy_from_stage()` / `from_stage()` references (transitively), plus the root
spec's own `stage_name`. Names are matched case-insensitively and canonicalized
to the declared spelling before the flag is emitted, so a targeted build's tag
matches `tag(name, target_stage=...)` given the same client/digest and rendering
inputs. The identity is not a variant of the full build: selecting `builder`
hashes `builder` and its transitive upstream stages with any suppressed inner
`stage_name` removed, so with no global `ARG` prelude it equals
`builder.spec.content_hash()` for the standard `stage_name=None`
`.with_stage(...)` idiom (while differing from directly hashing a nested spec
that carries its own `stage_name`). Targeting the
spec's own root stage name therefore matches the untargeted tag, and editing a
downstream or sibling stage's layers leaves an upstream stage's tag unchanged.
The one exception is the file-global `ARG` prelude: it belongs to the whole
file, so changing a [global `ARG`](#file-global-build-arguments) on any stage
changes every target's identity. The selected stage, not the final runtime stage,
sources `BuiltImage.uid` and `BuiltImage.hf_home`.

A targeted build works only on the reachable subgraph. It stages and renders
just the selected stage and its transitive upstream stages, so the emitted
Dockerfile's final stage is `FROM ... AS <selected stage>`, and evaluates digest
completeness,
registered-digest lookups, secret mounts, `copy(parents=True)` support, output
redactions, the default `--pull` policy, and the `base` reported in the build log
the same way. A downstream or sibling stage's `copy()` sources and host bind
mounts are never stat'd or staged, so a targeted build succeeds even when those
paths do not exist, and an unreachable `SecretMount` or BuildKit-only layer
cannot fail it. The full stage graph is still validated first, so a conflicting
graph fails closed even when the selected stage is unrelated to the conflict.

The selected stage's own name, its upstream stages, and nothing else form the
`no_cache_filter` universe: a filter naming a downstream or sibling stage raises
`SpecValidationError` before any daemon, registry, or staging work, instead of
being forwarded to a builder that never sees that stage.

`no_cache=True` rebuilds every layer. `no_cache_filter=(...)` ignores cached
layers for the named stages, using the same case-insensitive lookup and
declared-spelling canonicalization as `target_stage`; unlisted upstream stages
keep their cached layers. Every named stage must be reachable from the targeted
stage, so a filtered build fails closed on a typo, a downstream stage, or a
sibling instead of passing a stage the builder never renders. Both bypass
ContainerSpec's local target cache: no
cache lookup runs, the artifact is exported fresh, `BuiltImage.cached` is
`False`, and `containerspec.build.cache_bypassed` is logged with the reason
(`"no_cache"`, `"no_cache_filter"`, `"explicit_tag"` for an explicit
`DockerTarget` tag, or combined values such as `"no_cache+explicit_tag"`).
Neither enters the content hash or tag. They are mutually exclusive, matching
buildx, which rejects whole-build and per-stage cache bypass together.

| Backend | `target_stage` | `no_cache` | `no_cache_filter` |
|---------|----------------|------------|-------------------|
| `BuildKitBackend` | `--target` | `--no-cache` | repeated `--no-cache-filter` |
| `BuildahBackend` | `--target` | `--no-cache` | rejected with `SpecValidationError` |
| `DockerBackend` | `target=` | `nocache=True` | rejected with `SpecValidationError` |

`BuildahBackend` does not enable `--layers` and docker-py's classic builder has
no per-stage equivalent, so both fail closed rather than rebuilding more or less
than the caller asked for. That rejection happens before any daemon work when a
backend is passed explicitly, immediately after auto-detection otherwise, and
again at a direct `solve_and_export()` call. Custom `BuildTarget` and
`BuildBackend` implementations receive the new inputs as optional keyword-only
arguments and ContainerSpec omits them at their defaults, so existing
implementations keep working on default builds (see [Build
targets](#build-targets) and [Build backends](#build-backends)).

## Multi-stage builds

Use `with_stage()` to create a named build stage, then `copy_from_stage()` to
pull artifacts from that stage into a runtime image (or `from_stage()` to
inherit directly from a stage). Stage names follow BuildKit's grammar (a letter
followed by letters, digits, `.`, `_`, or `-`), preserve their caller casing in
the rendered Dockerfile, and are compared case-insensitively: a case-variant
duplicate or a non-stage `FROM` / bare `copy_from_image()` reference that would
resolve to a stage raises `ValueError` before any network or staging work. The
stage is rendered as a `FROM ... AS <name>`
block before the runtime `FROM`; repeated references to the same stage
deduplicate to a single `FROM ... AS <name>` block (raising `ValueError` if a
duplicate stage name has a conflicting spec). For copying artifacts from an
external registry image without registering a build stage, use
`copy_from_image()` (which also pins external image digests when
`pin_digest=True` and a Docker client is available).

A common pattern is a heavy builder stage (compilers, dev dependencies) copied
into a slim runtime image:

```python
import asyncio
from containerspec import ImageSpec

# Builder stage: node toolchain that builds the frontend.
builder_stage = (
    ImageSpec.from_registry("node:22", pin_digest=False)
    .workdir("/app")
    .run_commands("npm install", "npm run build")
    .with_stage("builder")
)

# Runtime stage: nginx serving the built artifacts.
runtime = (
    ImageSpec.from_registry("nginx:alpine", pin_digest=False)
    .copy_from_stage(builder_stage, "/app/dist", "/usr/share/nginx/html")
    .expose(80)
    .entrypoint(["nginx", "-g", "daemon off;"])
)

print(runtime.to_dockerfile())
# Build it:
# built = asyncio.run(runtime.build("myapp"))
```

Rendered Dockerfile (note the `FROM ... AS builder` block precedes the runtime):

```dockerfile
# syntax=docker/dockerfile:1.7
FROM node:22 AS builder

# workdir("/app")
WORKDIR /app

# run_commands("npm install", "npm run build")
RUN npm install && npm run build


FROM nginx:alpine

# copy_from_stage("builder", "/app/dist", "/usr/share/nginx/html")
COPY --from=builder /app/dist /usr/share/nginx/html

# expose(80)
EXPOSE 80

# entrypoint(["nginx", "-g", "daemon off;"])
ENTRYPOINT ["nginx", "-g", "daemon off;"]
```

Multiple stages are supported — call `copy_from_stage()` once per stage. Changes
to a stage's spec change its hash, which busts the runtime cache:

```python
from containerspec import ImageSpec

builder_a = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
builder_b = (
    ImageSpec.from_registry("node:22", pin_digest=False)
    .workdir("/app")
    .run_commands("npm run build")  # extra step
)

stage_a = builder_a.with_stage("builder")
stage_b = builder_b.with_stage("builder")

runtime_a = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
    stage_a, "/app/dist", "/usr/share/nginx/html"
)
runtime_b = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
    stage_b, "/app/dist", "/usr/share/nginx/html"
)

assert runtime_a.content_hash(client=None) != runtime_b.content_hash(client=None)
```

### Build-time variables in copied sources

`copy_from_stage()` and `copy_from_image()` accept `expand=True` to allow
strict `$NAME` and `${NAME}` build-time variable references in `src`, for
example `/workspace/apps/$APP/dist` or `/artifacts/${SERVICE}/bin`. Only the
unbraced and braced variable forms are accepted: shell expansion modifiers
(`${APP:-fallback}`), command substitution, a lone `$`, invalid identifiers,
quotes, backslashes, whitespace, and newlines are rejected with `ValueError`,
and `dest` and a `copy_from_image()` image reference always stay literal.

```python
from containerspec import ImageSpec

builder = (
    ImageSpec.from_registry("node:22", pin_digest=False)
    .workdir("/app")
    .run_commands("npm run build")
    .with_stage("builder")
)
runtime = (
    ImageSpec.from_registry("nginx:alpine", pin_digest=False)
    .arg("APP")
    .copy_from_stage(builder, "/app/$APP/dist", "/usr/share/nginx/html", expand=True)
)
```

The generated `COPY --from=builder /app/$APP/dist ...` line is left verbatim for
the builder to expand against the `ARG` and `ENV` values in scope before the
copy. Declare the name in the stage with `arg()` and supply a value through
`build(build_args=...)` or `--build-arg` passed to an external builder (omitting
the in-stage `arg()` keeps `--build-arg` out of stage scope). BuildKit expands
an unset variable to an empty string and collapses adjacent separators: a
mid-path reference (`/app/$APP/dist` -> `/app/dist`) can fail the build when the
shortened path does not exist, whereas a trailing reference (`/out/$APP` ->
`/out/`) widens the copy to the entire parent directory.

`expand=True` is part of the layer's canonical identity: it emits
`, expand=True` in the generated `# copy_from_stage(...)` annotation and changes
`content_hash()`, while `expand=False` (the default) keeps every existing spec
byte-identical in rendering and hashing.

To build one named stage instead of the full runtime image, pass `target_stage=`
to `build()`; see [Stage targeting and cache
bypass](#stage-targeting-and-cache-bypass).

### File-global build arguments

`global_arg()` declares an `ARG` once for the whole Dockerfile. It renders
before the first `FROM`, after `# syntax=` and any `header`, and is shared by
every stage the file emits:

```python
from containerspec import Arg, DockerfileSpec, ImageSpec

base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).global_arg("APP", "app1")
builder = (
    ImageSpec.from_stage(base.with_stage("base"))
    .arg("APP")
    .run_commands("mkdir -p /out/$APP")
    .with_stage("builder")
)
runtime = (
    ImageSpec.from_registry("nginx:alpine", pin_digest=False)
    .arg("APP")
    .copy_from_stage(builder, "/out/$APP", "/usr/share/nginx/html", expand=True)
)

print(runtime.to_dockerfile())

df = DockerfileSpec.from_stages(
    runtime.with_stage("runtime"), global_args=[Arg("REGION", "eu-west-1")]
)
```

Rendered prelude for `df` (`global_args` passed to `from_stages` come first,
followed by declarations on emitted stages):

```dockerfile
# syntax=docker/dockerfile:1.7
ARG REGION=eu-west-1
ARG APP=app1

FROM alpine:3.20 AS base
...
```

Scope follows Docker's own rule. A global declaration is **not** injected into
any stage: `ARG` scope resets at every `FROM`, so a stage that reads the value
still declares `.arg("APP")`. That bare in-stage declaration is the explicit
hand-off from the file-global default to the stage. A stage may redeclare the
same name with its own default without conflicting with the global declaration,
because the two live in different scopes.

A name may appear only once in the prelude. Exact duplicates collapse in
first-seen order; declaring the same name again with a different default or
different `expand` raises `ValueError` naming the argument but never echoing
either value (a global `ARG` value can be sensitive). `DockerfileSpec` merges
its own `global_args` with declarations on every emitted stage, so a declaration
on one target is part of the whole file's prelude.

The prelude is root identity. Changing a global `ARG` changes `content_hash()`
and `tag()` for every target that renders the file, including a targeted build
of an unrelated stage, because the same prelude is emitted in that file too.
Nested stage hashes stay prelude-free, so a global change is one root identity
change rather than a change to every stage. Omitting global `ARG`s keeps a spec
byte-identical to previous releases in rendering and hashing.

`ARG` is not a secret channel: Docker records build-argument values in image
history and provenance. Keep credentials out of global defaults and
`build_args=`, and use a `SecretMount` with an external `--secret` instead.
Sensitive global defaults are still redacted from build diagnostics.

### Multi-target Dockerfiles

When several images share upstream stages (an `api` and a `worker` built from
the same `base` and `builder`), compose them into one Dockerfile with
`DockerfileSpec`. Each target is a `StageSpec`, so every stage keeps one
definition and one content hash:

```python
from containerspec import DockerfileSpec, ImageSpec

base = ImageSpec.from_registry("python:3.12-slim").with_stage("base")
builder = (
    ImageSpec.from_stage(base)
    .run_commands("mkdir -p /app && touch /app/artifact.txt")
    .with_stage("builder")
)
api = ImageSpec.from_stage(builder).cmd(["uvicorn", "app.main:app"]).with_stage("api")
worker = ImageSpec.from_stage(builder).cmd(["python", "-m", "app.worker"]).with_stage("worker")

df = DockerfileSpec.from_stages(api, worker)
print(df.to_dockerfile())
```

The emitted file carries each stage once, in emitted order:

```dockerfile
# syntax=docker/dockerfile:1.7
FROM python:3.12-slim AS base

FROM base AS builder

# run_commands("mkdir -p /app && touch /app/artifact.txt")
RUN mkdir -p /app && touch /app/artifact.txt

FROM builder AS api

# cmd(["uvicorn", "app.main:app"])
CMD ["uvicorn", "app.main:app"]

FROM builder AS worker

# cmd(["python", "-m", "app.worker"])
CMD ["python", "-m", "app.worker"]
```

Emission order is deterministic: depth-first topological order, deduplicated
case-insensitively, so shared upstream stages come before their first consumer
and sibling targets keep the order you listed them, `from_stages(api, worker)`
emits `base, builder, api, worker`. A target that is an ancestor of another
target is still emitted once, before its descendant, whichever order you list
them in. `df.stage("builder")` returns any emitted stage by name, matched
case-insensitively.

The union graph is validated when the `DockerfileSpec` is constructed, before
any I/O. A raw `ImageSpec` target (build it with `.with_stage(name)` first), an
empty or non-tuple `targets`, a target name repeated in any casing, two
different specs sharing a stage name, and a `FROM` / `copy_from_image()` /
`BindMount(from_image=...)` reference that another target's stage name would
shadow in the composed file all fail there with `TypeError`/`ValueError`
instead of rendering a Dockerfile a builder resolves differently.

`to_dockerfile()` accepts the same `buildkit`, `syntax`, `resolved_digests`,
`header`, and `comments` arguments as `ImageSpec.to_dockerfile()` and applies
them to the whole file, including promoting an omitted `syntax=` to
`docker/dockerfile:1.20` when any emitted stage copies with `parents=True`.
Every emitted stage also renders the stage comment and instruction comments its
spec carries, once, in emitted order.
`await df.resolve_digests(...)` resolves each unique unpinned reference once
across the emitted stages; pass `target_stage=` to resolve only one target and
its transitive upstream stages (a scoped pin map only covers that target's
reachable stages and may be incomplete for whole-file `to_dockerfile()`).

A composed file is one build context for every target, so a `copy()` source
renders as written and must be resolvable from the context you build with.
`context_dir` stays a host-side root that `ImageSpec.build()` applies while
staging sources; it never appears in the Dockerfile, so top-level targets rooted
at different directories cannot be built from one committed file and a single
build context.

`DockerfileSpec` renders and pins the file only: `ImageSpec` remains the owner of
`build()`, `content_hash()`, and `tag()`, so a target is built through its
stage. That keeps one committed Dockerfile as the single source of pins, which
Dependabot can refresh:

```python
import asyncio
from pathlib import Path

import docker

from containerspec import load_dockerfile_pins

client = docker.from_env()
pins = asyncio.run(df.resolve_digests(client=client))
Path("Dockerfile").write_text(df.to_dockerfile(resolved_digests=pins))

# Later, read the committed pins instead of resolving digests again.
pins = load_dockerfile_pins("Dockerfile")
built = asyncio.run(df.stage("api").spec.build("team/api", resolved_digests=pins))
```

See [Reading digest pins from a
Dockerfile](#reading-digest-pins-from-a-dockerfile) for the loader's
Dependabot coverage.

## copy() with content hashing

By default, `copy()` hashes local sources at spec construction time and includes
the hash in the canonical payload, so changing a copied file busts the cache automatically.
For auto-hashed sources, `build()` re-verifies staged sources against that
recorded hash and fails loudly if files mutated after spec construction so stale
tags are never built with different bytes. Three modes:

**1. Local file exists** — `copy()` hashes the file (or directory, recursively)
for you:

```python
from containerspec import ImageSpec

# ./app.py exists on disk; its content is hashed into the spec.
spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy("./app.py", "/app/app.py")
# The layer digest covers framed kind, mode, size, and contents; the spec's
# canonical payload separately includes the image-facing source name.
print(spec.layers[0].content_hash)
```

Editing `./app.py` and rebuilding produces a different hash, so `build()`
rebuilds instead of hitting the cache.

When copying a directory, pass `ignore=` with glob exclusion patterns to exclude
files or directories from both content hashing and build-context staging:

- Slash-free patterns like `"__pycache__"` or `"*.pyc"` match entry basenames at
  any depth.
- Patterns with a leading `/` or `./` (like `"/dist"` or `"./out.txt"`), or
  containing an internal `/` (like `"sub/*.py"` or `"sub/**/*.py"`), are
  root-anchored and match relative POSIX paths from the copied root with
  segment-aware `*` and recursive `**`.
- Patterns ending with a trailing `/` like `"build/"` or `"/dist/"` exclude
  directories only, leaving same-named regular files (for example
  `scripts/build`) and symlinks intact.
- `ignore=` applies only to directory sources, so passing it when no source is
  a directory raises `ValueError` (at construction time, or at build time when
  `content_hash=` or `hash_copies=False` skips hashing).
- A leading `!` negates a pattern and rules apply in the order given with the
  last match winning, so `("*", "!app/", "**/*.png", "!web/public/brand/*.png")`
  excludes everything except non-PNG files under `app/` and brand PNGs. An ignore list
  containing any `!` rule keeps the caller's exact order and duplicates; a
  purely positive list stays order-independent. An empty negation (`"!"`) raises
  `ValueError`.
- A directory excluded by an earlier rule but containing a re-included
  descendant is staged with only those descendants and keeps its original mode
  bits. An excluded directory with no included descendant is never staged. When
  no later negation can match below it, the excluded subtree is not read, so
  unreadable or symlink-laden pruned subtrees cannot break a copy.
- Malformed or empty patterns (for example `[z-a]`, `"/"`, `"//"`, or `"./"`)
  raise `ValueError` at construction time.

```python
spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
    "./app", "/app", ignore=("__pycache__", "*.pyc", "build/", "sub/**/*.log")
)
```

**2. User-provided hash** — skip local hashing when the digest is already known
(CI pipelines, pre-computed digests, or large trees you don't want to walk):

```python
from containerspec import ImageSpec

spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
    "./artifact.tar",
    "/app/artifact.tar",
    content_hash="sha256:abc123def456",
)
```

`content_hash=` skips the construction-time hash, and the supplied value is
trusted rather than recomputed at build time. `to_dockerfile()`,
`content_hash()`, and `tag()` stay pure in-memory operations. On a cache-miss
build, `build()` still stages local sources into the build context, so every
`copy()` source must exist on disk for that export.

With hashing enabled, if the source path does not exist **and** no `content_hash`
is provided, `copy()` raises `FileNotFoundError` with a message pointing at both escape
hatches:

```python
from containerspec import ImageSpec

try:
    ImageSpec.from_registry("base", pin_digest=False).copy("/nonexistent", "/app/x")
except FileNotFoundError as e:
    print(e)
    # copy() source '/nonexistent' does not exist. The file must exist at spec
    # construction time for content hashing. Provide a local path that exists,
    # pass content_hash= explicitly: copy('/nonexistent', '/app/x',
    # content_hash='sha256:...'), or construct the spec with hash_copies=False
    # to skip host hashing.
```

**3. Disk-free spec.** `hash_copies=False` applies the same escape hatch to
every copy and host bind at once. It is the switch for specs generated for a
remote CI builder, a dry-run render, or a build context that is not checked out
locally:

```python
from containerspec import BindMount, ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False, hash_copies=False)
    .copy("./app", "/app")
    .copy("dist/app.whl", "/wheels/")
    .run_commands("cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="./uv.lock")])
)

print(spec.to_dockerfile())  # never reads the local filesystem
```

Each auto-hashed `copy()` and host `BindMount(source=...)` records an empty
content hash, so the spec is byte-identical to spelling `content_hash=""` on
every one of them: the same layers, Dockerfile, canonical payload,
`content_hash()`, and `tag()`. Argument validation still runs eagerly, an
explicit `content_hash=` still wins. On a cache-miss local build, `build()` still
stages sources, so literal paths must exist and raw globs must be replaced with
the literal paths they should match. Source edits do not change this spec's
identity, and a warm ContainerSpec cache hit returns the earlier artifact without
staging them. Pass `no_cache=True` to force a fresh export of changed bytes, or
leave hashing enabled when edits should bust the cache automatically.
`from_stage()` inherits the policy, and either direction can override it without
rewriting the parent stage's layers.

### Host-path-independent source identity

The canonical payload records what each source contributes to the image, never
where it lives on the host: an auto-hashed directory source's identity is the
literal `"."` (Docker `COPY <dir> <dest>` copies contents only, never the
directory's own name) and a file source keeps its basename. Two specs built
from identical inputs staged from different scratch directories —
`/tmp/run-123/app.whl` and `/tmp/run-456/app.whl`, or `./build-a/out.whl` and
`./build-b/out.whl` — share one content hash and tag, so for an otherwise
unchanged copy layer, moving a source between host directories (including
relative subdirectories) does not recalculate the content hash. A build whose tag already exists therefore returns that image after canonical
rendering without staging a build context or exporting an image. When a build
does run, a source with no explicit `context_dir` stages at a
host-path-independent path (`ctx_<sha256>` for directories and
`ctx_<sha256>/<basename>` for files), so relocated identical sources emit
byte-identical `COPY` instructions for BuildKit layer cache reuse across runs. A
source resolved against an explicit `context_dir` keeps its repository-relative
path instead whenever the build can place it unambiguously, so its `COPY` and
bind `source=` selectors match the ones a raw `docker buildx build ... <repo>`
emits and can share BuildKit layers with it.
For an auto-hashed source, changing its content, kind, image-facing basename, or
mode bits does recalculate it. A flat directory copy ignores its own root mode
because Docker copies only its contents; with `parents=True`, the source
directory itself reaches the image, so its root mode participates in the hash,
as does the mode of every parent directory preserved above it.

With `parents=False`, a source passed with an explicit `content_hash=` is never
statted, so it canonicalises as a file: a directory keeps its basename instead of
`"."`, and a name containing a glob character (`artifact[1].whl`) is treated as a
pattern and kept verbatim. In that mode, literal explicit-hash paths still
discard their host parents; glob-like spellings retain the full source text, so
relocating those can recalculate the cache key.

A rendered `COPY` escapes glob syntax in an auto-hashed source name —
`artifact[1].whl` becomes `artifact[[]1].whl` — so Docker copies the file with
that literal name instead of whatever the pattern happens to match. An
explicit-`content_hash=` source is a pattern and keeps its glob spelling.

### Copying a subdirectory with an explicit context root

In a monorepo or a multi-service build, copying one service directory used to
need `os.chdir()` into it (or rewriting every relative source). `context_dir=`
resolves copy sources against an explicit host root instead, so the process
working directory never changes:

```python
from containerspec import ImageSpec, load_dockerignore

spec = (
    ImageSpec.from_registry("node:22", pin_digest=False, context_dir="./repo")
    .copy("web", "/app", ignore=load_dockerignore("./repo/.dockerignore", subdir="web"))
    .copy("scripts/entrypoint.sh", "/usr/local/bin/entrypoint.sh", chmod="755")
)
```

`context_dir` accepts a `str` or `os.PathLike[str]` and is normalized to an
absolute path at construction without touching the disk. It is inherited by
`from_stage()` and overridable per `copy()` call. Sources are joined to it
lexically: `"."` copies the root's contents, absolute sources and `..` segments
are rejected, and a symlinked source or a symlinked intermediate directory that
resolves outside the root fails closed with `ValueError` (the root itself may be
a symlink, such as a macOS `/var` temp directory or a linked checkout).
Existence and containment are checked only when sources are read, so an explicit
`content_hash=` stays disk-free.

The root participates in stage-conflict detection only: it never appears in the
Dockerfile, canonical payload, staged names, or `content_hash()`, so identical
trees copied from two checkouts render, stage, and hash identically. Two stages
that copy the same relative source from different roots are distinct work, so
two same-named stages whose copies differ only in `Copy.context_dir` raise the
usual stage-conflict `ValueError`.

### Preserving parent directories with `copy(parents=True)`

Plain `COPY` flattens basenames into the destination, so caching several
monorepo workspace manifests (`packages/a/pyproject.toml` and
`packages/b/pyproject.toml`) in one layer would collide. `parents=True` renders
BuildKit's `COPY --parents`, which keeps each source's relative directories
under the destination:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir="./repo")
    .workdir("/app")
    .copy("packages/*/pyproject.toml", "./", parents=True)
)
```

With hashing enabled, a glob source expands at construction time against the copy
context root, so the rendered instruction is `COPY --parents packages/a/pyproject.toml
packages/b/pyproject.toml ./` and both manifests keep their workspace paths.
Expansion is deterministic: sources keep the caller's order, each glob's matches
sort by relative path, and a path matched by two sources is copied once, so
`content_hash()`, `tag()`, and the Dockerfile are identical to passing the
matched literal paths in that order. A glob that matches nothing raises
`FileNotFoundError` naming the pattern.

Matching supports `*` for any run of characters inside one path segment
(dotfiles included), `?` for exactly one character, `[abc]` and `[a-z]` for a
character class, a whole `**` segment for zero or more directories, and a
trailing `/` to match directories only. A recursive `src/**/*.toml` therefore
selects manifests at every depth, while a matched directory brings its own
subtree, so `packages/**` selects `packages` instead of listing everything below
it. An embedded `**` and a malformed character class raise `ValueError` naming
the source. Symlinked directories reached through a wildcard are never followed;
name any symlinked workspace root explicitly as a literal path instead of
relying on a wildcard to traverse it.

Expansion is literal first: a source that exists under its exact spelling stays
that literal source even when its name contains `*`, `?`, or `[`, so a file
actually called `artifact[1].whl` is copied as itself. Only a spelling that does
not exist enters glob matching. `ignore=` applies to the expanded paths exactly
as it does to literal ones, and `parents=False` sources are always literal: a
missing glob spelling there suggests `parents=True` in the error message.

Because the match set is fixed at construction, a cache-miss `build()` re-runs
each glob-expanded layer's recorded patterns while it assembles the build context
and fails closed with `ValueError` before the builder runs when a file was
added, removed, or renamed in between. The message names the pattern, the
expected and actual match counts, and the first path that differed, so a drifted
tree cannot silently build a different image; warm cache hits return the cached
artifact for the construction-time hash without disk I/O. Without `context_dir=`,
glob revalidation (like literal copy staging) resolves relative to the working
directory at build time; pass `context_dir=` for working-directory-independent
builds.

An explicit `content_hash=` keeps its glob spelling raw and unescaped in
`to_dockerfile()`, so rendering stays disk-free. If no source exists under that
literal spelling, `build()` fails with `FileNotFoundError`: omit `content_hash=`
for automatic expansion, or enumerate the literal paths yourself.

`parents=True` requires a directory destination ending in `/` even for a
single source, because `--parents` appends the source's relative path to it.
Every source must be a relative path below the context root: an absolute path,
a `..` segment, and an internal or trailing `.` segment (for example `a/./b`)
raise `ValueError`, as does the context root itself (`.` or `./`), which has no
parents to preserve. A leading `./` stays valid and normalizes away, so
`./packages/a/pyproject.toml` and `packages/a/pyproject.toml` hash alike.

`--parents` is stable only from `docker/dockerfile:1.20`. When `syntax=` is
omitted, ContainerSpec promotes the `# syntax=` directive to that frontend
automatically (in `to_dockerfile()`, `content_hash()`, `tag()`, and
`build()`); an explicit `syntax="docker/dockerfile:1.7"` or `syntax=None` is
honoured verbatim, and choosing an older or custom frontend then becomes the
caller's responsibility. `buildkit=False` rejects the layer. `Copy(parents=True)`
is also not enabled on `BuildahBackend` (ContainerSpec does not probe Buildah
CLI versions), so `BuildahBackend` rejects the spec before digest lookup, cache
lookup, or staging; use `BuildKitBackend` or `parents=False`.

Staging keeps the image layout correct without handing the host tree to the
builder. A source with a `context_dir` is staged at its repository-relative
path whenever the layout allows it, exactly like any other `copy()`, so the
emitted selector matches a raw Buildx build of the same Dockerfile and the
staged bytes are shared with a covering `COPY .` of the same root. A fallback
source (no `context_dir`, a path conflict, or a differing selection) is staged
under a deterministic `ctx_<sha256>` prefix with its relative path appended,
and the instruction reads
`COPY --parents ctx_<sha256>/./packages/a/pyproject.toml /app/`: BuildKit strips
the prefix at the `/./` pivot, so the image gets `/app/packages/a/pyproject.toml`
and never a `ctx_*` wrapper. Each preserved parent directory is staged with its
host mode, so directory permissions match a raw build of the same repository.
Build-time re-verification hashes the staged bytes with the same parent-aware
identity, so a file, a directory, or a preserved parent directory's mode edited
after spec construction still fails loudly.

### Sharing BuildKit layers with raw `docker buildx build`

Every build runs against an isolated temporary context, never the caller's
checkout. With `context_dir=` set, a source whose repository-relative path can
be placed unambiguously is staged at that exact path inside the temporary
context, so the generated `COPY` and bind `source=` selectors are the ones a
raw `docker buildx build -f <spec.to_dockerfile()> <repo>` emits. BuildKit keys
`COPY` and `RUN` layers on those selectors and the selected file contents, so
`ImageSpec.build()` and a direct Buildx build of the same rendered Dockerfile
can share one external `type=local,mode=max` cache in either direction. No
public flag turns this on: it follows from `context_dir=` and keeps the
isolated temp-context guarantees, so the host directory is never handed to a
builder.

Sources without a `context_dir` keep synthetic `ctx_<sha256>` names. A source
also falls back for a path conflict or differing copy selection, or when its
`Dockerfile` path is reserved by an embedded generated Dockerfile. A
context-root source falls back when any sibling does, so `COPY .`
never captures synthetic siblings. Those names do not match a raw Buildx
context, so set `context_dir=` for the sources you want to share.

Layer cache sharing also needs LLB parity from the caller, because `build()`
only controls the spec and the staged context:

- **Identical copy selection.** Pass the repository's `.dockerignore` rules to
  `copy(ignore=...)` (with `subdir=` for a subdirectory source) so `build()`
  stages exactly the files a raw Buildx build of the same context copies. A
  source filtered differently produces a different `COPY` layer even when the
  Dockerfile matches.
- **Identical frontend, platform, and build arguments.** Pass the same
  `syntax=` (the `# syntax=` frontend is part of LLB), `platform=`, and
  `build_args=` to `build()` and to the raw Buildx invocation.
- **A shared external cache exported in `mode=max`.** Configure the cache on
  both sides: `BuildKitBackend(cache_from=(...), cache_to=(...))` for `build()`
  and `--cache-from` / `--cache-to type=local,...,mode=max` for the raw build.
  Exporting needs a `docker-container` or `remote` driver, and `mode=max` is
  what exports the intermediate layers that `RUN` cache hits rely on.

### Loading .dockerignore rules

`load_dockerignore()` translates a Docker-style `.dockerignore` file into
patterns for `copy(..., ignore=...)`:

```python
from containerspec import ImageSpec, load_dockerignore

spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
    ".", "/app", ignore=load_dockerignore("./.dockerignore")
)
```

The supported subset mirrors Docker's parser: blank lines and column-1 `#`
comments are skipped (an indented `#` is a literal rule, as in Docker); rules
match relative to the copied directory's root, with slash-free rules (`*.md`,
`build`) matching the root only — Docker's behaviour, distinct from
`.gitignore` — while rules containing `/` or `**` are root-relative, so
`**/*.md` matches at any depth; a trailing `/` is dropped (Docker ignores it
rather than restricting the rule to directories); `*` and `?` stay within one
path segment, `**` crosses segments only when it is a whole path segment
(`**/foo`, `foo/**`, `a/**/b`), and `[^...]` character classes are supported. A
leading `!` re-includes paths excluded by an earlier rule: rules apply in file
order and the last match wins, so a deny-by-default `*` followed by `!app/` and
`!web/public/brand/*.png` ships exactly those paths. Whitespace after `!` is
dropped (`! app/` negates `app`), `!!foo` negates the literal path `!foo`, and a
negated rule must still name a path. A rule that does not itself start with `!`
keeps a literal `!` in its first path segment (`/!secrets/key.txt`,
`./!secrets/key.txt`) as part of the path, and is anchored so `copy()` never
reads it as a negation. Re-excluding an ancestor after a deeper
re-inclusion (for example `a`, `!a/b`, `a`) strictly excludes `a/b` under
last-match-wins semantics, intentionally stricter than Docker/Moby's daemon
(which still includes `a/b`). A slash-free pattern passed straight to
`copy(ignore=...)` instead matches entry basenames at any depth (see the `copy()`
row above), so moving a rule between the two APIs can change what is excluded
and hashed.

Unsupported or ambiguous syntax fails closed with a `ValueError` citing
`{path}:{lineno}`: empty negation (`!`, `! `), backslash escapes, `..` path
segments, `**` embedded in a path segment (`a**b.txt`), degenerate rules (`.`,
`/`, `!./`, or empty after normalization), `[!...]` character-class negation, and
unclosed or malformed character classes. File read and decode errors
(`FileNotFoundError`, `UnicodeDecodeError`) propagate unchanged.

**Rebasing onto a subdirectory.** `load_dockerignore(path, subdir="web")`
rewrites every rule so one root file also applies when only `web/` is copied:

```python
spec.copy("web", "/app", ignore=load_dockerignore("./.dockerignore", subdir="web"))
```

The rebase is each rule's exact segment-level derivative, never a string prefix
strip: `subdir="web"` turns a `**/web/dist` rule into the pair `**/web/dist`
and `/dist`, keeps ancestor and `!` re-inclusion rules working, and preserves
file order for last-match-wins semantics. A rule that already matched `web`
itself (or an ancestor, or ends in a trailing `**`) covers everything below it
and becomes the universal `**`; a rule that cannot match inside is dropped. The
result selects exactly the entries that copying the whole tree and looking under
`web/` would keep, so the same file works for either copy. `subdir` is a literal
directory path — `None`, `"."`, and `"./"` return the unchanged root
translation, repeated `/` and `.` segments collapse, and glob metacharacters are
ordinary directory-name characters. Every rule is still validated even when the
subdirectory drops it, and an empty, whitespace-only, absolute,
backslash-separated, control-character, or `..`-containing `subdir` raises
`ValueError`.

### Symlinks in copied directories

Symlinks inside a copied directory are staged verbatim, so they must use a
relative target that stays inside the copied tree (`link -> target.txt`,
`sub/link -> ../shared.txt`). Intra-tree cycles such as `loop -> .` are fine.

Absolute targets, targets that escape the tree such as `../outside.txt`, and
symlinked copy sources raise `ValueError`: the staged context would otherwise
link outside itself. So do targets that leave the tree on the way and re-enter
it by name, such as `a -> .` with `link -> a/../<copied dir name>/file.txt` (or
the nested `sub/a -> ..` equivalent): every intermediate directory is resolved
before the target as a whole and must stay inside the copied tree. Pass the
resolved target path (or its parent directory) instead of a symlink source.
`ignore=` is applied first, so a link inside a pruned excluded subtree is never
validated or staged.

## Context-aware rendering

Dockerfile is a stateful, sequential format — `USER`, `WORKDIR`, and `ENV`
persist for all subsequent layers. ContainerSpec tracks this accumulated state
(`RenderContext`) so each layer renders with correct paths, cache mounts, and
user switches. You do not have to think about it; the rendered Dockerfile is
correct for the state at each layer.

**Cache mounts follow the active USER and `ENV HOME`.** Tool cache targets (and
`BuiltImage.hf_home` when `HF_HOME` is unset) follow an active literal
`ENV HOME`, overriding `/etc/passwd` — except for `create_home=False` accounts
before opting back in via `switch_user(..., home=...)`. Without `ENV HOME`,
they use the account's `/etc/passwd` home: a custom `user(home=...)`,
`/home/<name>` for a conventional non-root user, and `/root` otherwise:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("base", pin_digest=False)
    .user(uid=1000, gid=1000, name="warden")
    .uv_pip_install("httpx")
    .rust_install()
    .cargo_install("ripgrep")
)
df = spec.to_dockerfile()
# uv cache -> /home/warden/.cache/uv  (not /root/.cache/uv)
# rust PATH -> /home/warden/.cargo/bin
# cargo registry -> /home/warden/.cargo/registry
```

When switching users via `switch_user(user, *, home=None)` without creating an
account: `home=` must be an absolute path, named users without a known numeric
uid omit BuildKit cache mounts (preventing root-owned `EACCES` errors), and
numeric switches such as `switch_user("1000:1000")` followed by cache or tool
installers need a known home — either an explicit `home=` or a preceding
`.user(create_home=True)`.

**Hardened non-root accounts.** `.user()` also accepts `create_home=False`, a
custom absolute `home=`, and a login `shell=`. The account's home follows it
through cache mounts, tool installers, and named or numeric `switch_user()`, so
a service directory such as `/var/lib/app` is used instead of `/home/<name>`:

```python
spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .user(uid=1000, gid=1000, name="app", home="/var/lib/app", shell="/usr/sbin/nologin")
    .uv_pip_install("httpx")
)
df = spec.to_dockerfile()
# uv cache -> /var/lib/app/.cache/uv
```

Custom options render an idempotent `/etc/passwd` check (an existing account with
matching name, uid, gid, home, any configured shell, and—when requested—an
existing home directory is left untouched), while the all-default account keeps
the original creation command unchanged.
With `create_home=False`, creation still records `home` in `/etc/passwd`
(driving runtime `$HOME`), whereas reuse leaves an existing entry untouched;
render-time consumers treat the account as having no
statically known home: optional home cache mounts are omitted, `uv_pip_install()`
and `uv_sync()` render `--no-cache`, `pnpm_install_lockfile()` omits its
home-derived store cache mount and `--store-dir` unless an explicit `store_dir=`
is passed (which keeps the BuildKit cache mount because the account's numeric
identity is known, and an active literal `ENV XDG_CACHE_HOME` still mounts the
metadata cache), `BuiltImage.hf_home` stays `None` unless `ENV HF_HOME=...`
has a statically known literal value, and the installers that render the home path into the Dockerfile —
`add_python()`, `nvm_install()`, `pnpm_install()`, `pnpm_setup()`, `uvx_install()`,
`rust_install()`, `brew_install()` — raise `ValueError` rather than falling back
to `/home/<name>`. `npm_install()`, `yarn_install()`, and `go_install()` omit
their optional home cache mounts and still render, while still writing caches or
global installs under the container's `$HOME` at build time; `cargo_install()`
mounts `/opt/cargo/registry` and `/opt/cargo/git` when no earlier
`rust_install()` set `CARGO_HOME`, while Cargo's default install prefix still
follows `$HOME/.cargo` when `CARGO_HOME` is unset. Because a `create_home=False`
account does not own `$HOME`, place these installers before `.user()`. When provisioning a writable home directory outside
`.user()`, opt back in to cache mounts and home-dependent installers while
keeping runtime `$HOME` aligned using either workflow:

- Record the matching `home=` on `.user()` and provision it before switching:
  `.user(..., create_home=False, home="/var/lib/app").chown("/var/lib/app").switch_user("app", home="/var/lib/app")`
- Or override runtime `$HOME` explicitly when `/etc/passwd` points elsewhere:
  `.user(..., create_home=False, home="/nonexistent").env({"HOME": "/var/lib/app"}).chown("/var/lib/app").switch_user("app", home="/var/lib/app")`

Passing a `switch_user(..., home=...)` path that disagrees with the active
`ENV HOME` or the account's `/etc/passwd` home raises `ValueError` at render
time because a bare `USER` directive does not change runtime `$HOME`.

**System accounts.** Pass `system=True` to create a service account with
`groupadd -r`/`useradd -r` on shadow-utils distros (`debian`, `rhel`, `fedora`,
`arch`, `opensuse`) or `addgroup -S`/`adduser -S` on Alpine/BusyBox. The BusyBox
pair is only selected once the spec knows the base is Alpine (via `alpine=True`,
`from_registry(..., distro="alpine")`, or a preceding `.apk_install()`), so a
first-layer `.user(system=True)` on an Alpine base needs one of those, or it
renders `groupadd -r` and fails mid-build. Your numeric `uid`/`gid` are used
exactly as given and are never clamped or rewritten, so pass conventional
system-range values yourself, and combine with `create_home=False` when the
service must not own a home directory:

```python
spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
    uid=999, gid=999, name="app", system=True, create_home=False, shell="/usr/sbin/nologin"
)
# RUN ... groupadd -r -g 999 app ... useradd -r -u 999 -g 999 -M -d /home/app -s /usr/sbin/nologin app ...
```

System accounts use the same pure-POSIX `/etc/group` and `/etc/passwd` checks as
hardened accounts, so re-running a layer leaves an exactly matching group and
account untouched. A custom distro profile must define `group_add_cmd`,
`user_add_create_home_cmd`/`user_add_no_create_home_cmd`, and `system_flag`, or
rendering fails with a `SpecValidationError` naming the distro and missing
fields.

**Reusing an existing UID/GID.** Some base images already own `1000:1000`
(`ubuntu:24.04` ships `ubuntu`, `node:22-slim` ships `node`). The default
`on_conflict="error"` fails closed for those images; pass
`on_conflict="reuse"` to adopt the account that already owns the ids instead of
trying to create it again:

```python
spec = (
    ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
    .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
    .add_python("3.12")
    .uv_pip_install("httpx")
)
# RUN ... scans /etc/group and /etc/passwd, then reuses ubuntu:1000:1000 ...
# USER 1000:1000
# ENV HOME=/home/app
```

The preflight runs entirely before any `groupadd`/`useradd`, so a conflicting
same-named group or account with different ids, or a `uid` that owns a
different `gid`, fails the build without leaving a half-created group behind.
`shell=None` preserves the existing login shell, while an explicit `shell=`
must match it. Composing `system=True` keeps creation-only semantics: an
existing account is reused as-is, and only a missing one is created with the
system flag. If an `ENV HOME` is already active in the spec, the layer does not
override it; otherwise direct reuse emits `ENV HOME` for the account's effective
home so runtime `$HOME`, render-time caches and installers, and
`BuiltImage.uid`/`BuiltImage.hf_home` agree. When `create_home=False`, direct
reuse still sets `ENV HOME` to the requested effective home without creating
that directory, while home-derived caches and `BuiltImage.hf_home` remain
disabled. Because the reused
account's `/etc/passwd` name and home are unknown at
render time, `switch=False` emits neither `USER` nor `ENV HOME` and the account
must be activated by numeric id (`.user(..., on_conflict="reuse", switch=False)`
then `.env({"HOME": "/var/lib/app"}).switch_user("1000:1000")`); switching to the
requested name raises `ValueError` pointing at `.switch_user("1000:1000")`.
Custom distro profiles must define `group_add_cmd` and the matching
`user_add_*_cmd` (`system_flag` too when composed with `system=True`), or
rendering fails with a `SpecValidationError` naming the distro and missing
fields.

**Named `USER` switching.** By default `.user()` emits the numeric
`USER uid:gid` directive, keeping the image's runtime identity aligned with the
numeric ownership used by BuildKit mounts and `BuiltImage.uid`. Some container
linters and platform tooling read `Config.User` as an account name; pass
`switch="name"` to emit `USER <name>` instead:

```python
spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .user(uid=1000, gid=1000, name="app", switch="name")
    .chown("/data")
)
# ...
# USER app
# USER root
# RUN mkdir -p /data && chown -R 1000:1000 /data
# USER app
```

`switch="name"` changes only the directive spelling. The renderers restore the
name after every `.chown()` root sandwich, in the current stage and in
downstream `from_stage()` stages, while cache and secret mount ownership, home
resolution, `BuiltImage.uid`, and `BuiltImage.hf_home` stay numeric.
`switch="numeric"` is an explicit alias for the default `True`: both render the
same Dockerfile and content hash. A named switch is rejected with
`on_conflict="reuse"` (the reused account may carry a different name) and with
an all-digit name (Docker reads that as a uid rather than a username).

Kubernetes treats `runAsNonRoot: true` without an explicit `runAsUser` as a
startup check that the image user is not root, and it cannot resolve a named
`USER` before startup, so set both `runAsNonRoot: true` and the matching numeric
`runAsUser` (plus `runAsGroup`) in the pod security context.

**chown gets a USER root sandwich.** Dockerfile's `USER` directive persists, so
`RUN chown` fails with `EPERM` under a non-root user. ContainerSpec temporarily
switches to `USER root`, runs the `chown`, then switches back. Ownership follows
the active user — from `.user()` or `.switch_user()`, including one inherited
from a parent stage — so an explicit `.switch_user("2000:2000")` wins over an
earlier `.user()`:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("base", pin_digest=False)
    .user(uid=1000, gid=1000, name="warden")
    .chown("/data")
)
df = spec.to_dockerfile()
```

```dockerfile
# ...
# user(uid=1000, gid=1000, name="warden")
RUN if ! (while IFS=: read -r n _ g _ || [ -n "$n" ]; do [ "$n" = "warden" ] && [ "$g" = "1000" ] && exit 0; done < /etc/group; exit 1); then groupadd -g 1000 warden; fi && if ! { [ "$(id -u warden 2>/dev/null)" = "1000" ] && [ "$(id -g warden 2>/dev/null)" = "1000" ] && [ -d /home/warden ]; }; then useradd -u 1000 -g 1000 -m -d /home/warden warden; fi
USER 1000:1000

# chown("/data") — resolved to uid=1000, gid=1000 from active user
USER root
RUN mkdir -p /data && chown -R 1000:1000 /data
USER 1000:1000
```

The same `chown` with an explicit `uid=`/`gid=` under root renders a plain
`RUN ... chown` with no sandwich. Without explicit ownership, `chown` needs an
active user with a statically known numeric uid and gid: a bare root spec, or a
`switch_user("nobody")`/`switch_user("2000")`, raises `ValueError` rather than
guessing.

### BuildKit mounts: cache, secret, and bind

`run_commands()` accepts typed mounts for tooling that ContainerSpec has no
built-in helper for. `CacheMount` attaches `--mount=type=cache` and persists a
directory across builds:

```python
from containerspec import CacheMount, ImageSpec

spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .user(uid=1000, gid=1000, name="app")
    .run_commands(
        "make -C /src install",
        mounts=[
            CacheMount("/home/app/.cache/ccache"),
            CacheMount("/var/cache/app", id="app-build", sharing="shared", mode="0770"),
        ],
    )
)
print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/home/app/.cache/ccache,sharing=locked,uid=1000,gid=1000 --mount=type=cache,target=/var/cache/app,sharing=shared,id=app-build,mode=0770,uid=1000,gid=1000 make -C /src install
```

Mounts render in the order given, before the commands, on the single chained
`RUN`. Ownership follows the active user: root emits no `uid`/`gid`, a known
non-root account inherits both, and an explicit `uid=`/`gid=` on the mount wins
verbatim (each field independently). Without explicit ownership, a named
non-root user with no statically known uid has no ownership to inherit, so its
cache mount is omitted entirely, while a secret mount raises `ValueError` at
render time unless it sets a world-readable `mode=` (such as `mode="0444"`),
because BuildKit would otherwise mount it root-owned with mode `0400` and the
active user could not read it.

`buildkit=False` omits cache mounts, keeping the Dockerfile portable but
providing no cross-build persistence. A secret mount, bind mount, or `COPY --chmod`
cannot be expressed that way, so `to_dockerfile(buildkit=False)`,
`content_hash(buildkit=False)`, `tag(buildkit=False)`, and
`resolve_digests(buildkit=False)` raise `ValueError` (and
`build(backend=DockerBackend())` likewise rejects `COPY --chmod`) before any
registry or staging I/O.

**Build secrets belong on the builder command line.** `SecretMount(id, *,
target=None, required=False, mode=None, uid=None, gid=None)` renders
`--mount=type=secret,id=<id>`; BuildKit mounts the secret at
`/run/secrets/<id>` (or `target=`). ContainerSpec deliberately does not forward
secrets through `build()`: `build()` raises `ValueError` when any stage it
reaches contains a `SecretMount` (on any backend; an untargeted build reaches
every transitive stage). Render with `to_dockerfile()` and pass secrets to the
builder yourself with `--secret`, so
ContainerSpec never receives or hashes the value. The secret is mounted only for
that `RUN`; the command must still avoid printing it or copying it into the
image:

```python
from containerspec import ImageSpec, SecretMount

spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .run_commands(
        './configure --token="$(cat /run/secrets/build_token)"',
        mounts=[SecretMount("build_token", required=True)],
    )
    .entrypoint([])
)
```

```bash
docker buildx build --secret id=build_token,src=./build_token.txt -f Dockerfile .
buildah build --secret id=build_token,src=./build_token.txt -f Dockerfile .
```

With `required=True`, a build that forgets `--secret id=...` fails immediately
instead of running with an empty secret file.

**Bind mounts expose build inputs without baking them.** `BindMount(target, *,
source=None, from_stage=None, from_image=None, rw=False, content_hash=None,
ignore=(), context_dir=None)` attaches `--mount=type=bind`, so one `RUN` can
read files that never become image layers. A host bind names a host file or
directory; `run_commands()`, `run_script()`, `uv_sync()`, and
`pnpm_install_lockfile()` hash it at construction time unless the spec sets
`hash_copies=False`, and `build()` stages it into the isolated build context:

```python
from containerspec import BindMount, ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .run_commands(
        "cat /app/uv.lock",
        mounts=[BindMount("/app/uv.lock", source="uv.lock")],
    )
    .entrypoint([])
)
print(spec.to_dockerfile())
# RUN --mount=type=bind,source=uv.lock,target=/app/uv.lock cat /app/uv.lock
```

A host `source` may be a file or directory and resolves against `context_dir=`
or the process working directory. With hashing enabled, editing it changes the
image hash; pass `content_hash=` to skip construction-time hashing when the bytes
are only available later, though a cache-miss `build()` still needs those bytes
locally to stage them. `ignore=` filters entries inside a directory source with the same glob
rules as `copy()`. Host binds are read-only unless `rw=True`; writes are then
allowed during the `RUN` but never reach the final image or the original host
source.

`from_stage=` mounts a path from an earlier stage, and `from_image=` mounts a
registry image's filesystem. For either, omit `source` (or pass `"."`/`"/"`) to
mount the source root, or pass a path inside it. A `from_image` reference is
digest-pinned like `copy_from_image()` when digests are available:

```python
builder = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .workdir("/src")
    .copy(("./pyproject.toml", "./uv.lock", "./src/"), "/src/")
    .run_commands("pip wheel --wheel-dir /wheels .")
    .with_stage("builder")
)
runtime = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False, stage_name="runtime")
    .run_commands(
        "pip install /wheels/*.whl",
        mounts=[BindMount("/wheels", source="/wheels", from_stage=builder)],
    )
    .entrypoint([])
)
# RUN --mount=type=bind,from=builder,source=/wheels,target=/wheels pip install /wheels/*.whl
```

A `from_stage` mount registers that stage and its transitive dependencies, so
the stage graph stays complete whether the mount is added fluently or through a
directly constructed run layer. BuildKit and Buildah builds both accept bind
mounts. `to_dockerfile(buildkit=False)` and `buildkit=False` hashing raise
`ValueError` for any bind mount rather than emitting a command that would read
the wrong files.

**Raw `--mount=` flags are rejected.** `run_commands()` raises `ValueError`
(`SpecValidationError`) when a command starts with `--mount` or `--mount=...`,
or when a `--mount` token appears in the leading Dockerfile `RUN` option region
(for example `"--network=none --mount=type=bind,... make"`). Use `mounts=[...]`
instead: a raw flag skips mount validation, user ownership, digest pinning, and
host build-context staging. Ordinary shell commands such as `echo --mount=foo`
or `mount --bind /a /b` still work, and `run_script()` bodies are never
inspected.

Layers with mounts list them in the generated annotation, in the order given,
so a committed Dockerfile can be audited without the spec:

```text
# run_commands("cat /app/uv.lock") mounts=[BindMount(target="/app/uv.lock", source="uv.lock")]
RUN --mount=type=bind,source=uv.lock,target=/app/uv.lock cat /app/uv.lock
```

**`COPY --chmod` sets the mode as the file lands.** `copy()`,
`copy_from_stage()`, and `copy_from_image()` accept `chmod=` with three or four
octal digits; `"755"` and `"0755"` canonicalize to the same `COPY
--chmod=0755` and the same content hash:

```python
spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
    "./run.sh", "/usr/local/bin/run.sh", chmod="755"
)
# COPY --chmod=0755 ./run.sh /usr/local/bin/run.sh
```

That sets the mode in the `COPY` layer itself instead of adding a `RUN chmod`
that duplicates every copied byte into a new layer. It requires BuildKit
(Dockerfile frontend 1.2+), so portable `buildkit=False` rendering raises
`ValueError` rather than emitting a directive the classic builder rejects.

## Lockfile-driven dependency layers

`uv_sync()`, `pnpm_setup()`, and `pnpm_install_lockfile()` install a project's
dependencies from the lockfile that already pins them instead of repeating
package lists in code. Every layer renders exec-form `RUN` instructions, so an
active `SHELL` cannot change how their argv is interpreted. With BuildKit and a
statically known home, the two install layers mount the package manager's cache
under that home, so the cache never enters an image layer;
`pnpm_install_lockfile()` also mounts pnpm's registry metadata cache beside the
store; `pnpm_setup()`
installs the pnpm CLI alone, and the `npm install -g` bootstrap keeps npm's
`_cacache` in the same `$HOME/.npm` cache mount.

### `uv_sync()` from `pyproject.toml` and `uv.lock`

Put the project manifests where the layer can read them, either with `copy()` or
with host `BindMount`s, set the workdir to that directory, then call
`uv_sync()`. The layer never installs `uv` itself: take it from the base image,
`add_python()`, or `copy_from_image()`.

```python
from containerspec import BindMount, ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .copy_from_image("ghcr.io/astral-sh/uv:0.13.15", "/uv", "/usr/local/bin/uv")
    # python:*-slim already carries the interpreter but no uv, so stopping
    # downloads makes uv use the base image's Python instead of fetching its own.
    .env({"UV_PYTHON_DOWNLOADS": "never"})
    .workdir("/app")
    .uv_sync(
        no_dev=True,
        no_install_project=True,
        mounts=[
            BindMount("/app/pyproject.toml", source="pyproject.toml"),
            BindMount("/app/uv.lock", source="uv.lock"),
        ],
    )
)
print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml --mount=type=bind,source=uv.lock,target=/app/uv.lock ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-dev", "--no-install-project"]
```

`locked` defaults to `--locked`, which fails the build when `uv.lock` is out of
date with `pyproject.toml`. `frozen=True` installs the lockfile as written
(`--frozen`) instead, and `locked=False` passes `--no-locked --no-frozen` so uv
can update it even when `UV_LOCKED` or `UV_FROZEN` is set on the image. When
BuildKit mounts the cache, `--cache-dir` points directly at that mount so
`UV_CACHE_DIR` or `XDG_CACHE_HOME` cannot redirect uv into an image layer.
`group`, `only_group`, `no_group`, and `extra` take a name or a sequence, are
validated against the PEP 508/735 name grammar, and are sorted and deduplicated,
so equivalent requests share one argv and one content hash. uv's own conflicts
(`locked=True` with `frozen`, `group` with `only_group`, `extra` with
`all_extras`, `package` with `all_packages`) are rejected when the layer is
constructed. `no_dev`, `no_install_project`, `no_install_workspace`,
`no_editable`, and `compile_bytecode` map to the matching `uv sync` flags.

The bind mounts above keep the manifests out of the final image while
`uv sync` still reads them. Host bind sources are hashed into the spec unless
the spec sets `hash_copies=False`. With hashing enabled, editing either file
rebuilds the layer; with hashing disabled, those edits do not independently bust
identity.

A two-stage non-editable install caches the third-party dependencies, then
installs the local project after its source is copied in. Pass `no_cache=True`
on the second non-editable sync (`no_editable=True`) so uv cannot reinstall a
stale cached wheel for a local package whose manifest did not change:

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .copy_from_image("ghcr.io/astral-sh/uv:0.13.15", "/uv", "/usr/local/bin/uv")
    .env({"UV_PYTHON_DOWNLOADS": "never"})
    .workdir("/app")
    .copy(("pyproject.toml", "uv.lock"), "/app/")
    .uv_sync(no_dev=True, no_install_project=True, no_editable=True)
    .copy("src/", "/app/src/")
    .uv_sync(no_dev=True, no_editable=True, no_cache=True)
)
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked
#     ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-dev", "--no-install-project", "--no-editable"]
# COPY src/ /app/src/
# RUN ["uv", "sync", "--no-cache", "--locked", "--no-dev", "--no-editable"]
```

For a uv workspace, `uv sync` installs the root project by default. Name what
to install with `package="member-a"` (or a sequence of members) to sync for
those members only, or `all_packages=True` to sync every workspace package. A
virtual workspace root has no project of its own, so uv installs every member
by default: `package=` narrows that set and `all_packages=True` states it
explicitly. Both combine with `no_install_workspace=True`, which installs the
selected members' dependencies without their sources, as the first half of a
two-stage workspace build:

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .copy_from_image("ghcr.io/astral-sh/uv:0.13.15", "/uv", "/usr/local/bin/uv")
    .env({"UV_PYTHON_DOWNLOADS": "never"})
    .copy(("pyproject.toml", "uv.lock"), "/app/")
    .copy("member-a/pyproject.toml", "/app/member-a/pyproject.toml")
    .copy("member-b/pyproject.toml", "/app/member-b/pyproject.toml")
    .workdir("/app")
    # Dependency-only sync: no workspace member is installed yet.
    .uv_sync(no_install_workspace=True, package="member-a")
    .copy("member-a/src", "/app/member-a/src")
    # Non-editable sync: builds and installs member-a's wheel alone.
    .uv_sync(no_editable=True, no_cache=True, package="member-a")
)
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-install-workspace", "--package", "member-a"]
# RUN ["uv", "sync", "--no-cache", "--locked", "--no-editable", "--package", "member-a"]
```

Copy every member manifest the lockfile resolves before the first sync.
`--no-cache` bypasses uv's persistent cache instead of forcing a reinstall: the
dependencies the first sync installed stay in `.venv`, only the project's build
steps run again, and those steps cannot reuse cached artifacts. Build-backend
setup is uncached too: unless uv bundles the backend (as it does `uv_build`),
each local-package build may need to download the backend again. Layer-level
`no_cache` changes the content hash and tag without bypassing Docker's layer
cache. It is unrelated to `build(no_cache=True)`, which rebuilds every Docker
layer and never changes the tag. Because `--no-cache` leaves a uv cache mount
unused, combining `no_cache=True` with a caller `CacheMount` on the active user's
uv cache directory (`$HOME/.cache/uv`) raises `ValueError`; other mounts stay
attached in caller order.

### `uv_sync()` into an existing virtual environment

`active=True` syncs into the environment that `VIRTUAL_ENV` names instead of a
project `.venv`, which is how `add_python()`'s `/opt/venv` receives the
project's locked dependencies:

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .add_python("3.12")
    .env({"UV_PYTHON_DOWNLOADS": "never"})
    .workdir("/app")
    .copy(("pyproject.toml", "uv.lock"), "/app/")
    .uv_sync(active=True, no_dev=True)
)
print(spec.to_dockerfile())
# ... ENV VIRTUAL_ENV=/opt/venv (from add_python()) ...
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-dev", "--active"]
```

`--active` is never implied: without it uv manages the project's own `.venv`.

### `pnpm_setup()` and `pnpm_install_lockfile()`

`pnpm_setup()` installs the pnpm CLI on its own, so a later
`pnpm_install_lockfile()` runs on an image that already provides Node and npm.
Pin the bootstrap to make rebuilds reproducible:

```python
spec = (
    ImageSpec.from_registry("node:22-slim", pin_digest=False)
    .workdir("/app")
    .pnpm_setup(pnpm_version="9.12.3")
    .copy(("package.json", "pnpm-lock.yaml"), "/app/")
    .pnpm_install_lockfile(prod=True)
)
print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/root/.npm,sharing=locked ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]
# ENV PNPM_HOME=/opt/pnpm
# ENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH
# COPY package.json pnpm-lock.yaml /app/
# RUN --mount=type=cache,target=/root/.local/share/pnpm/store,sharing=locked --mount=type=cache,target=/root/.cache/pnpm,sharing=locked ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/root/.local/share/pnpm/store", "--config.enable-global-virtual-store=false"]
```

The bootstrap always passes `--no-fund --no-audit`, so the build log carries no
funding or audit report and the install makes no audit request.

When the project already declares its package manager, name the manifest
instead of repeating the version. `pnpm_setup(package_json=...)` reads that file
inside the image at build time, so the `packageManager` field stays the only
pin:

```python
spec = (
    ImageSpec.from_registry("node:22-slim", pin_digest=False)
    .workdir("/app")
    .copy("package.json", "/app/package.json")
    .pnpm_setup(package_json="/app/package.json")
    .pnpm_install_lockfile(
        prod=True, mounts=[BindMount("/app/pnpm-lock.yaml", source="pnpm-lock.yaml")]
    )
)
# RUN --mount=type=cache,target=/root/.npm,sharing=locked ["node", "-e", "...", "--", "/app/package.json"]
# ENV PNPM_HOME=/opt/pnpm
# ENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH
```

That `RUN` is one shell-free `node -e` command, so an active `SHELL` cannot
change it, and a relative `package_json` resolves against the image's active
`WORKDIR` without reading the build host. The script strips an optional UTF-8
BOM, then requires `packageManager` to be an exact `pnpm@<semver>` release and
installs it with the same `--no-fund --no-audit` bootstrap, checking that the
installed binary reports exactly that version. Corepack's integrity suffix is
accepted as `pnpm@<semver>+sha256.<64 lowercase hex>` or
`pnpm@<semver>+sha512.<128 lowercase hex>`; the suffix is syntax-checked and
stripped, because npm resolves the release by version and enforces the
packument's own SRI integrity. Anything else, including a range, a dist-tag,
another package manager, a URL, arbitrary build metadata, or a malformed digest,
fails the build with a message naming the manifest before npm runs.
`package_json` and `pnpm_version` are mutually exclusive. Note that a
subsequent `pnpm_install()` runs its own pnpm bootstrap, so pass `pnpm_version=`
to `pnpm_install()` or use `pnpm_install_lockfile()` instead of relying on an
earlier `pnpm_setup(package_json=...)` to keep `pnpm_install()` pinned.

`pnpm_install_lockfile()` always names the lockfile mode: `--frozen-lockfile`,
or an explicit `--no-frozen-lockfile` when `frozen_lockfile=False`, so an image
that sets `CI=true` cannot silently turn the install back into a frozen one. It
adds `--prod`, `--offline`, and `--ignore-scripts` when requested.

The cache mounts target the pnpm store and pnpm's registry metadata cache, and
the command names the store path with `--store-dir` alongside
`--config.enable-global-virtual-store=false`. All three matter: `PNPM_HOME`
above points at `/opt/pnpm`, so without the explicit store directory pnpm would
write its store into the image layer instead of the mount; a fetched registry
response would otherwise land under `$HOME/.cache/pnpm` in a layer; and without
disabling the global virtual store a workspace `enableGlobalVirtualStore: true`
setting on pnpm >= 11 would symlink `node_modules` into the cache mount that
unmounts after `RUN`.

The metadata cache follows pnpm's own precedence within static scope: an active
literal `ENV XDG_CACHE_HOME=/some/cache` declared in the spec or an ancestor
stage mounts `/some/cache/pnpm`, and without one the mount is
`$HOME/.cache/pnpm`. `PNPM_HOME` never moves it, because it only affects the
store and global package directories. An empty `ENV XDG_CACHE_HOME` falls back
to the home cache, exactly as pnpm does, while an expanded value such as
`$CACHE_DIR` or one that is not a plain absolute path (relative, containing
`..`, whitespace, or a comma) omits the metadata mount instead of guessing: the
real cache may live somewhere this static render cannot see, and a wrong mount
would silently move it back into the image layer. A base-image
`ENV XDG_CACHE_HOME`, as well as a custom `cacheDir` from `.npmrc` or
`PNPM_CONFIG_CACHE_DIR` resolved by pnpm at runtime, stays outside this static
scope, so pass `mounts=[CacheMount(...)]` or declare
`.env({"XDG_CACHE_HOME": ...})` in the spec when your build uses one. Sharing a
BuildKit cache with concurrent untrusted jobs is not a trust boundary: the cache
volume is reused across builds, so do not let untrusted projects write to a
cache you trust.

A caller `CacheMount`, absolute `BindMount`, or `SecretMount` already occupying
one of those directories replaces the derived mount, so no target is rendered
twice.

Pass `store_dir=` when several layers must share one store, for example an
install followed by a command layer that names the same `--store-dir`. The path
is canonicalized, becomes both the cache mount target and the `--store-dir`
argument, and does not depend on a statically known home, so it also works for
`create_home=False` accounts and numeric `switch_user("1000:1000")`:

```python
spec = (
    ImageSpec.from_registry("node:22-slim", pin_digest=False)
    .workdir("/app")
    .run_commands("install -d -o 1000 -g 1000 /app")
    .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
    .pnpm_setup(pnpm_version="9.12.3")
    .copy(("package.json", "pnpm-lock.yaml"), "/app/")
    .pnpm_install_lockfile(prod=True, store_dir="/pnpm/store")
    .run_commands(
        "pnpm install --frozen-lockfile --prod --store-dir=/pnpm/store",
        mounts=[CacheMount("/pnpm/store")],
    )
)
# RUN ["mkdir", "-p", "/home/node/.cache"]
# RUN --mount=type=cache,target=/pnpm/store,sharing=locked,uid=1000,gid=1000 --mount=type=cache,target=/home/node/.cache/pnpm,sharing=locked,uid=1000,gid=1000 ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/pnpm/store", "--config.enable-global-virtual-store=false"]
```

With an explicit `store_dir`, `--store-dir` is passed even when no cache mount
can be rendered (portable `buildkit=False`, or an unknown non-root user without
a numeric uid), so the installed `node_modules/.modules.yaml` never disagrees
with a later `pnpm --store-dir=...` layer; without a mount the store is written
into the image layer at that path. A non-root install prepares the parent
directories of the cache mounts it renders, in one deduplicated `mkdir -p`, only
when those parents lie inside the active user's known home. It emits no parent
preparation for a shared store outside the home, such as `/pnpm/store`; when no
cache mount is rendered, the caller must prepare a writable store location
first. When `store_dir` names the metadata cache directory itself, the store
mount already covers that target, so only one mount is rendered and only the
store prepares its parent.

### Non-root pnpm installs

`node:22-slim` already owns uid/gid 1000, so reuse that account and run both
layers after switching to it:

```python
spec = (
    ImageSpec.from_registry("node:22-slim", pin_digest=False)
    .workdir("/app")
    # The install writes node_modules into the workdir, so the account must own it.
    .run_commands("install -d -o 1000 -g 1000 /app")
    .user(uid=1000, gid=1000, name="node", on_conflict="reuse")
    .pnpm_setup(pnpm_version="9.12.3")
    .pnpm_install_lockfile(
        prod=True,
        mounts=[
            BindMount("/app/package.json", source="package.json"),
            BindMount("/app/pnpm-lock.yaml", source="pnpm-lock.yaml"),
        ],
    )
)
# ... ENV HOME=/home/node (from user(on_conflict="reuse")) ...
# RUN --mount=type=cache,target=/home/node/.npm,sharing=locked,uid=1000,gid=1000 ["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", "/home/node/.local", "pnpm@9.12.3"]
# ENV PNPM_HOME=/home/node/.local/share/pnpm
# ENV PATH=/home/node/.local/share/pnpm/bin:/home/node/.local/share/pnpm:/home/node/.local/bin:$PATH
# RUN ["mkdir", "-p", "/home/node/.local/share/pnpm", "/home/node/.cache"]
# RUN --mount=type=cache,target=/home/node/.local/share/pnpm/store,sharing=locked,uid=1000,gid=1000 --mount=type=cache,target=/home/node/.cache/pnpm,sharing=locked,uid=1000,gid=1000 ... ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/home/node/.local/share/pnpm/store", "--config.enable-global-virtual-store=false"]
```

The `mkdir -p` guard creates the directories that hold the cache mounts before
they are mounted, because BuildKit would otherwise create those parents as root
and leave them unwritable for the active user. Both parents share one
`mkdir -p`, in store-then-metadata order, and a parent is only created when it
lies strictly inside the active user's home. An account without a statically known
home can still share a store by passing `store_dir="/pnpm/store"`, which keeps
the BuildKit cache mount when BuildKit is enabled and the user's numeric
identity is known, while keeping only `--store-dir` in portable mode or under an
unknown named user (where the caller must prepare a writable store location
first). A non-root `pnpm_setup()` also installs
`pnpm` under `{home}/.local` with an explicit `--prefix`, so it works on
`node:*-slim` after `user()` without `nvm_install()`, and its npm bootstrap
mounts `{home}/.npm` so npm's `_cacache` stays out of the image layer.

### Cache and portability fallbacks

With `buildkit=False`, or with a non-root user whose home is not statically
known (an unknown numeric user, or `create_home=False` without an opt-in),
there is no home-derived cache mount to point at: `uv_sync()` passes
`--no-cache` and `pnpm_install_lockfile()` leaves pnpm's own store default in
place unless an explicit `store_dir=` is passed. With BuildKit enabled, that
keeps the cache mount when a numeric owner is known, even without a known home,
and it always keeps the `--store-dir` argument. A literal `ENV XDG_CACHE_HOME`
names pnpm's metadata cache independently of the home, so that mount is still
rendered when the owner is known. `uv_sync(no_cache=True)` passes the same
`--no-cache` and omits the derived mount even when BuildKit and a known home
could provide one. Bind and secret mounts fail closed in portable mode, as they
do for `run_commands()`. When caching is enabled, a caller `CacheMount` on
either derived directory replaces that mount, so its `id`, `sharing`, and
ownership win without a duplicated target.

## STOPSIGNAL, SHELL, and multiline scripts

`stopsignal()` and `shell()` render the corresponding Dockerfile directives.
`stopsignal()` takes a Linux signal name or an integer `1..64`; names are
normalized to exactly one `SIG` prefix and never cross-mapped to a number:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .stopsignal("SIGQUIT")
    .shell(["/bin/sh", "-eu", "-c"])
    .run_commands("echo $0")
)
```

A custom `SHELL` applies to later shell-form instructions, and its final
argument must consume the command string (such as `"-c"` or `"/C"`). The
built-in POSIX layers (`add_python()`, `chown()`, `user()`) are insulated from
any `shell()` layer declared in the spec or a parent stage: once one is active
they render as an explicit `["/bin/sh", "-c", ...]` exec form, so a non-POSIX
shell never breaks account creation or ownership fixes (a base image's own
`Config.Shell` is not inspected).

`run_script()` renders one multiline script as a single `RUN`, which keeps
extra `RUN` layers and `&&` chaining out of multi-line shell programs. Scripts
follow ordinary shell exit-status rules (add `set -eu` for fail-fast execution),
and passing a non-string `script` raises `ValueError` (`SpecValidationError`):

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .run_script('set -eu\nfor name in one two; do\n  printf "%s\\n" "$name"\ndone\n')
    # An explicit interpreter reads the script from stdin; a bare string is a
    # one-argument argv such as "python3".
    .run_script("import sys\nprint(sys.version_info[:2])\n", shell="python3")
)
```

BuildKit renders a quoted heredoc whose delimiter is chosen so no script line
can close it early; the body is executed verbatim, so indentation, blank
lines, comments, and a leading `#!` are content. A `#!` body requires BuildKit
unless an explicit `shell=` is given. With `buildkit=False` the script (or the
heredoc expression naming an explicit interpreter) is passed to the active
shell as one argument. `run_script()` shares the
`run_commands()` `mounts=` contract and `build()` secret rejection.

## File headers and layer comments

`to_dockerfile()` prefixes each layer's output with a generated `# ...`
annotation. Teams that commit or distribute the generated file can replace
those annotations with a documentary header and turn the annotations off,
without changing anything that identifies the build:

```python
spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")

dockerfile = spec.to_dockerfile(
    header=[
        "DO NOT EDIT - generated by containerspec",
        "Source: services/api/spec.py",
    ],
    comments=False,
)
print(dockerfile)
# # syntax=docker/dockerfile:1.7
# # DO NOT EDIT - generated by containerspec
# # Source: services/api/spec.py
#
# FROM alpine:3.20
#
# RUN echo hi
```

`header=` takes a `str` or a sequence of lines and is emitted once per
Dockerfile (after the `# syntax=` directive when present, otherwise at line 1),
followed by a blank line so it never attaches to `FROM` as a BuildKit doc
comment. Blank lines become a bare `#`, lines already starting with `#` are
kept, and everything else is prefixed with `# `. A header line cannot declare
a parser directive: `syntax=`, `escape=`, and `check=` are rejected (pass
`syntax=` to `to_dockerfile()` for the real directive).

`comments=False` drops only the generated annotations. `# syntax=`, the
header, stage comments, instruction comments, and `#`/`#!` lines inside a
`run_script()` heredoc body are always kept, and a layer whose only output was
its annotation emits no line at all, so no blank separators are left behind.
Every presentation option is inert: `content_hash()`, `tag()`, and `build()`
ignore them, the canonical payload is unchanged, and the defaults
(`header=None`, `comments=True`) render byte-identically to previous releases.

### Stage and instruction comments

Rationale that explains one stage or one instruction lives next to it. Pass
`comment=` to `from_registry()`, `from_stage()`, or `with_stage()` for lines
above that stage's `FROM`, and call `.comment()` before the layer it explains:

```python
spec = (
    ImageSpec.from_registry(
        "python:3.12-slim",
        pin_digest=False,
        comment="Runtime image; the builder stage is not shipped.",
    )
    .comment("Stop containers with SIGTERM so workers drain in-flight jobs.")
    .stopsignal("SIGTERM")
    .cmd(["python", "-m", "app"])
)
print(spec.to_dockerfile(comments=False))
# # syntax=docker/dockerfile:1.7
#
# # Runtime image; the builder stage is not shipped.
# FROM python:3.12-slim
#
# # Stop containers with SIGTERM so workers drain in-flight jobs.
# STOPSIGNAL SIGTERM
#
# CMD ["python", "-m", "app"]
```

`.comment()` pre-attaches to the next instruction added in the chain, so the
reason reads top to bottom next to the step it explains; consecutive calls
share one slot, and a comment attached after the last layer trails the stage.
Text is normalized exactly like `header=`. A stage comment renders directly
above `FROM` (and can be the first line of the file when `syntax=None`,
`header=None`, and no global `ARG` is declared), which is why no comment line
may declare a parser directive: `syntax=`, `escape=`, and `check=` are rejected
on every line of every comment too. `from_stage()` never inherits the parent
stage's comment, and `with_stage(comment=...)` replaces the spec's own comment
while `with_stage()` keeps it.

Every comment is strictly presentation-only. Adding, editing, or removing one
leaves `content_hash()`, `tag()`, the canonical payload, and the build-context
Dockerfile a backend builds byte-identical, and comments stay visible under
`comments=False`, which suppresses only the generated annotations. Because the
comment metadata is excluded from spec equality, two identical stages that
differ only in comments still deduplicate to one emitted stage, and the first
emitted comment wins.

## Runtime requirements

| Operation | Requires | Docker daemon? |
|-----------|----------|----------------|
| `to_dockerfile()`, `content_hash()`, `tag()` | In-process (no Docker, no buildx) | No |
| `build(str)` / `build(DockerTarget)` | `docker buildx` CLI; `containerspec[build]` (docker-py) for daemon operations (cache lookup, `extra_tags`, digest resolution) and the classic-builder fallback | Yes (image is loaded into the daemon) |
| `build(RegistryTarget)` | `docker buildx` CLI (BuildKit) + destination-registry credentials | A local builder needs one; a remote builder does not. No image is loaded locally |
| `build(FirecrackerRootfsTarget)` with `converter="mke2fs"` | `e2fsprogs` (`mke2fs`) + a build backend (`buildah` or `docker buildx`) | No |
| `build(FirecrackerRootfsTarget)` with `converter="oci2rootfs"` | Docker daemon + `oci2rootfs` container image | Yes |
| `build(OciTarget)` | `docker buildx` CLI or `buildah` | No |

Notes:

- `pin_digest=True` (the default) resolves the base image digest via docker-py
  (`client.images.get_registry_data`), so it needs the `docker` Python
  package when resolving against a Docker daemon. For daemonless targets (or
  when no Docker client is available), it gracefully degrades to the tag
  string; use `pin_digest=False` to disable digest resolution explicitly.
- A built-in `DockerTarget` built with `BuildKitBackend` opens no docker-py
  client when it has nothing for the daemon to do: no digest resolution is
  needed (all references are pinned or supplied through `resolved_digests=`, or
  `pin_digest=False`), the local target cache is bypassed (an explicit `tag=`,
  `no_cache=True`, or `no_cache_filter=...`), and there are no effective
  `extra_tags`. Such a build imports no `docker` package and reports
  `BuiltImage.digest=None`, so ContainerSpec plus
  the buildx CLI is enough for it. Cache lookups, alias tagging, digest
  resolution, and `DockerBackend` still need `containerspec[build]`. Custom
  targets and backends do not use this deferral, so the target's `needs_client`
  contract still applies.
- `build()` is `async` — `await` it or wrap with `asyncio.run()`.
- `MissingToolError` is raised when `mke2fs` or `buildah` is required but not
  on `PATH`. `BuildError` is raised when a build subprocess fails (see
  [Error handling](#error-handling-and-debugging)).

## Firecracker rootfs example

A minimal Alpine rootfs with openrc and a serial console on ttyS0:

```python
import asyncio
from containerspec import ImageSpec, FirecrackerRootfsTarget

spec = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .apk_install("openrc", "util-linux")
    .run_commands("ln -s agetty /etc/init.d/agetty.ttyS0")
    .env({"TERM": "linux"})
    .user(uid=1000, gid=1000, name="warden")
    .entrypoint([])
)

# mke2fs converter (default): needs e2fsprogs on the host, no Docker daemon.
rootfs = asyncio.run(spec.build(FirecrackerRootfsTarget(path="./rootfs.ext4", size_mb=256)))

# oci2rootfs converter: needs a Docker daemon + an oci2rootfs image, no host e2fsprogs.
rootfs = asyncio.run(
    spec.build(
        FirecrackerRootfsTarget(
            path="./rootfs.ext4",
            size_mb=256,
            converter="oci2rootfs",
            converter_image="oci2rootfs:latest",
        )
    )
)
```

The rendered Dockerfile:

```dockerfile
# syntax=docker/dockerfile:1.7
FROM alpine:3.20

# apk_install("openrc", "util-linux")
RUN --mount=type=cache,target=/var/cache/apk,sharing=locked ["apk", "add", "--cache-dir", "/var/cache/apk", "--update-cache", "openrc", "util-linux"]

# run_commands("ln -s agetty /etc/init.d/agetty.ttyS0")
RUN ln -s agetty /etc/init.d/agetty.ttyS0

# env({"TERM": "linux"})
ENV TERM=linux

# user(uid=1000, gid=1000, name="warden")
RUN if ! (while IFS=: read -r n _ g _ || [ -n "$n" ]; do [ "$n" = "warden" ] && [ "$g" = "1000" ] && exit 0; done < /etc/group; exit 1); then addgroup -g 1000 warden; fi && if ! { [ "$(id -u warden 2>/dev/null)" = "1000" ] && [ "$(id -g warden 2>/dev/null)" = "1000" ] && [ -d /home/warden ]; }; then adduser -u 1000 -G warden -D -h /home/warden warden; fi
USER 1000:1000

# entrypoint([])
ENTRYPOINT []
```

While the BuildKit cache mount is active, `apk_install()` renders
`apk add --cache-dir /var/cache/apk --update-cache` so apk fills that mount with
repository indexes and `.apk` files. The previous `apk add --no-cache` form
bypasses the package cache completely and writes nothing, so the mount stayed
empty. The mounted
directory never reaches the image layer, and `/etc/apk/cache` is not created.
Because the rendered `RUN` line changed, BuildKit specs using `apk_install()`
recalculate their `content_hash()` and `:sha-...` tag and rebuild once; portable
(`buildkit=False`) output and hashes are unchanged, so `DockerBackend` caches
stay valid.

## Custom registries

`from_registry` accepts any image reference, including private and authenticated
registries:

```python
ImageSpec.from_registry("ghcr.io/owner/image:tag")
ImageSpec.from_registry("myacr.azurecr.io/image:tag")
ImageSpec.from_registry("registry.example.com:5000/team/app:latest")
```

With `pin_digest=True`, the digest is resolved through docker-py, which reads
your existing Docker config (`~/.docker/config.json`) for registry credentials.
Any registry you can `docker pull` works with `pin_digest=True`.

For external builders (Kaniko, Depot, BuildKit CI pipelines, or custom registry
clients), resolve digests explicitly with `resolve_digests()` and pass the
returned mapping into `to_dockerfile()`, `content_hash()`, and `tag()`:

```python
import asyncio
from containerspec import ImageSpec

spec = ImageSpec.from_registry("ghcr.io/owner/image:tag").add_python("3.12")

# Resolve via a Docker client (client=docker.from_env()) or any sync/async resolver:
digests = asyncio.run(spec.resolve_digests(resolver=lookup_oci_digest))
dockerfile = spec.to_dockerfile(resolved_digests=digests)
image_tag = spec.tag("ghcr.io/owner/app", resolved_digests=digests)
```

### Reading digest pins from a Dockerfile

A Dockerfile rendered from the spec and committed to the repository, with its
references already carrying `@sha256:` pins, is also a `resolved_digests`
mapping waiting to be read. `load_dockerfile_pins(path)` reads one from disk and
`parse_dockerfile_pins(text)` reads the same content from memory; both are pure
standard library and perform no registry I/O:

```python
import asyncio
from containerspec import ImageSpec, load_dockerfile_pins

pins = load_dockerfile_pins("Dockerfile")
spec = ImageSpec.from_registry("python:3.12-slim").copy_from_image(
    "ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool"
)

# No registry lookup: the committed Dockerfile already names the manifests.
built = asyncio.run(spec.build("myapp", resolved_digests=pins))
print(spec.to_dockerfile(resolved_digests=pins))
```

The loader reads `FROM [--platform=...] <ref> [AS <stage>]`, `COPY --from=<ref>`,
and `RUN --mount=...,from=<ref>`, follows Docker's own lexical rules (parser
directives, comments, line continuations, and BuildKit heredoc bodies are never
mistaken for instructions), and keys each entry by the reference exactly as
written before the `@`. Unpinned references, stage names, and `$VAR` references
are skipped, identical pins are deduplicated in first-seen order, and two
different digests for one reference fail with `SpecValidationError` naming both
line numbers. `ONBUILD` instructions are ignored by contract. A file larger
than 16 MiB, an invalid pinned reference, or malformed `RUN --mount` options
also fail closed.

Each key keeps the tag it was pinned for, so a digest is never applied to a
different tag: rendering looks the exact `<repository>:<tag>` spelling up in the
mapping and fails closed when it is absent instead of reusing a digest from a
neighbouring tag. That makes the two Dependabot shapes behave differently:

- A **minor-floating, digest-pinned tag** such as `python:3.14-slim@sha256:...`
  keeps the same key when Dependabot refreshes the digest. Passing the loader
  output straight to `resolved_digests=` is enough, so prefer this shape when a
  base image's patch level is not part of the specification.
- An **exact patch tag** such as `python:3.14.2-slim@sha256:...` changes key when
  Dependabot bumps it to `python:3.14.3-slim@sha256:...`. A spec that still names
  the old patch tag then has no digest and fails closed with the missing
  reference, so select the refreshed key with `match_dockerfile_pin()` before
  constructing the spec:

```python
from containerspec import ImageSpec, load_dockerfile_pins, match_dockerfile_pin

pins = load_dockerfile_pins("Dockerfile")
base = match_dockerfile_pin(pins, "python", r"3\.14\.\d+-slim", default="python:3.14.2-slim")
spec = ImageSpec.from_registry(base)
print(spec.to_dockerfile(resolved_digests=pins))
```

`match_dockerfile_pin()` matches each tag against the whole pattern
(`fullmatch`), compares the repository verbatim so a registry port stays part of
the repository rather than the tag, and skips digest, untagged, and empty-tag
keys. It returns the unique matching key, fails with `SpecValidationError`
naming every candidate when more than one tag matches, and returns `default`
only when no pinned tag matches. The optional `default` is validated up front
even when a pin does match: it must name the same repository and a tag the
pattern accepts, so a typo cannot fall through to a reference outside the
policy. Because a returned `default` is not present in `pins`, passing that
same `pins` mapping straight to `resolved_digests=` still fails closed with a
missing-digest error until a fresh digest is resolved (for example via
`spec.resolve_digests(...)`).

For a BuildKit Dockerfile rendered from a spec using `add_python()` with the
built-in uv pin, `DEFAULT_UV_PIN` exposes that release as a frozen `UvPin`, so
the same metadata can be read without importing internals. `image_ref` matches
the key `parse_dockerfile_pins()` records, `pinned_image` matches the rendered
`COPY --from=`, and `tarball_sha256` holds the portable mode checksums per
Linux target:

```python
from containerspec import DEFAULT_UV_PIN, load_dockerfile_pins

pins = load_dockerfile_pins("Dockerfile")
assert pins[DEFAULT_UV_PIN.image_ref] == DEFAULT_UV_PIN.image_digest
print(DEFAULT_UV_PIN.version)  # the built-in uv release
print(DEFAULT_UV_PIN.pinned_image)  # ghcr.io/astral-sh/uv:<version>@sha256:...
print(DEFAULT_UV_PIN.tarball_sha256["x86_64-unknown-linux-gnu"])
```

Dependabot does not refresh every location this loader reads. Current
`dependabot-core` updates `FROM` pins natively, `COPY --from` support is tracked
upstream, and `RUN --mount=...,from=` is unsupported. The loader therefore reads
a superset of the locations Dependabot rewrites, which is safe because a stale
tool-image pin simply stays at its committed digest. A team that needs
Dependabot to keep a tool image fresh should give it a named stage and copy
from that stage instead of mounting the image directly:

```dockerfile
FROM ghcr.io/acme/tools:1.2@sha256:... AS tools
FROM python:3.12-slim@sha256:...
COPY --from=tools /bin/tool /usr/local/bin/tool
```

#### Verifying pin completeness

Reading pins skips whatever the file does not pin. A CI or release gate that
requires every external image to be digest-pinned can pass `strict=True` to
either loader and fail closed instead:

```python
from containerspec import SpecValidationError, load_dockerfile_pins

try:
    pins = load_dockerfile_pins("Dockerfile", strict=True)
except SpecValidationError as error:
    raise SystemExit(f"incomplete image pins: {error}") from error
```

`strict=True` requires a digest on every `FROM` image, `COPY --from=` source,
and `RUN --mount=type=bind|cache,from=` source, and exempts `scratch` and
stages defined strictly earlier in the file: by name, case-insensitively, or on
`COPY --from` only by an ASCII stage index below the number of stages already
defined. An empty or omitted mount `from=` needs no image pin, and neither do
non-source mount types such as `secret`, `ssh`, and `tmpfs`. `FROM` and
`RUN --mount` take no numeric exemption because BuildKit resolves digits there
as external images rather than stage indices. Self-references, forward
references, and out-of-range indices fail with the line that named them, as does
reusing an image pinned earlier in the file without its digest, which reports
both the earlier line and its digest. Conflicting repeated `RUN --mount` `from=`
values fail closed unless every non-empty value is provably an earlier stage or
`scratch`. The default `strict=False` reads exactly the pins it read before.

A named build context passed to `docker buildx build --build-context` and a
reference interpolated from an `$ARG` or environment variable depend on
build-time caller inputs that the file alone cannot resolve, so `strict=True`
fails closed on them like any other unpinned reference. `ONBUILD` instructions
are ignored by contract, so `strict=True` does not validate image references
nested inside `ONBUILD` triggers deferred to child builds.

## Error handling and debugging

Invalid caller input — spec, layer, mount, target, option, stage-graph, digest, ignore, and path
validation — raises `SpecValidationError`, exported from `containerspec` and a subclass of
`ValueError` so existing `except ValueError` handlers keep working. Host/runtime failures
(`BuildError`, `MissingToolError`, `OSError`), artifact-integrity failures, and wrong container
shapes (`TypeError`) keep their own types.

When upgrading from `0.8.0` or earlier, note that `copy(ignore=...)` and
`BindMount(ignore=...)` now raise `TypeError` when given a bare string, `bytes`,
`bytearray`, `memoryview`, or any non-sequence container (such as a `set`,
`dict`, or generator). Previously, passing a bare string raised
`SpecValidationError` (`ValueError`), so callers catching `ValueError` around
dynamic `ignore` inputs should update their handlers to catch `TypeError` as
well.

`ImageSpec.build()` wraps post-staging/post-lookup build and export failures as
`BuildError`, including a concise failure reason in the exception message
alongside `.dockerfile_path` (the saved failed Dockerfile path when written)
while keeping the underlying exception chained on `__cause__`. Every
post-`build.start` non-cancellation failure emits a terminal
`containerspec.build.failed` `ERROR` log record:

- **Subprocess failures** (`docker buildx`, `buildah`, `mke2fs`, `tar`, and
  `oci2rootfs`) populate `.cmd` (with `containerspec.image_spec` label payloads
  redacted), `.stderr`, and `.returncode` directly on the raised `BuildError`.
- **`DockerBackend` (`docker-py`) failures** catch `docker.errors.BuildError`,
  format its `build_log` stream into `.stderr` (falling back to the daemon
  failure message if the stream is empty), and capture an integer
  `errorDetail.code` in `.returncode` (with `.cmd` set to `None`).
- **Non-subprocess failures** (such as artifact finalization `TimeoutError` or
  other runtime errors during export) include the concise `<Type>: <message>`
  reason directly in the outer `BuildError` message and `containerspec.build.failed`
  error log, with `.cmd`, `.stderr`, and `.returncode` set to `None` and the
  original exception chained on `__cause__`.

```python
import asyncio
from containerspec import ImageSpec, BuildError

spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).apk_install(
    "this-package-definitely-does-not-exist-xyz"
)

try:
    asyncio.run(spec.build("myapp"))
except BuildError as e:
    print(e)
    # Build failed for myapp:sha-<hash>: buildx failed with exit code 1.
    # Failed Dockerfile saved to /tmp/containerspec-failed-<hash>-<suffix>.Dockerfile
    print("dockerfile:", e.dockerfile_path)  # saved path, or None if not written
    print("cmd:", e.cmd)  # redacted argv list, or None
    print("returncode:", e.returncode)  # exit / errorDetail code, or None
    print("stderr:", e.stderr)  # captured stderr / build_log, or None
    # e.__cause__ retains the original backend or target exception
```

The saved Dockerfile lets you inspect the exact generated instructions. Failed-build
debug Dockerfiles (`containerspec-failed-<hash>-*.Dockerfile`) are retained in the
system temp directory until cleaned up by the operator or OS. When no local
`copy()` or host `BindMount` sources were staged, you can reproduce the build directly:

```bash
docker buildx build -f /tmp/containerspec-failed-<hash>-<suffix>.Dockerfile .
```

When local sources were staged, the isolated temporary build context is cleaned up
on exit, so the saved Dockerfile is for inspecting the generated instructions
rather than running directly without recreating the build context.

> **Security note:** Do not put secrets or credentials in `.env()`, `.arg()`,
> `.label()`, or other build layers — values remain stored verbatim in image
> layers, image metadata labels, and saved debug Dockerfiles. For captured
> backend output (`BuildError` and build logs), `containerspec.image_spec` label
> payloads and rendered `ENV`/`ARG` directive assignments are always redacted;
> command arguments likewise mask every non-empty `--build-arg KEY=VALUE` value
> and sensitive `--cache-from`/`--cache-to`/`--output`/`--provenance`/`--sbom`
> option values. Build stderr and `BuildError` diagnostics scrub `build_args`
> values (including `--build-arg KEY=VALUE`, `KEY=VALUE`, `ARG KEY=VALUE`, and
> JSON forms), sensitive `DockerTarget.labels` and `RegistryTarget.labels`,
> credential-shaped Buildx CSV values, and `extra_tags` references whose tag
> spells a value the build already treats as sensitive from another channel
> (`ENV`, `ARG`, `build_args`, or a sensitive label), including inside the
> multi-name `name=` field of the Buildx `--output` record;
> bare `ENV`/`ARG` values echoed outside directive lines are scrubbed when the
> variable name contains, ASCII case-insensitively, one of `secret`, `token`,
> `key`, `pass`, `pwd`, `cred`, `auth`, `private`, `cert`, `dsn`, or `cookie`
> with length >= 4 — so `PGPASSWORD`, `SSL_CERTIFICATE`, and `HF_TOKEN` are
> scrubbed, as is any name that merely contains a marker
> (`TOKENIZER_PARALLELISM`) — or for any value of length >= 16 (so normal values
> like `TERM=linux` or `PORT=8000` do not corrupt unrelated failure
> diagnostics). For `.label()`, only keys matching a credential marker
> (excluding `org.opencontainers.image.authors`) are redacted, so standard OCI
> metadata such as version tags, 40-character git SHAs, repository URLs, and
> author strings stay intact in build logs.
>
> An `extra_tags` alias the build has no other reason to treat as sensitive stays
> readable in `containerspec.build.pushed`, `containerspec.build.complete`,
> `containerspec.build.failed`, `containerspec.build.cancelled`, and Buildx
> argv, because the published tags are the audit trail of which references a
> push may have updated. `extra_tags` is not a secret channel.

`BuildError` is also raised by backends for unsupported output types (e.g.
`BuildahBackend` with `output_type="docker"`, or `DockerBackend` with a
non-Docker target). `MissingToolError`, cache lookup daemon errors, staging
validation/IO errors, client setup, and registry digest resolution errors
propagate raw (unwrapped) rather than being wrapped in `BuildError`.

### Cancellation and cleanup

Cancelling an in-flight `ImageSpec.build()` task terminates and reaps active
build subprocesses (`docker buildx`, `buildah`, `mke2fs`, `tar`, and
`oci2rootfs` containers via bounded `docker rm -f`), shields in-flight teardown
and artifact publication against repeat cancellation, removes staged build
contexts and export staging directories, and emits `containerspec.build.cancelled`
after cleanup completes. For blocking `docker-py` thread
workers, `build()` returns `CancelledError` promptly while a lease defers
removing the staged context until the worker finishes (logging
`containerspec.build.abandoned_worker_failed` if the abandoned worker errors);
similarly, slow tree removals log `*.cleanup_slow` after their wait budget and
finish in the background.

For `FirecrackerRootfsTarget` and `OciTarget`, artifact hashing runs before
publication: cancelling during hashing cancels promptly without publishing the
artifact while deferring `.containerspec-export-*` directory cleanup until the
in-flight hashing worker finishes. Once artifact hashing completes,
`ARTIFACT_FINALIZATION_TIMEOUT_SECONDS` (60 seconds) bounds the shielded
publication critical section (atomically publishing the artifact via
`os.replace` and writing its sidecar). If
finalization does not finish within that bound, `build()` logs
`containerspec.export.finalization_slow` (with `operation`, `path`,
`export_dir`, and `elapsed_seconds`), raises `CancelledError` (if cancelled) or
wraps `TimeoutError` in `BuildError`, and tracks the abandoned worker (logging
`containerspec.export.finalization_failed` if it later errors). The
`.containerspec-export-*` staging directory is retained while that abandoned
worker is still running so cleanup never deletes staged input beneath it, and is
removed automatically once the worker finishes in a live process; if the
abandoned worker completes publication after timeout or cancellation, a
subsequent build of the same spec may observe a valid cache hit. If the Python
process is hard-killed (`SIGKILL` or host crash), leftover
`containerspec-context-*` (in the system temp dir) or `.containerspec-export-*`
(beside the target artifact) directories can be deleted safely once the process
has exited and no build or abandoned worker is running.

## Upgrading from 0.8.x to 0.9.0

`0.9.0` changes how `pnpm_install_lockfile()` mounts pnpm's caches:

- **pnpm metadata cache mount and hash recalculation:** when BuildKit can
  reserve a cache mount for pnpm's registry metadata cache, the layer now mounts
  `$XDG_CACHE_HOME/pnpm` (from an active literal `ENV XDG_CACHE_HOME` declared
  in the spec or an ancestor stage) or `$HOME/.cache/pnpm` beside the store.
  Registry metadata fetched during the install then stays out of the image layer
  and is reused across builds. A
  non-root install also merges the store and metadata parent directories into
  one deduplicated `mkdir -p`, in store-then-metadata order. Because
  `render_sha256` hashes the canonical rendered output, specs with a mounted
  `pnpm_install_lockfile()` layer recalculate their `:sha-...` image tags and
  rebuild once. `buildkit=False` output and hashes, as well as cases that still
  render no pnpm cache mount (an unknown non-root user whose mounts cannot be
  owned, or a `create_home=False` account without `store_dir=` or
  `XDG_CACHE_HOME`), are unchanged. An empty `ENV XDG_CACHE_HOME` falls back to
  the home cache as pnpm does, and an expanded or otherwise unsafe value omits
  the metadata mount rather than guessing. A caller bind or secret mount on the
  store target now suppresses the derived store cache while keeping
  `--store-dir` and the global-virtual-store safeguard, avoiding a duplicate
  mount target.
- **Mounted `pnpm_install_lockfile()` hash and tag recalculation:** when a
  BuildKit cache mount is rendered for the pnpm store (either the default
  home-derived store or an explicit `store_dir=`), `pnpm_install_lockfile()` now
  appends `--config.enable-global-virtual-store=false` after `--store-dir`
  (matching `pnpm_install()`). Without it, a workspace setting
  `enableGlobalVirtualStore: true` on pnpm >= 11 places the virtual store inside
  the cache mount and leaves dangling `node_modules` symlinks once the mount
  unmounts after `RUN`. Because `render_sha256` hashes the canonical rendered
  output, specs with mounted `pnpm_install_lockfile()` layers recalculate their
  `:sha-...` image tags and rebuild once. `buildkit=False` output and hashes, as
  well as unmounted BuildKit `pnpm_install_lockfile()` layers (such as an
  unknown non-root user without a caller cache mount), are unchanged.
- **Quiet pnpm bootstrap hash and tag recalculation:** the `npm install -g`
  bootstrap that `pnpm_setup()` and `pnpm_install()` render now always passes
  `--no-fund --no-audit`, so the build log carries no funding or audit report
  and the install makes no audit request. Because `render_sha256` hashes the
  canonical rendered output, specs with either layer recalculate their
  `:sha-...` image tags and rebuild once. `npm_install()` and `yarn_install()` output and hashes are unchanged.
- **`pnpm_setup(package_json=...)` derives the release in the build:** the new
  keyword-only argument reads the `packageManager` field of a `package.json` the
  image already carries instead of repeating the version in the spec, and it is
  mutually exclusive with `pnpm_version=`. Explicit `pnpm_version` pins remain
  supported; the quiet-bootstrap recalculation above still applies. A
  `packageManager` value may carry Corepack's
  `+sha256.<64 hex>` or `+sha512.<128 hex>` suffix: the suffix is syntax-checked
  and stripped, and npm enforces the packument's own SRI integrity when it
  installs that release. Any other value, such as a range, a dist-tag, another
  manager, a URL, arbitrary build metadata, or a malformed digest, fails the
  build with a message naming the manifest rather than installing a floating
  version.

## Upgrading from 0.7.x to 0.8.0

`0.8.0` mounts the BuildKit npm cache on the `npm install -g` bootstrap that
`pnpm_setup()`, `pnpm_install()`, and `yarn_install()` render:

- **BuildKit hash and tag recalculation:** when BuildKit is enabled and the
  active user's home and numeric ownership are statically known, the bootstrap
  `RUN` gains
  `--mount=type=cache,target=<home>/.npm,sharing=locked[,uid=...,gid=...]`.
  Because `render_sha256` hashes the canonical rendered output, specs using
  `pnpm_setup()`, `pnpm_install()`, or `yarn_install()` recalculate their
  `:sha-...` image tags and rebuild once, keeping npm's `_cacache` out of the
  image layer by default (matching `npm_install()`) and letting later JS
  bootstraps reuse the same cache.
  `buildkit=False` output and hashes are unchanged. So is mountless BuildKit
  output where rendering was already supported, such as `yarn_install()` with
  an unresolved home or pnpm with a known home but an unknown numeric owner.
  Non-root `pnpm_setup()` and `pnpm_install()` still fail closed when an
  expanded `ENV HOME` or `create_home=False` without an opt-in leaves the home
  unresolvable; they do not render mountless output in those cases. Default
  `uv_sync()` hashes remain unchanged.
- **`target_stage` hash and tag recalculation:** a targeted hash now describes
  only the selected stage and its transitive upstream stages, with any
  suppressed inner `stage_name` removed and no separate `target_stage` entry in
  the canonical payload. `content_hash(..., target_stage="builder")` therefore
  equals `builder.spec.content_hash()` for the standard `stage_name=None`
  `.with_stage(...)` idiom (while differing if a nested spec carries its own
  `stage_name`), and explicitly targeting a spec's own root stage equals its
  untargeted hash, so specs that pass `target_stage=` recalculate their
  `:sha-...` tags and rebuild once. Untargeted hashes and tags are unchanged.
- **`no_cache_filter` reachability on targeted builds:** when `target_stage=` is
  set, every stage named in `no_cache_filter` must be reachable from that target
  (the selected stage or its transitive upstream stages). Downstream or sibling
  stage names now raise `SpecValidationError` before any daemon, registry, or
  staging I/O instead of being forwarded to the builder. Untargeted builds are
  unaffected.

## Upgrading from 0.6.x to 0.7.0

`0.7.0` introduces two intentional mount-hygiene changes that may affect existing `0.6.x` specs or build caches:

- **Mounted `RUN` content-hash and tag recalculation:** `run_commands(..., mounts=...)` and `run_script(..., mounts=...)` now annotate configured mounts (`mounts=[...]`) in their generated layer comments. Because `render_sha256` hashes the canonical rendered output, pre-existing `0.6.x` specs using `CacheMount` or `SecretMount` recalculate their `:sha-...` tags and trigger a one-time rebuild; unmounted `run_commands()` and `run_script()` layers keep identical hashes.
- **Raw `--mount` flags rejected in `run_commands()`:** Leading `--mount` and `--mount=...` tokens in `run_commands()` now raise `SpecValidationError` (`ValueError`). Migrate raw mount flags to typed `mounts=[CacheMount(...), SecretMount(...), BindMount(...)]`.

## Upgrading from 0.1.x to 0.2.0

`0.2.0` introduces several intentional cache-integrity, safety, and error-handling
changes that may affect existing `0.1.x` specs or build caches:

- **Content-hash and tag recalculation:** Canonical payloads now include the
  canonical rendered instruction identity (`render_sha256`). Existing `0.1.x`
  image tags (`:sha-...`) recalculate on upgrade and trigger a one-time rebuild.
- **File-target sidecar integrity:** Pre-`0.2.0` `{artifact}.containerspec.json`
  sidecars lacking artifact size/SHA-256 integrity metadata (or required target
  parameters) are treated as cache misses and rebuilt once to record verified
  checksums.
- **Persistent publication lockfile:** File targets (`OciTarget`,
  `FirecrackerRootfsTarget`) now create a persistent sibling lockfile
  `.{artifact}.containerspec.lock` on POSIX hosts to serialize concurrent
  publications. Add `*.containerspec.lock` (and `.*.containerspec.lock`) to
  `.gitignore` if exporting into a repository, and do not delete the lockfile
  during active builds.
- **Stricter `.user()` conflict checks:** `.user()` now fails when a conflicting
  uid, gid, username, or home directory already exists in the base image rather
  than silently swallowing conflicts (for example, Ubuntu 24.04's built-in
  `ubuntu` user at uid/gid `1000`). To migrate: use
  `.switch_user("1000:1000")` (passing `home=...` if subsequent layers need it)
  to switch to an existing account, choose a non-conflicting uid/gid, or specify
  `alpine=True` / `ImageSpec.from_registry(..., distro=...)` when base-image
  detection needs an explicit distro.
- **Unified build errors:** Failed builds raise `BuildError` (a `RuntimeError`
  subclass) across all backends (`BuildKitBackend`, `BuildahBackend`,
  `DockerBackend`, and file-target exports) rather than backend-specific
  exceptions, with the underlying exception preserved on `__cause__`.
- **Reserved `containerspec*` label prefix:** `.label()` and
  `DockerTarget(labels=...)` now reserve every key starting with `containerspec`
  (case-insensitively), not just `containerspec.*`. Rename custom keys using
  that prefix to your own namespace (for example,
  `containerspec-example.version` → `com.example.version`).
- **Custom `BuildTarget` and `BuildBackend` protocols:** `BuildTarget.export()`
  and `BuildBackend.solve_and_export()` gained optional keyword-only
  `build_args: Mapping[str, str] | None = None` and
  `platform: str | None = None` parameters. Default builds omit both at runtime
  so existing custom implementations continue working without changes; add the
  optional parameters when targeting strict static type checking or supporting
  `build_args`/`platform`.

## Development

Local development is standardized on [mise](https://mise.jdx.dev/) with Python
3.14 and the `uv` version pinned in `mise.toml`; every `mise` task runs its
`make` target. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full workflow — in
short:

```bash
mise trust && mise run install   # run install before check: UV_NO_SYNC = "1"
mise run check                   # lock, lint, format, type-check, docs, tests, build
```

## License

MIT
