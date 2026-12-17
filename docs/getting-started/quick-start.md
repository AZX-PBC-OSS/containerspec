# Quick Start

This page builds a Docker image, a Firecracker rootfs, an OCI tarball, and a
registry-pushed image from a single `ImageSpec`, then covers multi-stage builds,
content-hashed `copy()`, and error handling.

## Install

```bash
pip install containerspec[build]   # spec + Docker image building (docker-py)
```

Requires Python 3.12+. The install also pulls in `tors`, which provides the
build-output redaction and sensitive-key matching; prebuilt wheels cover macOS
(x86_64 and arm64), Linux (glibc and musl, x86_64 and aarch64), and Windows (x64
and arm64), and other platforms need a Rust toolchain to build it from source.
See [Installation](installation.md) for the full runtime requirements matrix
(buildx, buildah, e2fsprogs, oci2rootfs).

## One spec, four targets

`ImageSpec` is target-agnostic: the same spec can be built as a Docker image, a
Firecracker rootfs, an OCI tarball, or pushed straight to an OCI registry. The
local daemon and file targets cache independently; registry pushes always export
fresh.
The content hash is identical across targets whenever `pin_digest` / `client`
digest resolution and `buildkit` mode match (for example, with
`pin_digest=False` below when every target uses a BuildKit-capable backend).
With the default `pin_digest=True`, `DockerTarget` resolves the base image
digest via the Docker client (unlike daemonless file targets or a bare
`spec.tag()` without `client`, which hash the tag string), and `build()`
derives `buildkit` from the selected backend (`DockerBackend` sets
`buildkit=False`) whereas `tag()` and `content_hash()` default to
`buildkit=True`. `build_args`, `platform`, `syntax`, and `target_stage` also
shape the identity in all three methods. When you need an exact tag match,
pass the same `client`, `buildkit` mode, `build_args`, `platform`, `syntax`, and
`target_stage` as `build()`, or read `BuiltImage.tag` directly.

```python
import asyncio
from containerspec import (
    BuildKitBackend,
    ImageSpec,
    FirecrackerRootfsTarget,
    OciTarget,
    RegistryTarget,
)

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .pip_install("httpx")
    .env({"PYTHONUNBUFFERED": "1"})
    .entrypoint([])
)

# 1. Docker image — loaded into the Docker daemon.
image = asyncio.run(spec.build("myapp"))
print(image.tag, image.digest, image.hf_home, image.uid)  # myapp:sha-<16 hex chars> ...

# 2. OCI tarball — no Docker daemon needed (docker buildx or buildah).
oci = asyncio.run(spec.build(OciTarget(path="./myapp.tar")))
print(oci.path, oci.hash)

# 3. Firecracker rootfs — ext4 image, no Docker daemon (mke2fs converter).
rootfs = asyncio.run(spec.build(FirecrackerRootfsTarget(path="./rootfs.ext4", size_mb=256)))
print(rootfs.path, rootfs.hash, rootfs.size_mb)

# 4. Registry push — Buildx publishes the image; nothing is loaded locally.
pushed = asyncio.run(
    spec.build(
        RegistryTarget("registry.example.com/team/app", tag="1.4.0", extra_tags=("latest",)),
        backend=BuildKitBackend(),
    )
)
print(pushed.tag, pushed.digest, pushed.digest_ref, pushed.spec_hash)
```

`DockerTarget` returns a `BuiltImage` with `tag`, `digest` (the built image's ID
in the local Docker daemon, `sha256:...`, or `None` when the daemon did not
report one, including a build that opened no docker-py client and therefore
never asked for the ID through docker-py), `hf_home` (`str | None`, resolved
from a statically known `HF_HOME`
else `{home}/.cache/huggingface` for the active user; `None` when the winning
`HF_HOME` uses variable expansion or a non-root user's home directory is not
statically known, including accounts created with `create_home=False`), and `uid`
(`int | None`, resolved from the active user; `0` for root and `None` when the
numeric uid is not statically known). Every built-in result also carries `cached`
(`True` when the build was served from an existing artifact, `False` when it was
exported fresh).

`DockerTarget(name, labels=None, *, tag=None, extra_tags=(), attach_spec_label=True)`
selects the local reference and what the image carries: an explicit `tag` is a
mutable reference that bypasses the local cache, `extra_tags` adds local
aliases such as `latest` beside the primary tag, and
`attach_spec_label=False` omits the canonical `containerspec.image_spec` label
on export without stripping labels inherited from a parent image. See
[Caching](#caching) for the full cache behaviour.

`DockerTarget.needs_client` stays `True`, but `build()` opens the docker-py
client only for a daemon operation it actually performs: resolving tag-only
image references, a local cache lookup, or applying `extra_tags`. A build that
needs no digest resolution (all references are pinned or supplied through
`resolved_digests=`, or `pin_digest=False`), has a bypassed local cache (an
explicit `tag`, `no_cache=True`, or `no_cache_filter=...`), and has no effective
`extra_tags` never imports `docker` and returns
`BuiltImage(tag=..., digest=None)`; the installed `containerspec` package plus
the buildx CLI is enough for it.

`FirecrackerRootfsTarget` also supports `converter="oci2rootfs"` (needs a Docker
daemon + an `oci2rootfs` container image, no host `e2fsprogs`) — see
[Installation](installation.md).

`RegistryTarget` returns a `PushedImage` with the full primary pushed reference
`tag`, the manifest or image-index `digest` read and validated from an isolated
Buildx `--metadata-file`, the manifest `media_type` the builder reported (or
`None` when it reported none), a pullable `digest_ref` (`{name}@{digest}`), and
the 16-character `spec_hash` the image was built from. A present but malformed
descriptor or media type fails the build instead of being treated as `None`.
`extra_tags=(...)` publishes further tags beside the primary reference from the
same export, as `{name}:{extra_tag}`, so `latest` can follow a release tag and
both resolve to the reported digest, `digest_ref`, and `media_type`; a tag that
spells the resolved primary tag is skipped, and `extra_tags` never enters
`content_hash()`, `spec_hash`, or the resolved tag. Buildx publishes the
references one after another when the build finalizes, so a failed or cancelled
push can leave a subset of them updated; ContainerSpec performs no rollback.
The built-in backends push
only through `BuildKitBackend`; `auto_detect_backend()` raises an actionable
`BuildError` rather than falling back to Buildah or the classic Docker builder,
and a push is never served from ContainerSpec's local cache. `RegistryTarget`
does not open a Docker client (`needs_client=False`), so `pin_digest=True`
degrades to the tag string unless `resolved_digests=` or `client=` is supplied.
Omit `tag=` to push as `sha-{hash[:16]}`; `oci_mediatypes=False` forces a single
Docker v2 manifest and therefore requires
`BuildKitBackend(provenance=False, sbom=False)`, and a push that reports an
image index or Docker manifest list anyway (for example from a build that sets
`BUILDKIT_MULTI_PLATFORM`) fails with `BuildError` after the registry has
already received it, while enabling `provenance` or
`sbom` (`True` or an attribute string) is supported only for `RegistryTarget`
and `OciTarget` (rejected on `DockerTarget` and `FirecrackerRootfsTarget`) and
bypasses local target caching without changing `content_hash()` or `tag()`
(passing `False` disables BuildKit defaults without bypassing local target
caching). `attach_spec_label=False` omits the canonical
`containerspec.image_spec` label, and `labels={...}` attaches runtime-only
labels that never enter `content_hash()`, `spec_hash`, or the resolved tag,
though changing them changes the pushed image config and manifest digest.

## Multi-stage builds

Use `with_stage()` to name a build stage and `copy_from_stage()` to pull
artifacts from it into a runtime image. A heavy builder stage (compilers, dev
dependencies) copied into a slim runtime image is the common pattern:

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

# Render the multi-stage Dockerfile without Docker:
print(runtime.to_dockerfile())

# Build it:
# built = asyncio.run(runtime.build("myapp"))
```

The stage's content hash feeds the runtime's hash, so changing the builder spec
(e.g. adding a `run_commands` step) busts the runtime cache automatically.
Multiple stages are supported — call `copy_from_stage()` once per stage. To copy
files from an external registry image without registering a build stage, use
`copy_from_image()`, which also pins external image digests when
`pin_digest=True` and a Docker client is available.

### Build-time variables in copied sources

Pass `expand=True` to `copy_from_stage()` or `copy_from_image()` to allow strict
`$NAME` and `${NAME}` build-time variable references in `src`:

```python
runtime = (
    ImageSpec.from_registry("nginx:alpine", pin_digest=False)
    .arg("APP")
    .copy_from_stage(builder_stage, "/app/$APP/dist", "/usr/share/nginx/html", expand=True)
)
```

Only those two reference forms are accepted; shell expansion modifiers such as
`${APP:-fallback}`, command substitution, a lone `$`, quotes, backslashes,
whitespace, and newlines raise `ValueError`. `dest` and a `copy_from_image()`
image reference always stay literal. Each reference resolves from the `ARG` and
`ENV` values in scope before the copy; declare it in the stage with `arg()` and
supply a value through `build(build_args=...)` or `--build-arg` (omitting the
in-stage `arg()` keeps `--build-arg` out of stage scope). BuildKit expands an
unset variable to an empty string and collapses adjacent separators: a mid-path
reference (`/app/$APP/dist` -> `/app/dist`) can fail the build when the
shortened path does not exist, whereas a trailing reference (`/out/$APP` ->
`/out/`) widens the copy to the entire parent directory.
Because `expand=True` is part of the layer's identity, it changes
`content_hash()` and appears as `, expand=True` in the generated comment, while
the default `expand=False` keeps existing specs byte-identical.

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

df = DockerfileSpec.from_stages(
    runtime.with_stage("runtime"), global_args=[Arg("REGION", "eu-west-1")]
)
print(df.to_dockerfile())
```

The merged prelude renders in declaration order, with `from_stages(global_args=)`
first and then declarations on emitted stages:

```dockerfile
# syntax=docker/dockerfile:1.7
ARG REGION=eu-west-1
ARG APP=app1

FROM alpine:3.20 AS base
...
```

Scope follows Docker's own rule: a global declaration is **not** injected into
any stage, because `ARG` scope resets at every `FROM`. A stage that reads the
value still declares it with `.arg("APP")`; that bare in-stage declaration is
the explicit hand-off from the file-global default to the stage. Redeclaring
the same name inside a stage with a different default is allowed because the two
live in different scopes.

A name may appear only once in the prelude. Exact duplicates collapse in
first-seen order; a repeated name with a different default or `expand` raises
`ValueError` naming the argument but never echoing either value. The prelude is
root identity, so changing a global `ARG` changes `content_hash()` and `tag()`
for every target that renders the file, including a targeted build of an
unrelated stage. Nested stage hashes stay prelude-free, and omitting global
`ARG`s keeps rendering and hashing byte-identical to previous releases.

`ARG` is not a secret channel: Docker records build-argument values in image
history and provenance. Keep credentials out of global defaults and
`build_args=`, and use a `SecretMount` with an external `--secret` instead.
Sensitive global defaults are still redacted from build diagnostics.

### Multi-target Dockerfiles

Sibling images that share upstream stages (an `api` and a `worker` built from
the same `base` and `builder`) go in one file with `DockerfileSpec`:

```python
import asyncio
from pathlib import Path

import docker

from containerspec import DockerfileSpec, ImageSpec, load_dockerfile_pins

base = ImageSpec.from_registry("python:3.12-slim").with_stage("base")
builder = (
    ImageSpec.from_stage(base)
    .run_commands("mkdir -p /app && touch /app/artifact.txt")
    .with_stage("builder")
)
api = ImageSpec.from_stage(builder).cmd(["uvicorn", "app.main:app"]).with_stage("api")
worker = ImageSpec.from_stage(builder).cmd(["python", "-m", "app.worker"]).with_stage("worker")

df = DockerfileSpec.from_stages(api, worker)
print([stage.name for stage in df.stages])  # ['base', 'builder', 'api', 'worker']

# Pin every reference once and commit the rendered file:
client = docker.from_env()
pins = asyncio.run(df.resolve_digests(client=client))
Path("Dockerfile").write_text(df.to_dockerfile(resolved_digests=pins))

# Build from committed pins without resolving base-image digests again:
pins = load_dockerfile_pins("Dockerfile")
api_image = asyncio.run(df.stage("api").spec.build("team/api", resolved_digests=pins))
```

Emission order is deterministic (depth-first topological, deduplicated
case-insensitively), so shared upstream stages come before their first consumer
and sibling targets keep the order you listed them. The union graph is validated
when the `DockerfileSpec` is constructed, so a repeated target name, two specs
sharing a stage name, or a `FROM`/`copy_from_image()` reference that another
target's stage name would shadow fails with `ValueError` before any I/O rather
than rendering an ambiguous file. `to_dockerfile()` takes the same `buildkit`,
`syntax`, `resolved_digests`, `header`, and `comments` arguments as
`ImageSpec.to_dockerfile()`, and `resolve_digests(target_stage=...)` resolves
only one target and its upstream stages.

`DockerfileSpec` renders and pins the file only, and strips any suppressed inner
`stage_name` recursively across `targets`, `stages`, `stage(name)`, and nested
stages so every handle shares one emitted identity. It also merges and binds the
file-global `ARG` prelude across those handles, so `df.stage("api").spec`
renders and hashes exactly the prelude `df.to_dockerfile()` emits. `build()`,
`content_hash()`, and `tag()` stay on `ImageSpec`, so a target is built and
tagged through its stage and shares that emitted stage's cache identity.

## Stage targeting and cache bypass

`build()` can build one named stage and can force layers to rebuild:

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

# Build only the builder stage. The tag matches tag(..., target_stage=...) and
# differs from the untargeted build's tag.
builder_image = asyncio.run(
    runtime.build("myapp-builder", backend=BuildKitBackend(), target_stage="BUILDER")
)
assert builder_image.tag == runtime.tag("myapp-builder", client=None, target_stage="builder")

# Force a fresh export while keeping the same tag.
rebuilt = asyncio.run(runtime.build("myapp", backend=BuildKitBackend(), no_cache=True))
assert rebuilt.cached is False
```

- **`target_stage=`** selects any stage reachable from the spec through
  `with_stage()` and `copy_from_stage()` / `from_stage()` references
  (transitively), plus the root spec's own `stage_name`. Names match
  case-insensitively and are canonicalized to their declared spelling. The
  selected stage and its transitive upstream stages form the identity with any
  suppressed inner `stage_name` removed, so a targeted build's tag matches
  `tag(..., target_stage=...)` given the same client/digest and rendering inputs
  and matches a standalone build of the stage for the standard `stage_name=None`
  `.with_stage(...)` idiom when the file declares no global `ARG` (while
  differing if a nested spec carries its own `stage_name`). The file-global
  `ARG` prelude is the one shared exception: it
  belongs to the whole file, so changing a global `ARG` on any stage invalidates
  every target's identity. The targeted build still renders that same prelude,
  so its Dockerfile and hash stay consistent with the committed whole file; the
  returned
  `BuiltImage.uid`/`hf_home` come from the selected stage rather than the final
  runtime stage. The build also stages and renders only that reachable subgraph,
  whose final stage is `FROM ... AS <selected stage>`, so a downstream or
  sibling stage's `copy()` sources, host bind mounts, digest requirements, and
  BuildKit-only layers are never read.
- **`no_cache=True`** rebuilds every layer, and **`no_cache_filter=(...)`**
  ignores cached layers for the named stages (using the same case-insensitive
  lookup and declared-spelling canonicalization as `target_stage`), while
  unlisted upstream stages keep their cached layers. Every named stage must be
  reachable from `target_stage`, so an unreachable or misspelled stage fails
  closed before any daemon, registry, or staging work. Both bypass ContainerSpec's
  target cache: no cache lookup runs, the artifact is exported fresh,
  `BuiltImage.cached` is `False`, and
  `containerspec.build.cache_bypassed` is logged with the reason (`"no_cache"`,
  `"no_cache_filter"`, `"explicit_tag"` for an explicit `DockerTarget` tag, or
  combined values such as `"no_cache+explicit_tag"`). Neither
  changes `content_hash()` or `tag()`, and they are mutually exclusive.

`BuildKitBackend` supports all three options. `BuildahBackend` and
`DockerBackend` support `target_stage` and `no_cache` but reject a non-empty
`no_cache_filter` with `SpecValidationError` before digest resolution, cache
lookup, or staging, because they cannot invalidate a single stage's cache; use
`no_cache=True` for a whole-build rebuild instead. Custom
`BuildTarget`/`BuildBackend` implementations receive the new inputs as optional
keyword-only arguments, and ContainerSpec omits them at their defaults so
existing implementations keep working unchanged on default builds.

## System updates and targeted cache busting

`apt_update()`, `dnf_update()`, `pacman_update()`, and `zypper_update()` run one
atomic update layer, and a security rebuild usually needs only that layer
regenerated. All four accept two keyword-only options for exactly that:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .copy("requirements.txt", "/app/")
    .arg("SECURITY_UPDATE", "2026-12-01")
    .apt_update(cache_bust_arg="SECURITY_UPDATE")
    .entrypoint([])
)

# Only the apt update re-runs for a new token: the COPY above keeps its cache,
# and the update RUN makes the ARG dependency explicit inside its /bin/sh -c argv.
assert "${SECURITY_UPDATE}" in spec.to_dockerfile()
```

- **`cache_bust_arg`** names an `ARG` declared with `.arg()` in the same stage as
  the update. Docker and BuildKit include active in-stage `ARG` values in
  subsequent `RUN` cache keys, and the leading `: "${NAME}"` no-op makes that
  dependency explicit in the rendered `RUN` (and satisfies unused-`ARG` linters).
  Because active in-stage `ARG` values also reach later `RUN` steps in the
  stage, a new token rebuilds those `RUN` steps as well, while a `COPY` rendered
  between the declaration and the update keeps its cache. Declaring
  `.arg("SECURITY_UPDATE")` directly above the update therefore confines a new
  token to that layer and leaves everything before it in this stage cached.
  Parent stages follow the same rule if they also declare the same `ARG`. The
  no-op command runs under an explicit `/bin/sh -c` exec form, so an earlier
  `shell()` cannot break or hijack it. Buildah and classic Docker
  (`buildkit=False`) reset `ARG` scope at `FROM`, so a stage building `FROM`
  another stage redeclares `.arg("SECURITY_UPDATE")`; a missing declaration, one
  declared only in the parent stage, or an active `ENV` of the same name emitted
  before the update (from `.env()` or another layer such as `uv_pip_install()`
  or `add_python()`) all raise `SpecValidationError` from the update method
  itself. Offline validation cannot inspect an external base image's
  `Config.Env`, so choose a dedicated token name not set by the base image (a
  base-image `ENV` of the same name shadows the `ARG` and can leave the update
  cached).
- **`no_cache=True`** runs the update as a self-cleaning layer with no BuildKit
  cache mounts and without the prelude that disables the base image's own
  cleanup (apt's `docker-clean` hook, pacman's cleanup hook, zypper's repository
  `keeppackages` setting, dnf's `keepcache`). Use it when the image must keep the
  base image's packaging policy:

```python
spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).apt_update(no_cache=True)
```

`no_cache` applies only to the layer that sets it. It cannot restore a file an
earlier layer already removed, so an earlier mounted apt update in the same
image has already deleted `docker-clean`, and an external base image's own
package-manager config files cannot be inspected from the spec. Both options
stay out of the rendered comment and the content hash at their defaults, so
existing specs keep their tags and build caches. Neither is
`build(no_cache=True)`, which bypasses the build cache for the whole build.

## BuildKit mounts: cache, secret, and bind

`run_commands()` takes typed mounts for tooling ContainerSpec has no helper for.
`CacheMount` persists a directory across builds, and `SecretMount` exposes a
caller-supplied build secret for one `RUN` without putting its value in the spec:

```python
from containerspec import CacheMount, ImageSpec, SecretMount

spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).run_commands(
    "make -C /src install",
    mounts=[
        CacheMount("/var/cache/ccache"),
        SecretMount("build_token", required=True),
    ],
)
```

Mounts render in the order given, before the commands, on the single chained
`RUN`, and inherit the active non-root user's `uid`/`gid` so the cache is
writable and secrets are readable by that user (for an unknown non-root user
without explicit `uid=`/`gid=`, cache mounts are omitted and secret mounts
raise `ValueError` unless a world-readable `mode=` such as `"0444"` is set).
Under `buildkit=False` a cache mount is omitted (without cross-build
persistence); a secret mount instead raises `ValueError`, because the classic
builder has no way to pass it. `ImageSpec.build()` does not forward build
secrets and raises `ValueError` when any stage the build reaches contains a
`SecretMount` (on any backend; an untargeted build reaches every transitive
stage); render with `to_dockerfile()` and pass secrets to the builder yourself:

```bash
docker buildx build --secret id=build_token,src=./build_token.txt -f Dockerfile .
buildah build --secret id=build_token,src=./build_token.txt -f Dockerfile .
```

`copy()`, `copy_from_stage()`, and `copy_from_image()` also accept `chmod=`
(three or four octal digits) to set the mode as the file lands instead of
adding a `RUN chmod` layer:

```python
spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
    "./run.sh", "/usr/local/bin/run.sh", chmod="755"
)
print(spec.to_dockerfile())  # COPY --chmod=0755 ./run.sh /usr/local/bin/run.sh
```

`COPY --chmod` requires BuildKit, so portable `buildkit=False` rendering raises
`ValueError` rather than emitting a directive the classic builder rejects.

## STOPSIGNAL, SHELL, and multiline RUN scripts

`stopsignal()` renders `STOPSIGNAL` from a Linux signal name or an integer
`1..64` (names are case-insensitive, accept one optional `SIG` prefix, and are
never cross-mapped to numbers). `shell()` renders `SHELL` from an argv and
affects later shell-form `RUN` steps; the built-in POSIX layers
(`add_python()`, `chown()`, `user()`) switch to an explicit `/bin/sh -c` exec
form once a custom shell is active, so they keep working.

`run_script()` turns one multiline script into a single `RUN`. BuildKit renders
a quoted heredoc with a delimiter chosen so no script line can close it early;
the body runs verbatim, so indentation, blank lines, comments, and a leading
`#!` are preserved. `shell=` names the stdin-reading interpreter argv
(`"python3"` or `["/bin/bash", "-euo", "pipefail"]`); without it the active
`SHELL` applies (`/bin/sh -c` by default). A `#!` body requires BuildKit unless
`shell=` is given. Under `buildkit=False` the script (or the heredoc expression
naming an explicit interpreter) is passed to the active shell as one argument:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .stopsignal("SIGTERM")
    .shell(["/bin/sh", "-eu", "-c"])
    .run_script(
        "# comments and blank lines are content\n"
        "first=one\n"
        "second=two\n"
        'printf "%s\\n" "$first" "$second"\n'
    )
    .run_script("import sys\nprint(sys.version_info[:2])\n", shell="python3")
)
print(spec.to_dockerfile())
# # syntax=docker/dockerfile:1.7
# FROM python:3.12-slim
#
# # stopsignal("SIGTERM")
# STOPSIGNAL SIGTERM
# ...
# # run_script()
# RUN <<'EOF'
# # comments and blank lines are content
# first=one
# ...
# EOF
```

`run_script()` accepts the same `mounts=` (`CacheMount`/`SecretMount`/`BindMount`)
contract as `run_commands()` and participates in the same `build()` secret
rejection. The raw `--mount` flag guard applies to `run_commands()` commands
only, never to script bodies.

`BindMount` exposes build inputs to one `RUN` without copying them into the
image. A host bind names a host file or directory, is hashed at construction
time unless the spec sets `hash_copies=False`, and is staged into the isolated
build context by `build()`:

```python
from containerspec import BindMount, ImageSpec

spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).run_commands(
    "cat /app/uv.lock",
    mounts=[BindMount("/app/uv.lock", source="uv.lock")],
)
print(spec.to_dockerfile())
# RUN --mount=type=bind,source=uv.lock,target=/app/uv.lock cat /app/uv.lock
```

`source=` accepts a file or directory relative to `context_dir=` or the process
working directory. `ignore=` filters entries inside a directory source with the
same glob rules as `copy()`, and `content_hash=` skips construction-time
hashing when the bytes are only available later (a cache-miss build still needs
those bytes locally to stage them). Host binds are read-only unless `rw=True`;
writes are then allowed during the `RUN` but never reach the final image or the
original host source.

`from_stage=` mounts a path from an earlier stage, `from_image=` mounts a
registry image's filesystem, and both accept `source=` to select a path inside
the source (omit it, or pass `"."`/`"/"`, to mount the root). A `from_stage`
mount registers that stage and its transitive dependencies:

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

Both BuildKit and Buildah builds accept bind mounts. `buildkit=False` rejects
any bind mount with `ValueError` instead of dropping it, because a command that
reads the wrong files is worse than a failed render.

A raw `--mount` or `--mount=...` token in the leading Dockerfile `RUN` option
region of a `run_commands()` command raises `ValueError`: use `mounts=[...]` so
mount validation, ownership, digest pinning, and host staging still apply.
Ordinary shell commands that pass `--mount=foo` as
an argument or run `mount --bind /a /b` are unaffected.

Layers with mounts name them in the generated annotation, so a committed
Dockerfile can be audited without the spec:

```text
# run_commands("cat /app/uv.lock") mounts=[BindMount(target="/app/uv.lock", source="uv.lock")]
```

## copy() with content hashing

By default, `copy()` hashes local sources at spec construction time and includes
the hash in the canonical payload, so editing a copied file and rebuilding produces
a new hash (no stale cache). For auto-hashed sources, `build()` re-verifies staged
sources against that recorded hash and fails loudly if files mutated after spec
construction so stale tags are never built with different bytes:

```python
from containerspec import ImageSpec

# ./app.py exists on disk; its content is hashed into the spec.
spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy("./app.py", "/app/app.py")
```

When copying a directory, pass `ignore=` with glob exclusion patterns to exclude
build artifacts or caches from both content hashing and build-context staging:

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

When the digest is already known — for example an artifact fetched in CI — pass
`content_hash=` explicitly to skip the construction-time hash:

```python
spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).copy(
    "./artifact.tar",
    "/app/artifact.tar",
    content_hash="sha256:abc123def456",
)
```

`to_dockerfile()`, `content_hash()`, and `tag()` remain pure in-memory
operations with `content_hash=`. The supplied hash is trusted rather than
recomputed at build time, but a cache-miss `build()` still stages every source
into the build context, so each path must exist on disk for that export. With
hashing enabled, if a source path does not exist and no `content_hash` is
provided, `copy()` raises
`FileNotFoundError` pointing at both the `content_hash=` and `hash_copies=False`
escape hatches.

When no copy source or host bind is available locally at all, set
`hash_copies=False` once on the spec instead of spelling `content_hash=` on every
call:

```python
from containerspec import BindMount, ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False, hash_copies=False)
    .copy("./app", "/app")
    .run_commands("cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="./uv.lock")])
)
```

Construction, `to_dockerfile()`, `content_hash()`, and `tag()` then never read
the host filesystem. Each layer records an empty content hash, so the spec is
byte-identical to passing `content_hash=""` to every `copy()` and `BindMount`:
same Dockerfile, canonical payload, content hash, and tag. Argument validation
stays eager and an explicit `content_hash=` still wins. On a cache-miss local
build, `build()` still stages sources, so literal paths must exist and raw globs
must be replaced with the literal paths they should match. Source edits do not
change this spec's identity, and a warm ContainerSpec cache hit returns the
earlier artifact without staging them. Pass `no_cache=True` to force a fresh
export of changed bytes, or leave hashing enabled when edits should bust the
cache automatically. `from_stage()` inherits the policy, and an explicit
`hash_copies=` overrides it in either direction.

Symlinks inside a copied directory are staged verbatim and must use a relative
target that stays inside the copied tree (`link -> target.txt`). Absolute
targets, targets that escape the tree, targets that leave it on the way and
re-enter it by name (`a -> .` with `link -> a/../<copied dir name>/file.txt`),
and symlinked copy sources raise `ValueError`; pass the resolved target path
instead of a symlink.

### Host-path-independent source identity

The canonical payload records what each source contributes to the image, never
where it lives on the host: an auto-hashed directory source's identity is the
literal `"."` (Docker `COPY <dir> <dest>` copies contents only) and a file
source keeps its basename. Identical inputs staged from different scratch
directories (`/tmp/run-123/app.whl` vs `/tmp/run-456/app.whl`) share one
content hash and tag, so a build whose tag already exists returns that image
after canonical rendering without staging a build context or exporting an
image. When a build does run, a source with no explicit `context_dir` stages at
a host-path-independent path (`ctx_<sha256>` for directories and
`ctx_<sha256>/<basename>` for files), so relocated identical sources emit
byte-identical `COPY` instructions for BuildKit layer cache reuse across runs. A
source resolved against an explicit `context_dir` keeps its repository-relative
path instead whenever the build can place it unambiguously, so its `COPY` and
bind `source=` selectors match the ones a raw `docker buildx build ... <repo>`
emits and can share BuildKit layers with it.
For an auto-hashed source in
an otherwise unchanged copy layer, changing its content, kind, image-facing
basename, or mode bits does recalculate it. A flat directory copy ignores its
own root mode because Docker copies only its contents; with `parents=True`, the
source directory itself reaches the image, so its root mode participates in the
hash, as does the mode of every parent directory preserved above it. With
`parents=False`, a source passed with an explicit `content_hash=` is never
statted, so it canonicalises as a file: a directory keeps its basename instead of
`"."`, and a glob-like name keeps its full source text. In that mode, literal
explicit-hash paths still discard their host parents.

### Copying a subdirectory with an explicit context root

`context_dir=` resolves copy sources against an explicit host root, so a
monorepo service directory can be copied without changing the process working
directory:

```python
from containerspec import ImageSpec, load_dockerignore

spec = ImageSpec.from_registry("node:22", pin_digest=False, context_dir="./repo").copy(
    "web", "/app", ignore=load_dockerignore("./repo/.dockerignore", subdir="web")
)
```

The root is normalized to an absolute path at construction without disk access,
inherited by `from_stage()`, and overridable per `copy()` call. Absolute sources
and `..` segments are rejected, and a symlinked source or escaping symlinked
directory fails closed; the root itself may be a symlink. The root never reaches
the Dockerfile, staged names, or content hash, so identical trees from two
checkouts build and cache identically — while two stages copying the same
relative source from different roots are a real stage-name conflict.

### Preserving parent directories with `copy(parents=True)`

Plain `COPY` flattens basenames into the destination, so one layer holding
`packages/a/pyproject.toml` and `packages/b/pyproject.toml` would collide.
`parents=True` renders `COPY --parents`, which keeps each source's relative
directories under the destination:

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
Sources keep the caller's order, each glob's matches sort by relative path, and
a path matched by two sources is copied once, so the hash, tag, and Dockerfile
are the same as passing the matched literals in that order. A glob that matches
nothing raises `FileNotFoundError` naming the pattern.

The supported syntax is `*` for any run of characters inside one path segment
(dotfiles included), `?` for exactly one character, `[abc]` and `[a-z]` for a
character class, a whole `**` segment for zero or more directories, and a
trailing `/` for directories only. `src/**/*.toml` therefore matches manifests at
every depth, and a matched directory brings its own subtree, so `packages/**`
selects `packages` rather than every file below it. An embedded `**` and a
malformed character class raise `ValueError` naming the source. Symlinked
directories reached through a wildcard are never followed; name any symlinked
workspace root explicitly as a literal path instead of relying on a wildcard to
traverse it.

Expansion is literal first: a source that exists under its exact spelling stays
literal even when its name contains `*`, `?`, or `[`, so a file named
`artifact[1].whl` is copied as itself, and only a spelling that does not exist
enters glob matching. `ignore=` then applies to the expanded paths exactly as it
does to literal ones. `parents=False` sources never expand.

On a cache-miss build, `build()` re-runs each glob-expanded layer's recorded
patterns while it assembles the build context and fails closed with `ValueError`
before the builder runs when a file was added, removed, or renamed after
construction, naming the pattern, the expected and actual match counts, and the
first differing path; warm cache hits return the cached artifact for the
construction-time hash without disk I/O. Without `context_dir=`, glob
revalidation (like literal copy staging) resolves relative to the working
directory at build time; pass `context_dir=` for working-directory-independent
builds. An explicit `content_hash=` instead keeps its glob spelling raw in
`to_dockerfile()`, so rendering stays disk-free, and `build()` fails with
`FileNotFoundError` when no source exists under that literal spelling. Omit
`content_hash=` for automatic expansion, or enumerate the literal paths yourself.

`--parents` needs a directory destination ending in `/` even for one source, and
every source must be a relative path below the context root: absolute paths,
`..` segments, an internal or trailing `.` segment, and the context root itself
(`.`/`./`) raise `ValueError`, while a leading `./` stays valid and normalizes
away.

`--parents` is stable from `docker/dockerfile:1.20`, so an omitted `syntax=`
promotes the `# syntax=` directive to that frontend across `to_dockerfile()`,
`content_hash()`, `tag()`, and `build()`; an explicit value or `syntax=None`
is honoured verbatim and becomes the caller's responsibility. `buildkit=False`
rejects the layer. `Copy(parents=True)` is also not enabled on `BuildahBackend`
(ContainerSpec does not probe Buildah CLI versions), so `BuildahBackend` rejects
the spec before digest lookup, cache lookup, or staging; use `BuildKitBackend`
or `parents=False`.

Staging keeps the image layout correct without exposing the host tree. A source
with `context_dir=` is staged at its repository-relative path whenever the
layout allows it, so the emitted selector matches a raw Buildx build of the
same Dockerfile and the staged bytes are shared with a covering `COPY .` of the
same root. A fallback source (no `context_dir`, a path conflict, or a differing
selection) lives under a deterministic `ctx_<sha256>` prefix and renders
`COPY --parents ctx_<sha256>/./packages/a/pyproject.toml /app/`; BuildKit strips
the prefix at the `/./` pivot, so the image gets
`/app/packages/a/pyproject.toml` with no `ctx_*` wrapper. Each preserved parent
directory is staged with its host mode, so directory permissions match a raw
build of the same repository. Build-time re-verification hashes staged bytes
with the same parent-aware identity, so a manifest, directory, or preserved
parent directory's mode edited after spec construction still fails loudly.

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

```python
import asyncio
from containerspec import BuildKitBackend, ImageSpec, load_dockerignore

repo = "./repo"


def make_spec() -> ImageSpec:
    return ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo).copy(
        ".", "/app", ignore=load_dockerignore(f"{repo}/.dockerignore")
    )


# Render with the frontend the raw build will also use, then pass the same
# syntax= to build() so both sides produce the same LLB.
syntax = "docker/dockerfile:1.7"
with open(f"{repo}/Dockerfile", "w") as handle:
    handle.write(make_spec().to_dockerfile(syntax=syntax))

# Dockerfile is now part of the COPY . input, so hash a fresh spec after writing it.
spec = make_spec()
built = asyncio.run(
    spec.build(
        "myapp",
        backend=BuildKitBackend(
            builder="ci-builder",
            cache_from=("type=local,src=/mnt/buildkit-cache",),
            cache_to=("type=local,dest=/mnt/buildkit-cache,mode=max",),
        ),
        syntax=syntax,
        pull=False,
    )
)
# A raw build then shares the same cache with:
# docker buildx build --builder ci-builder -f repo/Dockerfile repo \
#   --cache-from type=local,src=/mnt/buildkit-cache \
#   --cache-to type=local,dest=/mnt/buildkit-cache,mode=max
```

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
comments are skipped (an indented `#` is a literal rule); slash-free rules
(`*.md`, `build`) match the copied root only — Docker's behaviour, distinct
from `.gitignore` — while rules containing `/` or `**` are root-relative; a
trailing `/` is dropped; `*` and `?` stay within one path segment, `**`
crosses segments only when it is a whole path segment (`**/foo`, `foo/**`,
`a/**/b`), and `[^...]` character classes are supported. A leading `!`
re-includes paths excluded by an earlier rule: rules apply in file order and
the last match wins, so a deny-by-default `*` followed by `!app/` and
`!web/public/brand/*.png` ships exactly those paths. Whitespace after `!` is
dropped (`! app/` negates `app`) and a negated rule must still name a path.
Re-excluding an ancestor after a deeper re-inclusion (for example `a`, `!a/b`,
`a`) strictly excludes `a/b` under last-match-wins semantics, intentionally
stricter than Docker/Moby's daemon (which still includes `a/b`).
Unsupported or ambiguous syntax (empty negation `!`, backslash escapes, `..`
path segments, `**` embedded in a path segment, degenerate rules, `[!...]`
negation, unclosed or malformed character classes) fails closed with a
`ValueError` citing `{path}:{lineno}`.
A slash-free pattern passed straight to `copy(ignore=...)` instead matches
entry basenames at any depth (see [copy() with content
hashing](#copy-with-content-hashing)), so moving a rule between the two APIs
can change what is excluded and hashed.

Pass `subdir=` to rebase the root file onto a subdirectory copy:

```python
spec.copy("web", "/app", ignore=load_dockerignore("./.dockerignore", subdir="web"))
```

Each rule is rebased exactly (the segment-level derivative, not a prefix
strip), so ancestor rules, `!` re-inclusions, and rules such as `**/web/dist`
keep their meaning inside `web/`; a rule that already matched `web` becomes the
universal `**`, and a rule that cannot match inside is dropped. `None`, `"."`,
and `"./"` return the unchanged root translation, every rule is still validated
with `{path}:{lineno}` diagnostics even when dropped, and an empty,
whitespace-only, absolute, backslash-separated, control-character, or
`..`-containing `subdir` raises `ValueError`.

## Render a Dockerfile without Docker

`to_dockerfile()`, `content_hash()`, and `tag()` run locally in memory — no
Docker daemon, no `docker buildx`, no `docker` Python package required (with
`pin_digest=False`):

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", pin_digest=False)
    .add_python("3.12")
    .uv_pip_install("vllm")
    .env({"HF_HOME": "/home/warden/.cache/huggingface"})
    .user(uid=1001, gid=1001, name="warden")
    .chown("/home/warden/.cache/huggingface")
    .entrypoint([])
)

print(spec.to_dockerfile())
print(spec.tag("warden/vllm"))  # warden/vllm:sha-<16 hex chars>
```

Both `arg(name, default=None, *, expand=False)` and
`env(vars, *, expand=False)` escape `$` as `\$` by default so literal values
survive Docker build-time substitution intact. Pass `expand=True` to opt in to
build-time variable expansion (for example `arg("SUB", "$BASE/app", expand=True)`
or `env({"PATH": "/app/.venv/bin:$PATH"}, expand=True)`).

Attach OCI metadata with `label(labels, *, expand=False)` — keys are validated against an
OCI-compatible allowlist (rejecting any key starting with the reserved
`containerspec` prefix, case-insensitively), sorted deterministically, and rendered with
double-quoted values. By default `$` in values is escaped so values survive
build-time substitution intact; pass `expand=True` to leave `$VAR` / `${VAR}`
references intact for `ARG`-backed metadata such as a `GIT_SHA` build arg.
References then resolve from an `ARG` default, a preceding `ENV`, a value passed
to `build(build_args=...)`, or `--build-arg` passed to an external builder via
`to_dockerfile()`.
Because labels participate in `content_hash()`, compute
the hash on the unlabeled spec first when stamping a version label:

```python
base = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("httpx")
stamped = base.label({"org.opencontainers.image.version": f"sha-{base.content_hash()[:16]}"})
print(stamped.to_dockerfile())
```

### Digest-pinned Dockerfiles for external builders

To render a digest-pinned Dockerfile and matching content hash/tag for an
external builder (without coupling `to_dockerfile()` to network I/O), resolve
digests once via `await spec.resolve_digests(...)` using either a Docker
`client=` or a custom sync/async `resolver=`, then pass `resolved_digests=` to
`to_dockerfile()`, `content_hash()`, and `tag()`:

```python
import asyncio
from containerspec import ImageSpec

spec = ImageSpec.from_registry("python:3.12-slim").add_python("3.12")

# Pass either client=docker.from_env() or resolver=<sync-or-async callable>:
digests = asyncio.run(spec.resolve_digests(resolver=lookup_oci_digest))

pinned_dockerfile = spec.to_dockerfile(resolved_digests=digests)
pinned_tag = spec.tag("myapp", resolved_digests=digests)
```

Every entry in `resolved_digests` is validated as a safe image reference and
OCI digest, and every eligible unpinned reference in the spec must be present
(extra valid entries are allowed so related specs can share one resolved map).
Pass `target_stage=` to `resolve_digests()`, `content_hash()`, `tag()`, or
`build()` to scope that work to one named stage and its transitive upstream
stages; a targeted pin mapping then only has to cover reachable references.
Pass the same target when consuming that mapping. A scoped mapping may not be
complete for `to_dockerfile()`, which always renders and requires pins for the
full graph.

#### Reading digest pins from a Dockerfile

When a Dockerfile rendered from the spec is committed with its pins,
read them back instead of resolving anything. `load_dockerfile_pins(path)`
reads a file and `parse_dockerfile_pins(text)` reads the same content from
memory; both return the mapping `build()`, `to_dockerfile()`, `content_hash()`,
and `tag()` accept:

```python
import asyncio
from containerspec import ImageSpec, load_dockerfile_pins

spec = ImageSpec.from_registry("python:3.12-slim").copy_from_image(
    "ghcr.io/acme/tools:1.2", "/bin/tool", "/usr/local/bin/tool"
)
pins = load_dockerfile_pins("Dockerfile")

built = asyncio.run(spec.build("myapp", resolved_digests=pins))
print(spec.to_dockerfile(resolved_digests=pins))
```

The loader reads `FROM [--platform=...] <ref> [AS <stage>]`, `COPY --from=<ref>`,
and `RUN --mount=...,from=<ref>`, follows Docker's lexical rules (parser
directives, comments, line continuations, and BuildKit heredoc bodies are never
mistaken for instructions), and keys each entry by the reference exactly as
written before the `@`. Unpinned references, stage names, and `$VAR` references
are skipped, identical pins are deduplicated in first-seen order, and two
different digests for one reference fail with `SpecValidationError` naming both
line numbers. `ONBUILD` instructions are ignored by contract. A file larger
than 16 MiB, an invalid pinned reference, or malformed `RUN --mount` options
also fail closed.

Each key keeps the tag it was pinned for, so a digest is never applied to a
different tag. That splits the two Dependabot shapes cleanly:

- A minor-floating, digest-pinned tag such as `python:3.14-slim@sha256:...`
  keeps its key when Dependabot refreshes the digest, so the loader output can
  go straight to `resolved_digests=`. Prefer this shape when a base image's
  patch level is not part of the specification.
- An exact patch tag such as `python:3.14.2-slim@sha256:...` changes key when
  Dependabot bumps it to `python:3.14.3-slim@sha256:...`. A spec still naming the
  old patch tag then fails closed with the missing-reference error rather than
  reusing an older digest, so select the refreshed key first:

```python
from containerspec import ImageSpec, load_dockerfile_pins, match_dockerfile_pin

pins = load_dockerfile_pins("Dockerfile")
base = match_dockerfile_pin(pins, "python", r"3\.14\.\d+-slim", default="python:3.14.2-slim")
spec = ImageSpec.from_registry(base)
print(spec.to_dockerfile(resolved_digests=pins))
```

`match_dockerfile_pin()` compares the whole tag against the pattern, compares
the repository verbatim (a registry port stays part of the repository, not the
tag), and skips digest, untagged, and empty-tag keys. It returns the unique
matching key and fails with `SpecValidationError` naming every candidate when
more than one tag matches. The optional `default` is validated up front even
when a pin matches: it must name the same repository and a tag the pattern
accepts, and it is returned only when no pinned tag matches. Because a returned
`default` is not present in `pins`, passing that same `pins` mapping straight to
`resolved_digests=` still fails closed with a missing-digest error until a fresh
digest is resolved (for example via `spec.resolve_digests(...)`).

When a BuildKit Dockerfile uses `add_python()` with the built-in `uv` pin,
`DEFAULT_UV_PIN` exposes that release as a frozen `UvPin` (`version`,
`image_digest`, `image_ref`, `pinned_image`, and `tarball_sha256`), so you can
cross-check `pins[DEFAULT_UV_PIN.image_ref]` against `DEFAULT_UV_PIN.image_digest`
without importing internal modules.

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

##### Verifying pin completeness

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

### Non-BuildKit Dockerfiles

By default, `to_dockerfile()` (`buildkit=True`) emits `# syntax=docker/dockerfile:1.7`,
BuildKit `--mount=type=cache` and `--mount=type=bind` flags, and, for
`add_python()` without a custom
`uv_version`, a digest-pinned `COPY --from=ghcr.io/astral-sh/uv:<version>@sha256:...`.
When targeting non-BuildKit builders (such as Modal, Beam,
or legacy Docker), pass `buildkit=False` to omit `# syntax=docker/dockerfile:1.7`,
omit `--mount=type=cache` flags, and switch `add_python()` from
`COPY --from=ghcr.io/astral-sh/uv:...` to a SHA-256-verified tarball download
(avoiding implicit BuildKit directives and implicit external-image `COPY --from`).
A `BindMount` in the spec makes `buildkit=False` rendering raise `ValueError`,
because dropping the mount would change what the command reads.
Explicit `copy_from_image()` layers still emit `COPY --from=<image>` (supported
by BuildKit and classic Docker / `DockerBackend`, but rejected by remote
builders that disallow external-image `COPY --from`):

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .apt_install("curl", "git")
    .add_python("3.12")
    .uv_pip_install("httpx")
)

# Omits the BuildKit syntax header and --mount=type=cache flags, and
# downloads a pinned, SHA-256-verified uv release tarball for add_python():
portable_dockerfile = spec.to_dockerfile(buildkit=False)
print(portable_dockerfile)
print(spec.tag("myapp", buildkit=False))  # distinct hash/tag from buildkit=True
```

Key portable rendering and user-switching behaviors:

- **`add_python(version, *, uv_version=None, uv_digest=None)`** installs Python via
  `uv` into `/opt/venv` when running as root, or `{home}/.venv` when a non-root
  user is active (in both BuildKit and portable modes). `uv_version=` selects a
  specific `uv` release: `to_dockerfile()` keeps it tag-only unless `uv_digest=`
  or a covering `resolved_digests=` mapping (for example from
  `await spec.resolve_digests(...)`) is supplied, and with `pin_digest=True`
  (the default) build-time digest resolution pins its manifest when a Docker
  client is available;
  `uv_digest=` pins that manifest explicitly, requires `uv_version=`, and always
  stays pinned. An explicit `uv_version=` is rejected with `buildkit=False`,
  which can only verify the
  built-in tarball. In `buildkit=False` mode, it downloads a
  pinned, SHA-256-verified `uv` release tarball instead of `COPY --from` so
  hosted non-BuildKit remote builders (such as Modal and Beam) that reject
  external-image `COPY --from` work cleanly (inferring the distro family from
  the base image when `distro=` is unset; it installs `curl` only when `curl`,
  `wget`, and `python3` are all absent, so Alpine and `python:*-slim` bases are
  left untouched; non-root portable mode requires one of those three in the
  image). BusyBox bases are rejected in both modes: uv-managed Python needs a
  glibc or musl loader that BusyBox does not provide — use an Alpine or
  Debian/Ubuntu base.
- **Installer supply-chain boundary:** default `add_python()` pins its `uv`
  bootstrap by digest (`@sha256:...` in BuildKit mode, SHA-256 checksums in
  portable mode). A custom `uv_version=` is digest-pinned when `uv_digest=` is
  supplied, when rendered with a covering `resolved_digests=` mapping, or when
  build-time resolution succeeds; otherwise its BuildKit reference
  remains tag-only. By contrast, `nvm_install()`, `rust_install()`, and `brew_install()`
  execute upstream installer scripts fetched at build time without content
  digests; treat them as floating upstream inputs.
- **`switch_user(user, *, home=None)`** emits a bare `USER <user>` switch
  without creating an account; `home` must be an absolute path and must agree
  with any active `ENV HOME` or earlier `.user()` `/etc/passwd` home (mismatches
  raise `ValueError` at render time because bare `USER` does not change runtime
  `$HOME`). A deferred account registered by
  `.user(..., on_conflict="reuse", switch=False)` is activated by numeric id
  (`.switch_user("1000:1000")`), not by the requested
  name, because the reused account may carry a different name; a reused
  account's `/etc/passwd` home is unknown at render time, so pass `home=` only
  together with a matching `.env({"HOME": ...})`. Named users
  without a known numeric uid omit BuildKit cache mounts (preventing root-owned
  `EACCES` errors), and numeric switches such as `switch_user("1000:1000")`
  followed by cache or tool installers need a known home: an explicit `home=`
  or a preceding `.user(create_home=True)`.
- **`user(*, uid, gid, name, alpine=False, create_home=True, home=None, shell=None, switch=True, system=False, on_conflict="error")`**
  creates the account and sets the numeric `USER uid:gid`. Pass `create_home=False` for
  accounts that must not own a home directory, an absolute `home=` for a service
  directory such as `/var/lib/app`, and an absolute `shell=` such as
  `/usr/sbin/nologin`. Pass `system=True` to create a system account
  (`groupadd -r`/`useradd -r`, or `addgroup -S`/`adduser -S` once the spec knows
  the base is Alpine via `alpine=True`, `from_registry(..., distro="alpine")`, or
  a preceding `.apk_install()`; a first-layer `.user(system=True)` without one of
  those renders `groupadd -r` and fails mid-build); `uid`/`gid` are used verbatim
  rather than clamped, and a custom distro profile without the pure creation
  templates raises `SpecValidationError` naming the missing fields. Pass
  `on_conflict="reuse"` when the base image already owns
  `uid`/`gid` (for example `ubuntu:24.04` and `node:22-slim`, which both ship
  `1000:1000`): a pure-POSIX preflight scans `/etc/group` and `/etc/passwd`
  completely before mutating anything, reuses the group and account that own
  the ids (even under a different name), and creates only what is missing.
  Same-named ids that disagree, a `uid` bound to another `gid`, or an explicit
  mismatched `shell=` fail closed before any creation command runs, while
  `shell=None` preserves the existing shell and `system=True` only affects
  creation. Direct reuse emits `ENV HOME` for the account's effective home
  unless an `ENV HOME` is already active (even with `create_home=False`,
  without creating that directory, while home caches and `BuiltImage.hf_home`
  remain disabled); with `switch=False` neither `USER`
  nor `ENV HOME` is emitted and the account is activated by numeric id. Custom
  options render an idempotent `/etc/passwd` check
  and follow the home through cache mounts, tool installers, and
  `switch_user()`. With `create_home=False`, creation still records `home` in
  `/etc/passwd` (driving runtime `$HOME`), while reuse leaves an existing entry
  untouched; render-time optional home cache
  mounts are omitted, `uv_pip_install()` and `uv_sync()` render `--no-cache`,
  `pnpm_install_lockfile()` omits its home-derived store cache mount and
  `--store-dir` unless an explicit `store_dir=` is passed (which keeps the
  BuildKit cache mount because the account's numeric identity is known, and an
  active literal `ENV XDG_CACHE_HOME` still mounts the metadata cache),
  `BuiltImage.hf_home` is `None` unless `ENV HF_HOME` has a statically known
  literal value, and the installers that render the home path (`add_python()`,
  `nvm_install()`, `pnpm_install()`, `pnpm_setup()`, `uvx_install()`,
  `rust_install()`, `brew_install()`) raise `ValueError`.
  `npm_install()`, `yarn_install()`, and `go_install()` omit their optional home
  cache mounts and still render, while still writing caches or global installs
  under the container's `$HOME`; `cargo_install()` mounts `/opt/cargo/registry`
  and `/opt/cargo/git` when no earlier `rust_install()` set `CARGO_HOME`, while
  Cargo's default install prefix still follows `$HOME/.cargo` when `CARGO_HOME`
  is unset. Because a `create_home=False` account does not own `$HOME`, place
  these installers before `.user()`. When provisioning a writable home
  directory outside `.user()`, opt back in with matching runtime `$HOME` via
  either `.user(..., create_home=False, home="/var/lib/app").chown("/var/lib/app").switch_user("app", home="/var/lib/app")`
  or `.user(..., create_home=False, home="/nonexistent").env({"HOME": "/var/lib/app"}).chown("/var/lib/app").switch_user("app", home="/var/lib/app")`.
  Pass `switch=False` to create and register the account without leaving the
  active user: root (or whoever is active) stays active so root-privileged
  install steps continue, the `RUN` line emits account creation only, and a
  later `.switch_user(name)` (or numeric `"uid:gid"`, which is required for
  `on_conflict="reuse"`) activates the registered account
  for ownership resolution, cache mounts, and `BuiltImage.uid` /
  `BuiltImage.hf_home`. After initial root with no user selected, bare `.chown()`
  fails eagerly with an error naming `switch=False`; an earlier active user
  remains valid for ownership resolution. Pass `switch="name"` to emit
  `USER <name>` instead of the numeric `USER uid:gid` default (`switch="numeric"`
  is an explicit alias for the default, with identical output and content hash);
  mount ownership, home resolution, `BuiltImage.uid`, and `BuiltImage.hf_home`
  stay numeric, and the name is restored after `.chown()` root sandwiches in the
  current stage and across `from_stage()` stages. Kubernetes cannot resolve a
  named `USER` before startup, so pair `runAsNonRoot: true` with an explicit
  numeric `runAsUser` (and `runAsGroup`).
- **`chown(path, *, uid=None, gid=None)`** takes ownership recursively, defaulting
  to the active user from the nearest preceding `.user()` or `.switch_user()` —
  including one inherited from a parent stage — and wraps the `RUN` in a
  `USER root` sandwich when a non-root user is active. Without an explicit
  `uid=`/`gid=` it raises `ValueError` when no user was selected (naming
  `switch=False` when an earlier `.user(..., switch=False)` created an account
  without activating it), or when the
  active user has no statically known numeric uid and gid: pass both explicitly
  or switch with a numeric `uid:gid`.
- **Cache identity & backend auto-detection:** `content_hash(*, client=None, buildkit=True, resolved_digests=None, build_args=None, platform=None, syntax="docker/dockerfile:1.7", target_stage=None)`
  and `tag(name, *, client=None, buildkit=True, resolved_digests=None, build_args=None, platform=None, syntax="docker/dockerfile:1.7", target_stage=None)`
  depend on digest pinning, `buildkit`, and the build-invocation inputs, including `target_stage`. With
  default `pin_digest=True`, passing a Docker `client` resolves registry digests
  (matching `DockerTarget`), passing `resolved_digests=` uses pre-resolved
  digests directly with no network I/O (matching `client=` byte-for-byte; passing
  both raises `ValueError`), and omitting both hashes the tag string (matching
  daemonless targets); `buildkit=True` is the default, while `buildkit=False`
  produces a distinct content hash and tag matching `DockerBackend`
  (`supports_buildkit=False`). `build_args`, `platform`, and `syntax` shape the
  root identity exactly as `build()` forwards them, while `target_stage` hashes
  the selected stage and its transitive upstream stages with any suppressed
  inner `stage_name` removed plus the file-global `ARG` prelude, matching direct
  standalone hashing for the standard `stage_name=None` `.with_stage(...)` idiom
  when the file declares no global `ARG` (while differing if a nested spec
  carries its own `stage_name`; nested stage hashes stay
  invocation-independent). Because the prelude belongs to the whole file, a
  global `ARG` change on any stage changes every target's hash and tag.
  `build()` automatically passes the backend's
  `supports_buildkit` setting (`True` by default for third-party `BuildBackend`
  implementations; `False` for `DockerBackend`). Callers needing an exact tag
  match should pass the same invocation inputs as `build()`, or read
  `BuiltImage.tag` returned by `build()`.
  `auto_detect_backend()` checks `docker buildx version` and falls back to
  `DockerBackend` when `docker` or `buildx` is unavailable.

### Customizing or omitting the `# syntax=` directive

`syntax=` controls the `# syntax=` parser directive emitted in BuildKit mode.
Pass a custom frontend image (`syntax="docker/dockerfile:1.10"`), a
digest-pinned one (`syntax="docker/dockerfile:1.7@sha256:..."`), or
`syntax=None` to omit the directive entirely — useful for air-gapped
environments where BuildKit's built-in frontend already supports the emitted
`--mount=type=cache` flags and `COPY --from` lines, so no external frontend
image is fetched. Non-`None` values are validated as image references (in both
`buildkit` modes) and reject injection or malformed digests with a
`ValueError`. `buildkit=False` always omits the directive regardless of
`syntax`, so callers forwarding both flags never break when they toggle the
portable switch. In BuildKit mode the effective `syntax` is part of the root
`render_sha256`/tag, so `build(syntax=s).tag == tag(..., syntax=s)`; portable
hashes stay syntax-neutral, and a non-`None` `syntax` is still validated there.
When `syntax=` is omitted, a spec that copies with `parents=True` promotes the
directive to `docker/dockerfile:1.20`, the first frontend where `COPY --parents`
is stable; an explicit value (including `syntax=None`) is never promoted.

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .apt_install("curl", "git")
    .add_python("3.12")
    .uv_pip_install("httpx")
)

# Omits the `# syntax=` parser directive so BuildKit uses its built-in frontend
# instead of fetching one. Images the spec references itself (add_python()'s
# `COPY --from=ghcr.io/astral-sh/uv:...`) still need a registry or local mirror.
airgapped_dockerfile = spec.to_dockerfile(syntax=None)
# Or select a specific frontend version (a `@sha256:...` digest pins it exactly):
pinned_dockerfile = spec.to_dockerfile(syntax="docker/dockerfile:1.10")
```

### File headers and layer comments

`to_dockerfile()` prefixes each layer's output with a generated `# ...`
annotation. When the generated file is committed or shipped, replace those
annotations with an ownership header and suppress the rest by passing
`header=` and `comments=False`:

```python
spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")

print(
    spec.to_dockerfile(
        header=["DO NOT EDIT - generated by containerspec", "Source: app/spec.py"],
        comments=False,
    )
)
# # syntax=docker/dockerfile:1.7
# # DO NOT EDIT - generated by containerspec
# # Source: app/spec.py
#
# FROM alpine:3.20
#
# RUN echo hi
```

`header=` accepts a `str` or a sequence of lines and is emitted exactly once
(after the `# syntax=` directive when one is present, otherwise at line 1), with
a blank line before the first `FROM` so BuildKit never attaches it to the stage
as a doc comment. Blank lines become a bare `#`, lines already starting with
`#` are kept, and every other line is prefixed with `# `. A header cannot
declare a parser directive: `syntax=`, `escape=`, and `check=` are rejected
(pass `syntax=` for the real directive). `comments=False` removes only the
generated annotations; `# syntax=`, the header, stage comments, instruction
comments, and `#`/`#!` lines inside a `run_script()` heredoc body stay intact,
and an annotation-only layer leaves no blank separator behind. Every option is
presentation-only: `content_hash()`, `tag()`, and `build()` are unaffected, the
canonical payload is unchanged, and the defaults render byte-identically to
previous releases.

#### Stage and instruction comments

A comment that explains one stage or one instruction belongs next to it. Pass
`comment=` to `from_registry()`, `from_stage()`, or `with_stage()` for lines above
that stage's `FROM`, and call `.comment()` before the instruction it explains:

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
rationale reads top to bottom next to the step it explains; consecutive calls
share one slot, and a comment attached after the last layer trails the stage.
Text is normalized exactly like `header=`, and a line that would declare a
parser directive (`syntax=`, `escape=`, `check=`) is rejected, because a stage
comment can land on line 1 when `syntax=None`, `header=None`, and no global
`ARG` is declared. `from_stage()` never inherits the parent stage's comment, and
`with_stage(comment=...)` replaces the spec's own comment while `with_stage()`
keeps it.

Comments are presentation-only: adding, editing, or removing one leaves
`content_hash()`, `tag()`, and the build-context Dockerfile a backend builds
byte-identical, and they stay visible under `comments=False`, which suppresses
only the generated annotations. Two identical stages that differ only in
comments still deduplicate to one emitted stage, and the first emitted comment
wins.

### Build arguments, platform, pull, and pre-resolved digests

`build()` forwards build-invocation inputs that also shape the root identity:

```python
import asyncio
from containerspec import BuildKitBackend, ImageSpec

spec = (
    ImageSpec.from_registry("alpine:3.20", pin_digest=False)
    .arg("GREETING", "world")
    .run_commands('echo "hello $GREETING" > /etc/greeting')
)

built = asyncio.run(
    spec.build(
        "myapp",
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

- `build_args` reach the builder as `--build-arg` (or docker-py `buildargs`).
  Identity records a sorted `sha256:<hex>` fingerprint per value, never the raw
  value, so tags stay stable and image labels/sidecars contain no argument
  values. Build arguments are **not** a secret channel — Docker records them in
  image history and provenance — so use `SecretMount` with an external
  `--secret` for credentials. Non-empty build arguments are still scrubbed from
  command logs, build stderr, and `BuildError` diagnostics.
- `platform` is validated as lowercase `os/arch[/variant]`, forwarded to
  `--platform`-capable builders, and recorded in the `containerspec.build.start`
  log.
- `pull=True`/`False` governs `--pull` when a build runs (on cache misses),
  overriding the default policy of pulling only when the build still carries a
  tag-only external reference (scoped to `target_stage`'s reachable references
  when one is selected). `pull=None` keeps that policy.
  Because `pull` never changes the content hash, cache hits still return the
  existing artifact — use `pin_digest=True` (or `resolved_digests`) to
  invalidate caches when a moving base tag updates.
- `resolved_digests=` supplies pre-resolved manifests. On `build()` it may be
  combined with `client=`; the digests replace `get_registry_data()` while the
  client still serves cache lookup, inspection, and `DockerBackend`. It also
  pins daemonless `OciTarget` and `FirecrackerRootfsTarget` builds. Malformed
  entries fail before any daemon work; completeness is checked once the
  backend's rendering mode is known.

Runtime `DockerTarget(labels=...)` values are applied on export but never enter
the content hash, so a labels-only change reuses the cached image without
relabeling it. `extra_tags=(...)` adds local daemon aliases such as `latest` on
both fresh exports and cache hits without entering the content hash or changing
`BuiltImage.tag`. External Buildx caches (`BuildKitBackend(cache_from=...,
cache_to=...)`) likewise stay outside the content hash; exporting caches with
`cache_to` requires a `docker-container` or `remote` buildx driver rather than
the stock `docker` driver.

## Python requirements and indexes

`pip_install()` and `uv_pip_install()` pass each requirement to `pip`/`uv` as a
single exec-form argument, so PEP 508 requirements — specifiers, extras,
environment markers, local wheels and directories, and direct URL/VCS
references — need no shell quoting:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .copy("wheels/", "/app/wheels/")
    .copy("app/", "/app/")
    .workdir("/app")
    .pip_install(
        "/app/wheels/pkg-1.0-py3-none-any.whl[extra]",
        ".[dev]",
        'httpx; python_version >= "3.12"',
        index_url="https://pypi.internal/simple",
        extra_index_url=["https://mirror-a.internal/simple", "https://mirror-b.internal/simple"],
        find_links=["/app/wheels"],
        no_deps=True,
    )
)

print(spec.to_dockerfile())
```

Requirements are sorted within the layer so reordering arguments keeps the
content hash stable; `extra_index_url` and `find_links` keep the caller's order
and duplicates because uv resolves indexes by priority. Flags render after the
cache flag and before the requirements in a fixed order: `--index-url`,
`--extra-index-url`, `--find-links`, `--no-deps`, `--no-build-isolation`, then
`--prerelease=allow` (uv) or `--pre` (pip) when `pre=True`.

`index_url`, `extra_index_url`, and URL `find_links` entries must be absolute
`http`, `https`, or `file` URLs and reject embedded userinfo, query strings, and
fragments (blocking presigned tokens and SAS keys), with an error that never
repeats the value. Requirement URLs reject embedded userinfo (allowing
passwordless SSH usernames such as `git+ssh://git@host/repo`, which select the
remote account rather than a secret), while query strings and fragments (such as
`#sha256=` or `#subdirectory=`) pass through verbatim into the rendered
Dockerfile and `content_hash()` — callers must not put presigned wheel URLs with
secret query tokens directly in requirements.

## Node package-manager pins

`pnpm_install()` and `yarn_install()` bootstrap the package manager itself with
`npm install -g`, so an unpinned call installs whatever release is current when
the image is built. Pass `pnpm_version` or `yarn_version` to pin the
bootstrapped manager to an exact release:

```python
from containerspec import ImageSpec

spec = (
    ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
    .apt_install("curl", "ca-certificates")
    .nvm_install("22")
    .pnpm_install("typescript", pnpm_version="9.12.3")
    .yarn_install("prettier", yarn_version="1.22.22")
    .entrypoint([])
)

print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/root/.npm,sharing=locked ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]
# RUN --mount=type=cache,target=/root/.npm,sharing=locked ["npm", "install", "-g", "yarn@1.22.22"]
```

Only an exact SemVer 2.0.0 release is accepted. Dist-tags (`latest`), ranges
(`^9.12.0`), partial versions (`9.12`), leading zeros, and `v`/`=` prefixes are
rejected when the layer is constructed because they would float the build away
from the pin. `yarn_version` must be an exact Yarn Classic `1.x` SemVer release
because `yarn_install()` renders `yarn global add` (removed in Yarn 2+). The pin
participates in `layer_payload()` and `content_hash()`, so a different pin
rebuilds the layer, while omitting it selects the unpinned bootstrap.

## Lockfile-driven dependency layers

`uv_sync()`, `pnpm_setup()`, and `pnpm_install_lockfile()` install the
dependencies a project has already pinned in its lockfile. Every layer renders
exec-form `RUN` instructions, so an active `SHELL` cannot change the command.
The two install layers also keep the package manager's cache in a BuildKit cache
mount instead of an image layer, and `pnpm_install_lockfile()` mounts pnpm's
registry metadata cache beside the store; `pnpm_setup()` only installs the pnpm
CLI, and the `npm install -g` bootstrap it renders keeps npm's `_cacache` in the
same `$HOME/.npm` cache mount.

### Python: `uv_sync()`

Put `pyproject.toml` and `uv.lock` where the layer can read them, with
`copy()` or with host `BindMount`s, set the workdir to that directory, then call
`uv_sync()`. The layer never installs `uv`: take it from the base image,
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
    .entrypoint([])
)

print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked \
#     --mount=type=bind,source=pyproject.toml,target=/app/pyproject.toml \
#     --mount=type=bind,source=uv.lock,target=/app/uv.lock \
#     ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-dev", "--no-install-project"]
```

`locked` defaults to `--locked`, so a stale `uv.lock` fails the build;
`frozen=True` installs the lockfile as written and `locked=False` passes
`--no-locked --no-frozen` so uv can update it even when `UV_LOCKED` or
`UV_FROZEN` is set on the image. When BuildKit mounts the cache, `--cache-dir`
points directly at that mount so `UV_CACHE_DIR` or `XDG_CACHE_HOME` cannot
redirect uv into an image layer. `no_dev`, `no_install_project`,
`no_install_workspace`, `no_editable`, and `compile_bytecode` pass the matching
`uv sync` flag, while `group`, `only_group`, `no_group`, and `extra` accept a
name or a sequence and are validated, sorted, and deduplicated so equivalent
requests hash the same. uv's own conflicts (`locked=True` with `frozen`, `group`
with `only_group`, `extra` with `all_extras`, `package` with `all_packages`) are
rejected when the layer is built.

The bind mounts keep both manifests out of the final image while `uv sync` still
reads them, and their host bytes are hashed into the spec unless the spec sets
`hash_copies=False`. With hashing enabled, editing either file rebuilds the
layer; with hashing disabled, those edits do not independently bust identity.

A two-stage non-editable install caches the third-party dependencies and then
installs the local project once its source is copied in. Pass `no_cache=True` on
the second non-editable sync (`no_editable=True`) so uv cannot reinstall a stale
cached wheel for a local package whose manifest did not change:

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
    .entrypoint([])
)
# RUN ["uv", "sync", "--no-cache", "--locked", "--no-dev", "--no-editable"]
```

A uv workspace installs the root project by default, so name what to install:
`package="member-a"` (or a sequence of members) syncs for those members alone
(`--package`) and `all_packages=True` syncs every workspace package
(`--all-packages`). A virtual workspace root has no project of its own, so uv
installs every member by default; `package=` narrows that set and
`all_packages=True` states it explicitly:

```python
.workdir("/app")
.uv_sync(no_install_workspace=True, package="member-a")  # dependencies only
.copy("member-a/src", "/app/member-a/src")
.uv_sync(no_editable=True, no_cache=True, package="member-a")  # member wheel
```

Copy every member manifest the lockfile resolves before the first sync, and use
`no_install_workspace=True` there so only dependencies land in that layer.
`--no-cache` bypasses uv's persistent cache rather than forcing a reinstall: the
dependencies the first sync installed stay in `.venv`, only the project's build
steps run again, and those steps cannot reuse cached artifacts. Build-backend
setup is uncached too: unless uv bundles the backend (as it does `uv_build`),
each local-package build may need to download the backend again. Layer-level
`no_cache` changes the content hash and tag without bypassing Docker's layer
cache. It is unrelated to `build(no_cache=True)`, which rebuilds every Docker
layer and never changes the tag. A caller `CacheMount` on the active user's uv
cache directory (`$HOME/.cache/uv`) conflicts with `no_cache=True` and raises
`ValueError`, because `--no-cache` would leave the mount unused; other mounts
stay attached in caller order.

Use `active=True` to sync into an environment that `VIRTUAL_ENV` already names,
such as `add_python()`'s `/opt/venv`, instead of creating a project `.venv`:

```python
spec = (
    ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
    .add_python("3.12")
    .env({"UV_PYTHON_DOWNLOADS": "never"})
    .workdir("/app")
    .copy(("pyproject.toml", "uv.lock"), "/app/")
    .uv_sync(active=True, no_dev=True)
)
# RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked ["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked", "--no-dev", "--active"]
```

### Node: `pnpm_setup()` and `pnpm_install_lockfile()`

`pnpm_setup()` installs the pnpm CLI on its own (no global package needed), so a
later `pnpm_install_lockfile()` runs on an image that already provides Node and
npm. Pin the bootstrap to an exact SemVer release and let the lockfile decide
what gets installed:

```python
spec = (
    ImageSpec.from_registry("node:22-slim", pin_digest=False)
    .workdir("/app")
    .pnpm_setup(pnpm_version="9.12.3")
    .copy(("package.json", "pnpm-lock.yaml"), "/app/")
    .pnpm_install_lockfile(prod=True)
    .entrypoint([])
)

print(spec.to_dockerfile())
# RUN --mount=type=cache,target=/root/.npm,sharing=locked ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]
# ENV PNPM_HOME=/opt/pnpm
# ENV PATH=/opt/pnpm/bin:/opt/pnpm:$PATH
# COPY package.json pnpm-lock.yaml /app/
# RUN --mount=type=cache,target=/root/.local/share/pnpm/store,sharing=locked \
#     --mount=type=cache,target=/root/.cache/pnpm,sharing=locked \
#     ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/root/.local/share/pnpm/store", "--config.enable-global-virtual-store=false"]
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

The install always names its lockfile mode: `--frozen-lockfile`, or an explicit
`--no-frozen-lockfile` when `frozen_lockfile=False`, so an image that sets
`CI=true` cannot silently force a frozen install. `--prod`, `--offline`, and
`--ignore-scripts` are added when requested. By default, the pnpm store and
pnpm's registry metadata cache are mounted under the active user's home. The
store is named with `--store-dir` alongside `--config.enable-global-virtual-store=false`,
because `PNPM_HOME=/opt/pnpm` would otherwise move the store out of the mount
and into an image layer, fetched registry responses would otherwise land in a
layer, and a workspace `enableGlobalVirtualStore: true` setting on pnpm >= 11
would otherwise leave dangling `node_modules` symlinks into the unmounted cache.

The metadata cache follows pnpm's own precedence within static scope: an active
literal `ENV XDG_CACHE_HOME=/some/cache` declared in the spec or an ancestor
stage mounts `/some/cache/pnpm`, and without one the mount is
`$HOME/.cache/pnpm`. `PNPM_HOME` never moves it, because it only affects the
store and global package directories. An empty `ENV XDG_CACHE_HOME` falls back
to the home cache as pnpm does, while an expanded value such as `$CACHE_DIR` or
one that is not a plain absolute path (relative, containing `..`, whitespace, or
a comma) omits the metadata mount instead of guessing: the real cache may live
somewhere this static render cannot see, and a wrong mount would silently move
it back into the image layer. A base-image `ENV XDG_CACHE_HOME`, as well as a
pnpm `cacheDir` set in `.npmrc` or `PNPM_CONFIG_CACHE_DIR` resolved at runtime,
stays outside this static scope, so pass `mounts=[CacheMount(...)]` or declare
`.env({"XDG_CACHE_HOME": ...})` in the spec when your build uses one. A caller
`CacheMount`, absolute `BindMount`, or `SecretMount` already occupying either
directory replaces the derived mount, so no target is rendered twice.

Pass `store_dir=` to share one store across layers, for example an install
followed by a command layer naming the same `--store-dir`. The path is
canonicalized, becomes both the cache mount target and the `--store-dir`
argument, and needs no statically known home, so it also works after
`create_home=False` or a numeric `switch_user("1000:1000")`:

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
# RUN --mount=type=cache,target=/pnpm/store,sharing=locked,uid=1000,gid=1000 \
#     --mount=type=cache,target=/home/node/.cache/pnpm,sharing=locked,uid=1000,gid=1000 \
#     ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/pnpm/store", "--config.enable-global-virtual-store=false"]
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

Reuse the account an official Node image already ships with, and install pnpm
as that user:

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
# RUN --mount=type=cache,target=/home/node/.npm,sharing=locked,uid=1000,gid=1000 ["npm", "install", "-g", "--no-fund", "--no-audit", "--prefix", "/home/node/.local", "pnpm@9.12.3"]
# ENV PNPM_HOME=/home/node/.local/share/pnpm
# ENV PATH=/home/node/.local/share/pnpm/bin:/home/node/.local/share/pnpm:/home/node/.local/bin:$PATH
# RUN ["mkdir", "-p", "/home/node/.local/share/pnpm", "/home/node/.cache"]
# RUN --mount=type=cache,target=/home/node/.local/share/pnpm/store,sharing=locked,uid=1000,gid=1000 --mount=type=cache,target=/home/node/.cache/pnpm,sharing=locked,uid=1000,gid=1000 ... \
#     ["pnpm", "install", "--frozen-lockfile", "--prod", "--store-dir", "/home/node/.local/share/pnpm/store", "--config.enable-global-virtual-store=false"]
```

A non-root `pnpm_setup()` installs under `{home}/.local` with an explicit
`--prefix`, so it works on `node:*-slim` after `user()` without `nvm_install()`,
and its `npm install -g` bootstrap mounts `{home}/.npm` so npm's `_cacache`
stays out of the image layer. The `mkdir -p` guard creates the directories that
hold the cache mounts before they are mounted, because BuildKit would otherwise
create those parents as root and leave them unwritable for the active user. Both
parents share one `mkdir -p`, in store-then-metadata order, and a parent is only
created when it lies strictly inside the active user's home. An
account without a statically known home can still share a store by passing
`store_dir="/pnpm/store"`, which keeps the BuildKit cache mount when BuildKit is
enabled and the user's numeric identity is known, while keeping only
`--store-dir` in portable mode or under an unknown named user (where the caller
must prepare a writable store location first).

### Without a cache mount

With `buildkit=False`, or with a non-root user whose home is not statically known
(an unknown numeric user, or `create_home=False` without an opt-in), neither
layer can derive a home cache target: `uv_sync()` passes `--no-cache` and
`pnpm_install_lockfile()` leaves pnpm's own store default in place unless an
explicit `store_dir=` is passed. With BuildKit enabled, that keeps the cache
mount when a numeric owner is known, even without a known home, and it always
keeps the `--store-dir` argument. A literal `ENV XDG_CACHE_HOME` names pnpm's
metadata cache independently of the home, so that mount is still rendered when
the owner is known. `uv_sync(no_cache=True)` passes the same `--no-cache` and
omits the derived mount even when BuildKit and a known home could provide one.
Bind and secret mounts fail closed in portable mode, as they do for
`run_commands()`. When caching is enabled, a caller `CacheMount` on either
derived directory replaces that mount so its `id`, `sharing`, and ownership win
without a duplicated target.

## Caching

`build()` computes the content hash (including the backend's `supports_buildkit`
setting) and skips the build when a locally cached artifact already exists.
`RegistryTarget` never uses this local cache and always pushes fresh. For
`DockerTarget` the decision follows `tag` and `attach_spec_label`:

| `tag` | `attach_spec_label` | Primary reference | Local cache |
|-------|---------------------|-------------------|-------------|
| `None` | `True` | `{name}:sha-{hash[:16]}` | Hit only when the image carries this build's own `SPEC_LABEL` |
| `None` | `False` | `{name}:sha-{hash[:16]}` | Hit when the image does not carry that self `SPEC_LABEL`, including an inherited parent `SPEC_LABEL` |
| explicit | `True` | `{name}:{tag}` | Never consulted; every build exports fresh |
| explicit | `False` | `{name}:{tag}` | Never consulted; every build exports fresh |

Switching `attach_spec_label` in either direction therefore rebuilds once rather
than reusing an image with the wrong label state. `extra_tags=(...)` adds local
aliases such as `latest` or `dev` beside the primary tag on both a fresh export
and a cache hit, which keeps the primary reference content-addressed while the
mutable alias follows it:

```python
import asyncio
from containerspec import DockerTarget, ImageSpec

spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("true")
target = DockerTarget("myapp", tag=None, extra_tags=("latest", "dev"))

first = asyncio.run(spec.build(target))  # exports myapp:sha-..., myapp:latest, myapp:dev
second = asyncio.run(spec.build(target))  # cache hit, aliases already correct, no rebuild
```

An alias that spells the resolved primary tag is skipped, aliases already
pointing at the image cost no tag request, and a failed alias tag fails the
build instead of returning a partly tagged image. A Docker image export needs
`BuildKitBackend` or `DockerBackend`: `BuildahBackend` does not support
`output_type="docker"`.

For `FirecrackerRootfsTarget` and `OciTarget` the cache is a sidecar file
(`{artifact}.containerspec.json`) recording the hash and
verifies artifact integrity — performing a full SHA-256 verification read of the
artifact on cache hits, checking that the artifact file exists with non-zero
size, and failing closed (rebuilding) if `artifact_size`, `artifact_sha256`, or
required target parameters (`size_mb`, `converter`, and `converter_image` for
`oci2rootfs`) are missing or mismatched. Cache-hit verification logs
`containerspec.cache.verify_start` and `containerspec.cache.verify_complete` at
`DEBUG`, and emits a `containerspec.cache.verify_slow` `WARNING` (with
`artifact`, `hash`, `size`, and `elapsed_seconds`) when the verification read
takes 5 seconds or longer. File targets also maintain a persistent sibling
lockfile `.{artifact}.containerspec.lock` alongside
`{artifact}.containerspec.json` to serialize cross-process publication via POSIX
`fcntl.flock` (POSIX-only); do not delete it during active builds, and ignore
`.*.containerspec.lock` / `*.containerspec.lock` in `.gitignore` and build
contexts.

```python
# First call builds; second call with the same spec is a cache hit and skips.
built1 = asyncio.run(spec.build("myapp"))
built2 = asyncio.run(spec.build("myapp"))
assert built2.tag == built1.tag
```

`no_cache=True` and `no_cache_filter=(...)` bypass this lookup and always export
(`cached=False`) without changing the tag; see [Stage targeting and cache
bypass](#stage-targeting-and-cache-bypass).

## Error handling

Invalid caller input raises `SpecValidationError` (a `ValueError` subclass),
while wrong container shapes raise `TypeError`. When upgrading from `0.8.0` or
earlier, note that `copy(ignore=...)` and `BindMount(ignore=...)` now raise
`TypeError` (previously `SpecValidationError`/`ValueError` for bare strings)
when given a bare string, `bytes`, `bytearray`, `memoryview`, or any
non-sequence container; update `except ValueError` handlers around dynamic
`ignore` inputs accordingly.

`ImageSpec.build()` wraps build and export failures in `BuildError`, including a
concise failure reason in the exception message alongside `.dockerfile_path`
(the saved failed Dockerfile path when written) while keeping the underlying
exception chained on `__cause__`:

- **Subprocess failures** (`docker buildx`, `buildah`, `mke2fs`, `tar`,
  `oci2rootfs`) populate `.cmd` (redacted), `.stderr`, and `.returncode`.
- **`DockerBackend` (`docker-py`) failures** format `docker.errors.BuildError.build_log`
  into `.stderr` (falling back to the failure message if empty) and
  `errorDetail.code` into `.returncode` (`.cmd` is `None`).
- **Non-subprocess failures** (such as artifact finalization `TimeoutError` or
  other runtime errors) include `<Type>: <message>` in the outer `BuildError`
  message with `.cmd`, `.stderr`, and `.returncode` set to `None` and the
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
    print(e)  # Build failed for myapp:sha-<hash>: buildx failed with
    # exit code 1. Failed Dockerfile saved to
    # /tmp/containerspec-failed-<hash>-<random>.Dockerfile
    print(e.dockerfile_path)  # saved failed Dockerfile path (or None if not written)
    print(e.cmd)  # redacted command list, e.g. ["docker", "buildx", ...]
    print(e.returncode)  # subprocess / errorDetail code (or None)
    print(e.stderr)  # captured stderr or docker-py build_log (or None)
    # e.__cause__ retains the original backend or target exception
```

The saved Dockerfile lets you inspect the exact generated instructions. When no
local `copy()` or host `BindMount` sources were staged, you can reproduce the build
directly:

```bash
docker buildx build -f /tmp/containerspec-failed-<hash>-<random>.Dockerfile .
```

When local sources were staged, the isolated temporary build context is cleaned up
on exit, so the saved Dockerfile is for inspecting instructions rather than running
directly without recreating the build context.

`MissingToolError` propagates raw (unwrapped) when `mke2fs` or `buildah` is
required but not on `PATH`. Pre-build client setup, cache probes, and registry
digest resolution errors (such as `docker.errors.APIError` or connection
errors) also propagate raw from the Docker client rather than being wrapped in
`BuildError`.

Cancelling an in-flight `build()` task terminates and reaps active subprocesses
and `oci2rootfs` containers, shields teardown and artifact finalization against
repeat cancellation, and defers removing a leased `docker-py` staged context
until the worker thread exits. Artifact finalization for
`FirecrackerRootfsTarget` and `OciTarget` waits up to 60 seconds
(`ARTIFACT_FINALIZATION_TIMEOUT_SECONDS`); if it exceeds that bound, `build()`
logs `containerspec.export.finalization_slow` (with `operation`, `path`,
`export_dir`, and `elapsed_seconds`), raises `CancelledError` or wraps
`TimeoutError` in `BuildError`, and tracks the abandoned worker (logging
`containerspec.export.finalization_failed` on background error). The
`.containerspec-export-*` staging directory is retained while the abandoned
worker runs and removed automatically once it finishes in a live process; late
publication by that worker can turn a subsequent identical build into a valid
cache hit. If the process is hard-killed (`SIGKILL` or host crash), leftover
`containerspec-context-*` (system temp dir) or `.containerspec-export-*` (next
to the target artifact) directories can be removed safely after process exit or
worker completion.

!!! warning "Do not put secrets in `.env()`, `.label()`, or build layers"
    Docker image layers and saved debug Dockerfiles store values in plain text.
    (`containerspec.image_spec` label payloads are redacted in INFO logs and
    `BuildError` text, but remain baked into the built image.) Never pass
    secrets or credentials through `.env()`, `.label()`, or other build layers.

    Captured backend output is still scrubbed: rendered `ENV`/`ARG`
    assignments are always redacted, and a bare echoed value is redacted when
    its variable name contains a credential marker (`secret`, `token`, `key`,
    `pass`, `pwd`, `cred`, `auth`, `private`, `cert`, `dsn`, `cookie`, matched
    ASCII case-insensitively) and has length >= 4, or when any `ENV`/`ARG` value
    is 16+ characters. For `.label()`, only keys matching a credential marker
    (excluding `org.opencontainers.image.authors`) are redacted so OCI metadata
    such as version tags, git SHAs, URLs, and author strings remain readable.
    Because matching is by substring, a name such as `TOKENIZER_PARALLELISM` is
    treated as a credential too.

## `build()` is async

`ImageSpec.build()` is a coroutine — `await` it from an async context or wrap
with `asyncio.run()`. Concurrent builds with different specs do not collide
because each gets its own hash-derived tag.

```python
import asyncio
from containerspec import ImageSpec

spec_a = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("httpx")
spec_b = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).pip_install("requests")


async def main() -> None:
    a, b = await asyncio.gather(spec_a.build("myapp"), spec_b.build("myapp"))
    assert a.tag != b.tag


asyncio.run(main())
```

## Developing containerspec

Local development is standardized on [mise](https://mise.jdx.dev/) with Python
3.14. Run `mise trust` once per checkout, then `mise run install` — before
`mise run check`, because `UV_NO_SYNC = "1"` means `uv run` never syncs
implicitly. See
[CONTRIBUTING](https://github.com/AZX-PBC-OSS/containerspec/blob/main/CONTRIBUTING.md)
for the full workflow.

## Upgrading from 0.8.x to 0.9.0

`0.9.0` changes how `pnpm_install_lockfile()` mounts pnpm's caches (see also
[Upgrading from 0.8.x to 0.9.0](https://github.com/AZX-PBC-OSS/containerspec#upgrading-from-08x-to-090)
in the README):

- **pnpm metadata cache mount and hash recalculation:** when BuildKit can
  reserve a cache mount for pnpm's registry metadata cache, the layer now mounts
  `$XDG_CACHE_HOME/pnpm` (from an active literal `ENV XDG_CACHE_HOME` declared
  in the spec or an ancestor stage) or `$HOME/.cache/pnpm` beside the store.
  Registry metadata fetched during the install then stays out of the image layer
  and is reused across builds. A non-root install also merges the store and
  metadata parent directories into one deduplicated `mkdir -p`, in
  store-then-metadata order. Because `render_sha256` hashes the canonical
  rendered output, specs with a mounted `pnpm_install_lockfile()` layer
  recalculate their `:sha-...` image tags and rebuild once. `buildkit=False`
  output and hashes, as well as cases that still render no pnpm cache mount (an
  unknown non-root user whose mounts cannot be owned, or a `create_home=False`
  account without `store_dir=` or `XDG_CACHE_HOME`), are unchanged. An empty
  `ENV XDG_CACHE_HOME` falls back to the home cache as pnpm does, and an
  expanded or otherwise unsafe value omits the metadata mount rather than
  guessing. A caller bind or secret mount on the store target now suppresses the
  derived store cache while keeping `--store-dir` and the global-virtual-store
  safeguard, avoiding a duplicate mount target.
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
  `:sha-...` image tags and rebuild once. `npm_install()` and `yarn_install()`
  output and hashes are unchanged.
- **`pnpm_setup(package_json=...)` derives the release in the build:** the new
  keyword-only argument reads the `packageManager` field of a `package.json` the
  image already carries instead of repeating the version in the spec, and it is
  mutually exclusive with `pnpm_version=`. Explicit `pnpm_version` pins remain
  supported; the quiet-bootstrap recalculation above still applies. A
  `packageManager` value may carry Corepack's `+sha256.<64 hex>` or
  `+sha512.<128 hex>` suffix: the suffix is syntax-checked and stripped, and npm
  enforces the packument's own SRI integrity when it installs that release. Any
  other value, such as a range, a dist-tag, another manager, a URL, arbitrary
  build metadata, or a malformed digest, fails the build with a message naming
  the manifest rather than installing a floating version.

## Upgrading from 0.7.x to 0.8.0

If you are upgrading from `0.7.x`, the `npm install -g` bootstrap rendered by
`pnpm_setup()`, `pnpm_install()`, and `yarn_install()` now mounts BuildKit's
npm cache (see also
[Upgrading from 0.7.x to 0.8.0](https://github.com/AZX-PBC-OSS/containerspec#upgrading-from-07x-to-080)
in the README):

- **BuildKit hash and tag recalculation:** when BuildKit is enabled and the
  active user's home and numeric ownership are statically known, the bootstrap
  `RUN` gains
  `--mount=type=cache,target=<home>/.npm,sharing=locked[,uid=...,gid=...]`.
  Because `render_sha256` hashes the canonical rendered output, specs using
  `pnpm_setup()`, `pnpm_install()`, or `yarn_install()` recalculate their
  `:sha-...` image tags and rebuild once, keeping npm's `_cacache` out of the
  image layer by default (matching `npm_install()`) and letting later JS
  bootstraps reuse the cache.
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

If you are upgrading from `0.6.x`, note these intentional mount-hygiene changes (see also
[Upgrading from 0.6.x to 0.7.0](https://github.com/AZX-PBC-OSS/containerspec#upgrading-from-06x-to-070)
in the README):

- **Mounted `RUN` content-hash and tag recalculation:** `run_commands(..., mounts=...)`
  and `run_script(..., mounts=...)` now annotate configured mounts (`mounts=[...]`)
  in their generated layer comments. Because `render_sha256` hashes the canonical
  rendered output, pre-existing `0.6.x` specs using `CacheMount` or `SecretMount`
  recalculate their `:sha-...` tags and trigger a one-time rebuild; unmounted
  `run_commands()` and `run_script()` layers keep identical hashes.
- **Raw `--mount` flags rejected in `run_commands()`:** Leading `--mount` and
  `--mount=...` tokens in `run_commands()` now raise `SpecValidationError`
  (`ValueError`). Migrate raw mount flags to typed
  `mounts=[CacheMount(...), SecretMount(...), BindMount(...)]`.

## Upgrading from 0.1.x to 0.2.0

If you are upgrading from `0.1.x`, note these intentional changes (see also
[Upgrading from 0.1.x to 0.2.0](https://github.com/AZX-PBC-OSS/containerspec#upgrading-from-01x-to-020)
in the README):

- **Content-hash / tag recalculation:** Canonical payloads now include
  `render_sha256`, so existing `:sha-...` tags recalculate and trigger a
  one-time rebuild.
- **File-target sidecar integrity:** Pre-`0.2.0` `{artifact}.containerspec.json`
  sidecars lacking artifact size/SHA-256 metadata are treated as cache misses
  and rebuilt once to record verified checksums.
- **Persistent publication lockfile:** File targets (`OciTarget`,
  `FirecrackerRootfsTarget`) create a persistent sibling lockfile
  `.{artifact}.containerspec.lock`; add `*.containerspec.lock` to `.gitignore`
  if exporting into a repository.
- **Stricter `.user()` conflict checks:** `.user()` now fails on conflicting
  existing uid/gid/name/home (for example Ubuntu 24.04's `ubuntu` user at
  `1000:1000`). Use `.switch_user("1000:1000")` for an existing account, pick a
  non-conflicting uid/gid, or pass `alpine=True` / `from_registry(..., distro=...)`
  when explicit distro selection is needed.
- **Unified build errors:** Failed builds raise `BuildError` (a `RuntimeError`
  subclass) across backends rather than backend-specific exceptions.
- **Reserved `containerspec*` label prefix:** `.label()` and
  `DockerTarget(labels=...)` reserve every key starting with `containerspec`
  (case-insensitively), not only `containerspec.*`. Rename custom keys using
  that prefix to your own namespace (for example,
  `containerspec-example.version` → `com.example.version`).
- **Custom `BuildTarget` and `BuildBackend` protocols:** `BuildTarget.export()`
  and `BuildBackend.solve_and_export()` gained optional keyword-only
  `build_args` and `platform` parameters. Default builds omit both at runtime so
  existing custom implementations keep working without changes; add the optional
  parameters when targeting strict static type checking or supporting
  `build_args`/`platform`.
