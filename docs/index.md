# containerspec

Fluent, content-hashed image builder for Docker, registries, Firecracker, and OCI.

ContainerSpec gives you a fluent, immutable `ImageSpec` API that mirrors Modal's
Image builder but targets any Docker daemon, BuildKit instance, or Buildah
(daemonless) for producing Docker images, Firecracker rootfs ext4 images, and
OCI tarballs, or for pushing an image straight to an OCI registry. Every method
returns a new frozen spec, and the spec is content-hashed so cached targets can
reuse the same configuration without rebuilding from scratch.

## Features

- **Fluent, immutable `ImageSpec`** — every method returns a new frozen spec.
- **Four output targets** — Docker image, OCI registry push, Firecracker rootfs
  ext4, and OCI tarball.
- **Three build backends** — `docker buildx` (BuildKit), `buildah` (daemonless),
  docker-py (fallback).
- **Multi-stage builds** — `with_stage()`, `from_stage()`, and
  `copy_from_stage()` compose build stages into a runtime image (with
  `copy_from_image()` for external registry images); stage changes bust the
  runtime cache. Both copy methods take `expand=True` to allow strict `$NAME` /
  `${NAME}` build-time variables in `src` while `dest` and the image reference
  stay literal; declare each variable in the stage with `arg()` (omitting it
  keeps `--build-arg` out of stage scope), because BuildKit substitutes an empty
  string for an unset variable and collapses adjacent separators (a mid-path
  reference like `/app/$APP/dist` -> `/app/dist` can fail when that path is
  missing, whereas a trailing reference like `/out/$APP` -> `/out/` widens the
  copy to the entire parent directory). `build(..., target_stage=...)` builds a single named stage
  instead (matched case-insensitively; its tag hashes the selected stage and its
  transitive upstream stages with any suppressed inner `stage_name` removed plus
  the file-global `ARG` prelude, matching a standalone build for the standard
  `stage_name=None` `.with_stage(...)` idiom when the file declares no global
  `ARG`, `BuiltImage.uid`/`hf_home` come from that stage, and
  only that stage's reachable subgraph is staged and rendered).
  `global_arg()` declares a file-global `ARG` prelude rendered once before the
  first `FROM` and shared by every stage; an explicit in-stage `.arg("NAME")`
  remains the declaration that brings the value into a stage's scope.
- **Multi-target Dockerfiles** via `DockerfileSpec.from_stages(api, worker)`,
  which composes sibling targets that share upstream stages into one
  deterministic, digest-pinned Dockerfile, with eager union-graph validation and
  one `resolve_digests()` pass over the whole file. `global_args=` adds
  file-global `ARG` defaults, and construction binds the merged prelude to every
  target handle so `df.stage("api").spec.build()` renders the same prelude. Builds
  stay on `ImageSpec`, so each target keeps its emitted stage's cache identity
  plus the shared `ARG` prelude, and the committed Dockerfile can be refreshed
  by Dependabot.
- **Portable Dockerfile rendering** — `to_dockerfile()` emits BuildKit syntax,
  cache mounts, and bind mount flags by default; pass `buildkit=False` to omit
  `# syntax=docker/dockerfile:1.7` and `--mount=type=cache` flags and switch
  `add_python()` to a SHA-256-verified tarball download (avoiding implicit
  BuildKit directives and implicit external-image `COPY --from`). A spec with a
  `BindMount` fails closed under `buildkit=False`, because dropping the mount
  would change what the command reads. Air-gapped builds can instead keep BuildKit
  and drop or replace the parser directive via `syntax=None` or
  `syntax="docker/dockerfile:1.10"`, and the same `syntax` value is part of
  `content_hash()`/`tag()`/`build()` identity in BuildKit mode (portable hashes
  stay syntax-neutral). Explicit
  `copy_from_image()` layers still emit `COPY --from=<image>` (supported by
  BuildKit and classic Docker / `DockerBackend`, but rejected by remote builders
  that disallow external-image `COPY --from`).
- **Dockerfile instructions and script RUNs** — `stopsignal()`, `shell()`, and
  `run_script()` render `STOPSIGNAL`, `SHELL`, and multiline `RUN` heredocs (or
  one shell argument when `buildkit=False`). A script body stays verbatim, so
  indentation, blank lines, comments, and a leading `#!` are preserved;
  `run_script()` accepts an explicit stdin interpreter and the same typed mounts
  as `run_commands()`, and a custom `SHELL` never breaks the built-in POSIX
  layers (`add_python()`, `chown()`, `user()`).
- **Presentation controls** — `to_dockerfile(header=..., comments=False)` prepends
  a validated documentary header and/or suppresses the generated per-layer
  `# ...` annotations, leaving `# syntax=`, the header, and `#`/`#!` lines inside
  a script body intact. Stage comments from `from_registry(comment=...)`,
  `from_stage(comment=...)`, or `with_stage(comment=...)` render above their
  `FROM`, and `ImageSpec.comment()` attaches rationale above the instruction it
  precedes; both stay visible under `comments=False`. Every option is
  presentation-only and never changes `content_hash()`, `tag()`, or `build()`,
  leaves the canonical payload unchanged, and keeps stage and instruction comments
  out of the build-context Dockerfile a backend builds. Identical stages differing
  only in comments deduplicate to one emitted stage, with the first emitted comment
  winning.
- **Build parity and invocation controls** — `build(build_args=..., platform=...,
  syntax=..., resolved_digests=..., pull=..., target_stage=..., no_cache=...,
  no_cache_filter=...)` forwards build arguments, platform, and stage selection
  to every built-in backend, honours pre-resolved digests (including daemonless
  targets and alongside a Docker client), and overrides the pull policy.
  `no_cache` rebuilds every layer and `no_cache_filter` ignores cached layers
  for the named stages while preserving unlisted upstream caches; both bypass
  ContainerSpec's target cache, return `cached=False`, and leave the tag
  unchanged. Every filtered stage must be reachable from `target_stage`, so an
  unreachable or misspelled stage fails closed before any daemon, registry, or
  staging work. They are build-wide controls: a layer-level
  `uv_sync(no_cache=True)` is unrelated, bypassing only uv's package cache for
  that one sync and entering the content hash like any other layer option.
  BuildKit supports all three; `BuildahBackend` and
  `DockerBackend` support `target_stage`/`no_cache` and reject a non-empty
  `no_cache_filter` with `SpecValidationError`. Build-argument values enter
  identity as SHA-256 fingerprints only, so raw values never land in labels or
  sidecars; they are not a secret channel — use `SecretMount` with an external
  `--secret` for credentials.
- **Runtime-only image labels, local aliases, and external caches**:
  `DockerTarget(labels=..., extra_tags=...)` and
  `RegistryTarget(labels=..., extra_tags=...)` attach non-hashing labels such
  as CI metadata; `DockerTarget.extra_tags` adds local daemon aliases such as
  `latest` on both fresh exports and cache hits while `BuiltImage.tag` stays the
  content-hashed (or explicit) primary reference, and `RegistryTarget.extra_tags`
  publishes further registry tags from the same Buildx export, all resolving to
  the manifest or image index `PushedImage` reports. An explicit `DockerTarget`
  tag bypasses the local cache;
  with `tag=None` the cache honours the image's own `containerspec.image_spec`
  label against `attach_spec_label`, so switching that option rebuilds once
  instead of reusing an image with the wrong label state. A Docker image export
  needs `BuildKitBackend` or `DockerBackend`, because `BuildahBackend` does not
  support `output_type="docker"`.
  `BuildKitBackend(cache_from=..., cache_to=...)` wires external Buildx caches
  (exporting with `cache_to` requires a `docker-container` or `remote` buildx
  driver rather than the stock `docker` driver);
  every result reports `cached` so callers can tell a fresh export from a cache
  hit.
- **Direct registry push with verified digests** — `RegistryTarget` pushes the
  image to an OCI registry without loading it into the local daemon and returns
  a `PushedImage` whose `digest` Buildx reported for the push, whose
  `digest_ref` pins it as `{name}@{digest}`, and whose `media_type` reports the
  manifest media type the builder published (or `None` when it reported none).
  A present but malformed descriptor or media type fails the build instead of
  being treated as `None`. Pushes accept an explicit `tag`
  (default `sha-{hash[:16]}`), further `extra_tags` published beside it in the
  same export, `oci_mediatypes` (including a forced single
  Docker v2 manifest, which fails with `BuildError` when the completed push
  still reports an image index), and `attach_spec_label`;
  `BuildKitBackend(provenance=...,
  sbom=...)` controls the Buildx attestation flags: enabling `provenance` or
  `sbom` (`True` or an attribute string) is supported only for `RegistryTarget`
  and `OciTarget` (rejected on `DockerTarget` and `FirecrackerRootfsTarget`)
  and bypasses local target caching without changing `tag()`, while `False`
  disables BuildKit defaults without bypassing local target caching.
  Registry pushes are Buildx-only: auto-detection never falls back to Buildah or
  the classic Docker builder.
- **Content-hashed `copy()`** — local files are hashed automatically; CI
  pipelines can pass pre-computed `content_hash=` values to skip construction-time
  hashing, or set `hash_copies=False` on `ImageSpec(...)`,
  `from_registry(...)`, or `from_stage(...)` to skip it for every auto-hashed
  `copy()` and host `BindMount(source=...)` at once. Disk-free construction never
  reads the host filesystem while constructing, rendering, hashing, or tagging,
  and a disk-free spec is byte-identical to spelling `content_hash=""` on every
  layer. Source edits do not change that identity, so a warm cache hit can return
  the earlier artifact; cache-miss builds still require local sources.
  Ordered `.dockerignore` rules with
  `!` re-inclusion are supported through `load_dockerignore()`, which also rebases
  a repository-root file onto a subdirectory copy with `subdir=`; hashing and
  build-context staging select exactly the same entries.
- **Monorepo-friendly copies** — `context_dir=` resolves `copy()` sources
  against an explicit host root (inherited by `from_stage()`, overridable per
  call), so a service directory is copied without `os.chdir()` while hashes,
  staged names, and Dockerfiles stay independent of where the checkout lives.
  `copy(parents=True)` renders BuildKit's `COPY --parents` so same-named files
  under different workspace directories keep their relative paths instead of
  colliding, and, with hashing enabled, expands a glob source such as
  `packages/*/pyproject.toml` into the
  deterministic sorted list of files it matches at construction time (literal
  names stay literal; cache-miss builds revalidate the match set before staging
  and fail closed when it changes after construction, while warm cache hits
  return the cached artifact for the construction-time hash without disk I/O),
  promotes an omitted `syntax=` to
  `docker/dockerfile:1.20`, and fails closed under `buildkit=False` and
  `BuildahBackend`.
- **Dependabot-maintained digest pins** — `load_dockerfile_pins(path)` and
  `parse_dockerfile_pins(text)` read `@sha256:` pins out of `FROM`,
  `COPY --from=`, and `RUN --mount=...,from=` instructions into the
  `resolved_digests` mapping that `build()`, `to_dockerfile()`,
  `content_hash()`, and `tag()` already accept, with no registry I/O and no new
  dependency. The reader follows Docker's lexical rules, including parser
  directives, line continuations, and BuildKit heredocs, and fails closed on
  conflicting pins. Keys are the exact image reference spelled before the `@`,
  so a digest never moves onto another tag: a minor-floating digest-pinned tag
  keeps its key when Dependabot refreshes the digest, and
  `match_dockerfile_pin()` selects the refreshed key when a policy pins exact
  patch tags. Pass `strict=True` to either loader to fail closed on any
  unpinned `FROM`, `COPY --from=`, or `RUN --mount=type=bind|cache,from=`
  reference instead of skipping it; `scratch` and stages defined strictly
  earlier in the file stay exempt (by name, or by numeric index on
  `COPY --from` only). Empty mount sources and non-source mount types need no
  image pin. Named `--build-context` and `$ARG` references fail closed because
  they depend on build-time caller inputs the file alone cannot resolve;
  `ONBUILD` instructions are ignored by contract, so `strict=True` does not
  validate references nested inside `ONBUILD` triggers deferred to child
  builds. Current Dependabot updates `FROM` pins natively (with
  `COPY --from` tracked upstream and `RUN --mount` unsupported), so give a tool
  image a named stage when Dependabot should keep it fresh.
- **BuildKit cache sharing with raw Buildx builds** — with `context_dir=` set,
  conflict-free sources are staged at their repository-relative paths inside the
  isolated temporary build context, so `build()` emits the same `COPY` and bind
  `source=` selectors as `docker buildx build -f <to_dockerfile()> <repo>` and
  the two can share an external `type=local,mode=max` layer cache in either
  direction. Matching `.dockerignore` selection
  (`copy(ignore=load_dockerignore(...))`), `syntax=`, `platform=`, and
  `build_args=` are still required for LLB parity.
- **All package managers** — apt, apk, dnf, pacman, AUR (`yay`), zypper, brew,
  pip, uv pip, plus language toolchains: nvm/npm/pnpm/yarn (Node),
  rustup/cargo (Rust), gem (Ruby), go (Go), and uvx (Python tools).
  Lockfile-driven dependency layers install what the project already pins:
  `uv_sync()` from `pyproject.toml` + `uv.lock` (including `active=True` into
  `add_python()`'s `/opt/venv`, and `package=` / `all_packages=True` to name the
  workspace members a sync installs), and `pnpm_setup()` +
  `pnpm_install_lockfile()` from `package.json` + `pnpm-lock.yaml`. The two
  install layers keep the package-manager cache in a BuildKit cache mount by
  default (naming `--cache-dir` / `--store-dir` explicitly so environment
  overrides cannot redirect it into an image layer), and
  `pnpm_install_lockfile()` mounts pnpm's registry metadata cache beside the
  store (`$XDG_CACHE_HOME/pnpm` from an active literal `ENV XDG_CACHE_HOME`
  declared in the spec or an ancestor stage, else `$HOME/.cache/pnpm`;
  base-image environment variables and runtime pnpm config stay outside static
  scope) so cold metadata lookups stay out of the image layer too;
  `uv_sync(no_cache=True)`
  opts out on a non-editable sync that installs a local project after its
  source changed, bypassing uv's persistent cache with `--no-cache` so a stale
  cached wheel cannot be reused, and `pnpm_install_lockfile(store_dir=...)`
  names one store that later `pnpm --store-dir=...` layers share.
  They name their lockfile mode explicitly (including negative flags
  when editable), and accept the same typed `mounts=` as `run_commands()` so
  host lockfiles can be bind-mounted instead of copied into the image;
  `pnpm_setup()` installs the pnpm CLI alone, as root or as the active non-root
  user, either pinned with `pnpm_version=` or derived in the build from the
  `packageManager` field of a `package.json` the image carries
  (`package_json=`), and its bootstrap always passes `--no-fund --no-audit`.
  Every JS installer's `npm install -g` bootstrap
  (`npm_install()`, `pnpm_setup()`, `pnpm_install()`, `yarn_install()`) mounts
  `$HOME/.npm` as a cache whenever BuildKit can safely derive the active user's
  home and numeric ownership, so npm's `_cacache` stays out of the image layer.
- **Context-aware rendering** — cache mounts follow the active `USER`, including
  a custom `user(home=...)` service directory; `chown` gets a `USER root`
  sandwich under non-root users.
- **`COPY --chmod` and typed `RUN` mounts** — `copy()`, `copy_from_stage()`, and
  `copy_from_image()` take a validated `chmod=` (three or four octal digits,
  canonicalized to four), and `run_commands(mounts=[...])` attaches typed
  BuildKit `CacheMount`/`SecretMount` flags that inherit the active user's
  ownership plus `BindMount` flags that expose host build-context files, an
  earlier stage, or an external image to one `RUN` without copying them into the
  image. Host binds are hashed unless the spec sets `hash_copies=False`,
  staged, and read-only unless `rw=True`; a raw
  `--mount=...` flag in the leading `RUN` option region is rejected so those
  checks cannot be skipped, and a mounted layer names its mounts in the
  generated layer comment so a rendered Dockerfile stays auditable.
  Secrets stay out of the spec: the caller passes them with
  `docker buildx build --secret id=...,src=...` (or `buildah build --secret`).
- **Hardened non-root accounts** — `user(..., create_home=..., home=..., shell=...)`
  renders idempotent Shadow/BusyBox account creation for no-home service users
  and login shells such as `/usr/sbin/nologin`; `create_home=False` accounts omit
  optional home cache mounts (pass an explicit `store_dir=` to
  `pnpm_install_lockfile()` to share a store anyway), and installers that render
  the home path fail fast.
- **Content-hash caching** — same spec, same hash, no rebuild for local targets.
  Daemon and file targets cache on the spec's content hash; registry pushes
  always export fresh. Hashes match across targets whenever
  `pin_digest` / `client` digest resolution, `buildkit` mode, `build_args`,
  `platform`, `target_stage`, and BuildKit `syntax` match (in portable
  `buildkit=False` mode, `# syntax=` is omitted so portable hashes stay
  syntax-neutral). With default `pin_digest=True`, `DockerTarget` resolves base
  digests via the Docker client unlike daemonless file targets or a bare
  `spec.tag()` without `client`, and `build()` derives `buildkit` from the
  selected backend whereas `tag()`/`content_hash()` default to `buildkit=True`.
  A selected `target_stage` hashes that stage and its transitive upstream
  stages with any suppressed inner `stage_name` removed plus the file-global
  `ARG` prelude, so its tag matches a standalone build of the stage for the
  standard `stage_name=None` `.with_stage(...)` idiom when the file declares no
  global `ARG` (while differing if a nested spec carries its own `stage_name`)
  and ignores downstream or sibling layer edits, while a global `ARG` change on
  any stage changes every target's tag; a targeted build stages
  and renders only that reachable subgraph, so unreachable sources and
  references are never read.
  Pass the same `client` (or `resolved_digests`),
  `buildkit` mode, `build_args`, `platform`, `target_stage`, and `syntax` as
  `build()`, or read `BuiltImage.tag` directly, for an exact tag match. Build-level `no_cache`/`no_cache_filter`
  never enter the hash, so a forced rebuild keeps the tag and replaces the
  artifact behind it.
- **Error diagnostics** — `ImageSpec.build()` wraps build and export failures in
  `BuildError`, including a concise failure reason in the message alongside
  `.dockerfile_path` (when written) and chaining the underlying exception on
  `__cause__`. Subprocess failures (`docker buildx`, `buildah`, `mke2fs`, `tar`,
  `oci2rootfs`) populate `.cmd`, `.stderr`, and `.returncode`; `DockerBackend`
  formats `docker-py`'s `build_log` into `.stderr` and `errorDetail.code` into
  `.returncode`; non-subprocess failures include `<Type>: <message>` in the
  message while keeping `__cause__` attached. The saved Dockerfile lets you
  inspect the exact generated instructions (and reproduce directly when no local
  `copy()` or host `BindMount` sources were staged). Do not put secrets in `.env()`
  or build layers, as Docker layers and saved debug Dockerfiles store values in plain text.

## Next steps

- [Installation](getting-started/installation.md) — runtime requirements matrix.
- [Quick Start](getting-started/quick-start.md) — Docker, registry push, OCI,
  Firecracker, multi-stage, and error handling examples.
- [API Reference](api-reference/containerspec.md) — auto-generated from
  docstrings.
