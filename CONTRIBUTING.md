# Contributing to ContainerSpec

Thanks for your interest in contributing! This guide covers the basics of
getting set up and landing a change.

## Prerequisites

- [mise](https://mise.jdx.dev/) — `mise.toml` pins Python 3.14 and the `uv`
  version pinned in `mise.toml` (matching `src/containerspec/uv_pins.json` and
  the CI `setup-uv` steps) and installs both automatically on first `mise run`
- [make](https://www.gnu.org/software/make/) — every `mise` task delegates to its
  `Makefile` target, so the `Makefile` owns the commands

Because `uv` is pinned rather than floating on `latest`, a machine that already
installed a different release through `mise` downloads the `uv` version pinned
in `mise.toml` on its next `mise run`.

## Setup

```bash
git clone https://github.com/AZX-PBC-OSS/containerspec.git
cd containerspec
mise trust          # trust mise.toml (once per checkout)
mise run install    # uv sync --locked --all-extras
```

`mise.toml` sets `UV_NO_SYNC = "1"`, so `uv run` never implicitly syncs the
environment — and never asserts `uv.lock` either, because `--locked` is checked
as part of that sync. `mise activate` exports it into your shell, where it
disables `--locked` for the `make` targets too. Run `mise run install` after
switching branches or pulling dependency changes — before `mise run check` — or
the gate will run against a stale environment; both `make check` and
`mise run check` open with `lock-check`, which asserts the lockfile and the
synced `.venv` without mutating either, so a stale lockfile or an out-of-date
environment still fails locally.

Note that local development runs on Python 3.14 via `mise`, while the package
itself supports Python 3.12+: pyright is configured with
`pythonVersion = "3.12"` so 3.14-only stdlib/syntax drift is caught locally,
and CI still tests 3.12, 3.13, and 3.14.

## Development commands

The [`Makefile`](Makefile) exposes the common workflows (each is also a `mise`
task — `mise run check` runs the same gate as `make check`):

```bash
make check         # non-mutating locked local CI gate (isolated uv build may fetch build deps on a cold cache)
make lock-check    # assert uv.lock matches pyproject.toml and .venv matches the lock (non-mutating)
make security      # pip-audit vulnerability scan (network-dependent; matches CI security job)
make lint          # ruff check
make format        # ruff format + auto-fix
make format-check  # ruff format --check (non-mutating)
make type-check    # pyright on src/, scripts/, and tests/
make docs-check    # mkdocs build --strict into a temp dir (non-mutating)
make build-check   # verify sdist/wheel contents and isolated installs in a temp dir
make test          # pytest unit suite (excludes Docker and Buildah E2E tests)
make mutate        # pytest-gremlins mutation testing over src/containerspec
make e2e           # real Docker integration tests (CONTAINERSPEC_E2E=1; zero-skip enforced)
make e2e-buildah   # real Buildah integration tests (CONTAINERSPEC_BUILDAH_E2E=1; Linux; zero-skip enforced)
```

### Behaviour contracts worth knowing when changing specs or hashing

The README documents these in full; keep them intact when touching layers,
hashing, or rendering:

- `add_python(version, uv_version=..., uv_digest=...)` pins a custom `uv`
  release: tag-only `uv_version` is digest-pinned at build time when
  `pin_digest=True` resolves its manifest (or always with an explicit
  `uv_digest=`, which requires `uv_version=`), and any explicit `uv_version=`
  is refused under `buildkit=False`, whose portable tarball path can only
  verify the built-in release pins.
- `copy()` source identity is host-path independent: the canonical payload
  covers content, kind, mode bits, and the basename each source contributes to
  the image — never the host parent directory. A directory passed with an explicit
  `content_hash=` is never statted, so it canonicalises as a file (keeps its
  basename) unless `copy()` auto-hashes it.
- `load_dockerignore()` translates a Docker-style `.dockerignore` file into
  `copy(..., ignore=...)` patterns and fails closed on unsupported syntax.

Before opening a PR, run the locked local CI gate and the advisory scan:

```bash
make check
make security
```

### Running integration tests

`make test` excludes the real Docker and Buildah E2E suites in
`tests/integration/` by default.

#### Docker E2E (`BuildKitBackend` + `DockerBackend`)

```bash
make e2e
# equivalent to:
CONTAINERSPEC_E2E=1 uv run --locked pytest tests/integration/ -m "not buildah_e2e" -n 2 --dist=loadfile --max-worker-restart=0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs
```

Docker modules are independent of each other, so `--dist=loadfile` splits them
across two workers. Buildah stays strictly serial (see below) because those
tests inspect global Buildah container, image, and mount inventories.

Prerequisites for `make e2e`:

- A running Docker daemon (`docker info` succeeds).
- A `docker-container` BuildKit builder for OCI tarball exports (the default
  `docker` driver cannot export OCI tarballs; e.g.
  `docker buildx create --name containerspec --driver docker-container --use --bootstrap`).
- `e2fsprogs` (`mke2fs` and `debugfs` on `PATH`) for Firecracker rootfs ext4
  builds.

#### Buildah E2E (`BuildahBackend`)

```bash
make e2e-buildah
# equivalent to:
CONTAINERSPEC_BUILDAH_E2E=1 STORAGE_DRIVER=vfs BUILDAH_ISOLATION=chroot \
  uv run --locked pytest tests/integration/test_buildah.py -m buildah_e2e -n 0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs
```

Prerequisites for `make e2e-buildah`:

- Linux host with `buildah` on `PATH` (no Docker daemon required).
- `uidmap` (`newuidmap`/`newgidmap`) and subordinate UID/GID entries in
  `/etc/subuid` and `/etc/subgid` for rootless Buildah builds.
- `e2fsprogs` (`mke2fs` and `debugfs` on `PATH`) for Firecracker rootfs ext4
  builds.

### Verifying and refreshing `uv` pins

`src/containerspec/uv_pins.json` is the single source of truth for the upstream
`uv` version, GHCR image digest (`image_digest`), and all four Linux release
tarball SHA-256 digests (`tarball_sha256`). The same version is pinned in
`mise.toml` and in every `astral-sh/setup-uv` step under `.github/workflows/`
(discovered by `.yml`/`.yaml` extension and parsed with `tomllib` and `pyyaml`).
Use `scripts/uv_pins.py` (PEP 723 inline script metadata) to verify or refresh
the pins:

```bash
uv run scripts/uv_pins.py --check                   # verify uv_pins.json plus mise.toml and workflow pins
uv run scripts/uv_pins.py --check --check-latest    # also fail if an eligible newer uv release is available
uv run scripts/uv_pins.py --check --verify-tarballs # also stream and hash each .tar.gz release archive
uv run scripts/uv_pins.py --update                  # update uv_pins.json to the latest stable uv release
uv run scripts/uv_pins.py --update --version X.Y.Z  # update uv_pins.json to a specific uv release
```

`--check` reports each companion pin in `mise.toml` or `.github/workflows/` that
disagrees with `uv_pins.json`. `--update` atomically rewrites
`src/containerspec/uv_pins.json` and lists any companion files whose `uv`
version pin still needs bumping so a subsequent `--check` passes. Passing
`--pins` without `--root` verifies or updates only that file; pass `--root` to
point the whole pin set at another repository tree.

New upstream `uv` releases are held behind a **72-hour minimum release-age
cooldown** by default (`--min-age-hours 72`) so fresh releases can age before
adoption. During the cooldown window, `--check --check-latest` prints the
release's publication and eligibility timestamps and exits `0`, while
`--update` fails closed without modifying `uv_pins.json` when it would adopt a
different version. Re-resolving the already-committed version is a digest repair
rather than an adoption, so `--update` is not cooldown-gated in that case. For an
emergency security update that cannot wait for the 72-hour cooldown, pass
`--allow-recent-release` with `--update` (this emits a `WARNING:` to `stderr` and
is rejected in `--check` mode).

By default, `scripts/uv_pins.py` fails closed unless the GitHub Releases API
returns asset digests for all four Linux targets to cross-check against the
`.sha256` checksum files. When verifying or pinning older historical `uv`
releases that predate Releases API asset digests, pass
`--allow-missing-api-digests` to fall back to `.sha256` checksum files with an
explicit warning on `stderr`.

Set `GITHUB_TOKEN` in the environment to avoid anonymous GitHub API rate limits.

After `--update` changes pins, review and update the golden fixtures that embed
pinned `uv` metadata:

- `tests/test_hash.py::_GOLDEN_CANONICAL_JSON`
- `tests/test_hash.py::_GOLDEN_HASH` (re-derived from canonical JSON)
- `tests/golden/root_dockerfile.txt`
- `tests/golden/rootless_apt_dockerfile.txt`

## Commit messages

This project uses [Conventional Commits](https://www.conventionalcommits.org/).
Prefix each commit with a type so the changelog is generated automatically:

```
feat: add support for podman builds
fix: correct layer ordering in OCI export
docs: clarify content-hash behavior in README
```

Common types: `feat`, `fix`, `perf`, `refactor`, `docs`, `build`, `ci`,
`revert`. Style, chore, and test commits are hidden from the changelog.

## Pull request process

1. Fork the repository and create a branch from `main`.
2. Make your changes, keeping files small and focused.
3. Run `make check` and `make security` locally (plus `make e2e` and `make e2e-buildah` when changing backends, rendering, staging, or targets).
4. Open a pull request against `main` using the PR template.
5. Ensure CI passes on all jobs (`checks`, `test`, `security`, `build`, `integration`).

## Releases

Releases are automated via [release-please](https://github.com/googleapis/release-please).
Merging a release PR to `main` creates a tag and triggers publication to PyPI
through `.github/workflows/publish.yml`. No manual publish step is required.
