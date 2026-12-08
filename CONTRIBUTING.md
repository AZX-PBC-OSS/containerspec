# Contributing to ContainerSpec

Thanks for your interest in contributing! This guide covers the basics of
getting set up and landing a change.

## Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (the project's package manager)

## Setup

```bash
git clone https://github.com/AZX-PBC-OSS/containerspec.git
cd containerspec
uv sync --locked --group dev
```

## Development commands

The [`Makefile`](Makefile) exposes the common workflows:

```bash
make check         # non-mutating locked local CI gate (isolated uv build may fetch build deps on a cold cache)
make security      # pip-audit vulnerability scan (network-dependent; matches CI security job)
make lint          # ruff check
make format        # ruff format + auto-fix
make format-check  # ruff format --check (non-mutating)
make type-check    # pyright on src/ and scripts/
make docs-check    # mkdocs build --strict
make build-check   # verify sdist/wheel contents and isolated installs in a temp dir
make test          # pytest (skips Docker and Buildah E2E tests by default)
make e2e           # real Docker integration tests (CONTAINERSPEC_E2E=1; zero-skip enforced)
make e2e-buildah   # real Buildah integration tests (CONTAINERSPEC_BUILDAH_E2E=1; Linux; zero-skip enforced)
```

Before opening a PR, run the locked local CI gate and the advisory scan:

```bash
make check
make security
```

### Running integration tests

`make test` (and `uv run --locked pytest tests/`) skips the real Docker and Buildah E2E
suites in `tests/test_integration.py` by default.

#### Docker E2E (`BuildKitBackend` + `DockerBackend`)

```bash
make e2e
# equivalent to:
CONTAINERSPEC_E2E=1 uv run --locked pytest tests/test_integration.py -m "not buildah_e2e" --fail-on-skip -v -rs
```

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
  uv run --locked pytest tests/test_integration.py -m buildah_e2e --fail-on-skip -v -rs
```

Prerequisites for `make e2e-buildah`:

- Linux host with `buildah` on `PATH` (no Docker daemon required).
- `uidmap` (`newuidmap`/`newgidmap`) and subordinate UID/GID entries in
  `/etc/subuid` and `/etc/subgid` for rootless Buildah builds.
- `e2fsprogs` (`mke2fs` and `debugfs` on `PATH`) for Firecracker rootfs ext4
  builds.

### Verifying and refreshing `uv` pins

`src/containerspec/renderers.py` pins the upstream `uv` version, GHCR image
digest (`UV_IMAGE_DIGEST`), and all four Linux release tarball SHA-256 digests
(`UV_SHA256`). Use `scripts/uv_pins.py` (Python 3.12+ stdlib only) to verify or
refresh them:

```bash
python3 scripts/uv_pins.py --check                   # verify all 5 pins for the committed UV_VERSION
python3 scripts/uv_pins.py --check --check-latest    # also fail if an eligible newer uv release is available
python3 scripts/uv_pins.py --check --verify-tarballs # also stream and hash each .tar.gz release archive
python3 scripts/uv_pins.py --update                  # update to latest stable uv release atomically
python3 scripts/uv_pins.py --update --version X.Y.Z  # update to a specific uv release atomically
```

New upstream `uv` releases are held behind a **72-hour minimum release-age
cooldown** by default (`--min-age-hours 72`) so fresh releases can age before
adoption. During the cooldown window, `--check --check-latest` prints the
release's publication and eligibility timestamps and exits `0`, while
`--update` fails closed without modifying `renderers.py` when it would adopt a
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
5. Ensure CI passes on all matrix jobs (lint, typecheck, test, security, integration, build).

## Releases

Releases are automated via [release-please](https://github.com/googleapis/release-please).
Merging a release PR to `main` creates a tag and triggers publication to PyPI
through the centralized reusable workflow. No manual publish step is required.
