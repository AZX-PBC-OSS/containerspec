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
uv sync --group dev
```

## Development commands

The [`Makefile`](Makefile) exposes the common workflows:

```bash
make check         # full non-mutating local CI gate (lint, format-check, type-check, docs-check, test)
make lint          # ruff check
make format        # ruff format + auto-fix
make format-check  # ruff format --check (non-mutating)
make type-check    # pyright on src/
make docs-check    # mkdocs build --strict
make test          # pytest (skips Docker E2E tests by default)
make e2e           # real Docker integration tests (CONTAINERSPEC_E2E=1)
```

Before opening a PR, run the non-mutating local CI gate:

```bash
make check
```

### Running Docker E2E tests

`make test` (and `uv run pytest tests/`) skips the real Docker E2E suite in
`tests/test_integration.py` by default. To opt in locally:

```bash
make e2e
# equivalent to:
CONTAINERSPEC_E2E=1 uv run pytest tests/test_integration.py -v -rs
```

Prerequisites for `make e2e`:

- A running Docker daemon (`docker info` succeeds).
- A `docker-container` BuildKit builder for OCI tarball exports (the default
  `docker` driver cannot export OCI tarballs; e.g.
  `docker buildx create --name containerspec --driver docker-container --use --bootstrap`).
- `e2fsprogs` (`mke2fs` and `debugfs` on `PATH`) for Firecracker rootfs ext4
  builds.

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
3. Run `make check` locally (and `make e2e` when changing backends, rendering, staging, or targets).
4. Open a pull request against `main` using the PR template.
5. Ensure CI passes on all matrix jobs (lint, typecheck, test, security, integration, build).

## Releases

Releases are automated via [release-please](https://github.com/googleapis/release-please).
Merging a release PR to `main` creates a tag and triggers publication to PyPI
through the centralized reusable workflow. No manual publish step is required.
