## Summary

Brief description of what this PR does and why.

## Changes

- Change 1
- Change 2

## Testing

Describe how you tested these changes (commands run, tests added, etc.).

```bash
make check
# offline gate: ruff check, ruff format --check, pyright src, mkdocs build --strict, pytest, build-check

make security
# network-dependent dependency advisory scan (pip-audit; matches CI security job)
```

When changing build backends, rendering, staging, OCI exports, or Firecracker
rootfs builds, also run the real integration suites:

- Docker E2E (`BuildKitBackend` and `DockerBackend`; requires a running Docker
  daemon, a `docker-container` buildx builder for OCI exports, and
  `e2fsprogs`/`mke2fs` on `PATH` for Firecracker rootfs builds):

  ```bash
  make e2e
  # or: CONTAINERSPEC_E2E=1 uv run pytest tests/test_integration.py -v -rs
  ```

- Buildah E2E (`BuildahBackend`; requires Linux with `buildah`, `uidmap` /
  `/etc/subuid` + `/etc/subgid` for rootless builds, and `e2fsprogs`
  (`mke2fs`, `debugfs`) on `PATH`):

  ```bash
  make e2e-buildah
  # or: CONTAINERSPEC_E2E=1 CONTAINERSPEC_BUILDAH_E2E=1 STORAGE_DRIVER=vfs BUILDAH_ISOLATION=chroot \
  #   uv run pytest tests/test_integration.py -k TestBuildah -v -rs
  ```

## Related Issues

Fixes #123
