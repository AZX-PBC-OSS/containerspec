## Summary

Brief description of what this PR does and why.

## Changes

- Change 1
- Change 2

## Testing

Describe how you tested these changes (commands run, tests added, etc.).

```bash
make check
# non-mutating locked local CI gate (isolated uv build may fetch build deps on a cold cache):
# uv lock --check, uv sync --locked --all-extras --check, ruff check,
# ruff format --check, pyright, mkdocs build --strict, pytest, build-check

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
  # or: CONTAINERSPEC_E2E=1 uv run --locked pytest tests/integration/ -m "not buildah_e2e" -n 2 --dist=loadfile --max-worker-restart=0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs
  ```

- Buildah E2E (`BuildahBackend`; requires Linux with `buildah`, `uidmap` /
  `/etc/subuid` + `/etc/subgid` for rootless builds, and `e2fsprogs`
  (`mke2fs`, `debugfs`) on `PATH`):

  ```bash
  make e2e-buildah
  # or: CONTAINERSPEC_BUILDAH_E2E=1 STORAGE_DRIVER=vfs BUILDAH_ISOLATION=chroot \
  #   uv run --locked pytest tests/integration/test_buildah.py -m buildah_e2e -n 0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs
  ```

## Related Issues

Fixes #123
