## Summary

Brief description of what this PR does and why.

## Changes

- Change 1
- Change 2

## Testing

Describe how you tested these changes (commands run, tests added, etc.).

```bash
uv run pytest
uv run pyright src
uv run ruff check .
uv run ruff format --check .
```

When changing build backends, rendering, staging, OCI exports, or Firecracker
rootfs builds, also run the real Docker E2E suite (requires a running Docker
daemon, a `docker-container` buildx builder for OCI exports, and
`e2fsprogs`/`mke2fs` on `PATH` for Firecracker rootfs builds):

```bash
make e2e
# or: CONTAINERSPEC_E2E=1 uv run --no-sync pytest tests/test_integration.py -v -rs
```

## Related Issues

Fixes #123
