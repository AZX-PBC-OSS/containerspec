.PHONY: help install lock-check test e2e e2e-buildah mutate lint format format-check type-check docs-check build-check security check clean build

help:
	@echo "Available commands:"
	@echo "  make install      - Install package and dev dependencies"
	@echo "  make lock-check   - Assert uv.lock matches pyproject.toml and .venv matches the lock (non-mutating)"
	@echo "  make check        - Run non-mutating locked local CI gate (isolated uv build may fetch build deps on a cold cache)"
	@echo "  make security     - Run pip-audit dependency vulnerability scan (requires network)"
	@echo "  make test         - Run unit tests (excludes Docker and Buildah E2E tests)"
	@echo "  make e2e          - Run Docker integration tests (requires Docker, buildx docker-container, e2fsprogs)"
	@echo "  make e2e-buildah  - Run Buildah integration tests (requires Linux Buildah and e2fsprogs)"
	@echo "  make mutate       - Run mutation tests with pytest-gremlins"
	@echo "  make lint         - Run ruff linter"
	@echo "  make format       - Format code with ruff"
	@echo "  make format-check - Verify ruff formatting without modifying files"
	@echo "  make type-check   - Run pyright type checker"
	@echo "  make docs-check   - Verify MkDocs documentation builds cleanly (--strict) in a temp dir"
	@echo "  make build-check  - Verify sdist/wheel contents and isolated installs in a temp dir"
	@echo "  make clean        - Clean build artifacts"
	@echo "  make build        - Build package"

install:
	uv sync --locked --all-extras

test:
	uv run --locked pytest tests/ -m "not e2e and not buildah_e2e" --fail-on-skip -rs

e2e:
	CONTAINERSPEC_E2E=1 uv run --locked pytest tests/test_integration.py -m "not buildah_e2e" -n 0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs

e2e-buildah:
	CONTAINERSPEC_BUILDAH_E2E=1 STORAGE_DRIVER=$${STORAGE_DRIVER:-vfs} BUILDAH_ISOLATION=$${BUILDAH_ISOLATION:-chroot} uv run --locked pytest tests/test_integration.py -m buildah_e2e -n 0 --timeout=300 -o faulthandler_timeout=240 --fail-on-skip -v -rs

mutate:
	uv run --locked pytest tests/ -m "not e2e and not buildah_e2e" -n 0 --gremlins --gremlin-executor=subprocess

lint:
	uv run --locked ruff check .

format:
	uv run --locked ruff format .
	uv run --locked ruff check --fix .

format-check:
	uv run --locked ruff format --check .

type-check:
	uv run --locked pyright --warnings

docs-check:
	@bash -euo pipefail -c ' \
		tmpdir="$$(mktemp -d)"; \
		trap '\''rm -rf "$$tmpdir"'\'' EXIT; \
		uv run --locked mkdocs build --strict --site-dir "$$tmpdir"; \
	'

build-check:
	@bash -euo pipefail -c ' \
		tmpdir="$$(mktemp -d)"; \
		trap '\''rm -rf "$$tmpdir"'\'' EXIT; \
		repo="$$(pwd)"; \
		uv build --out-dir "$$tmpdir"; \
		sdist_listing="$$(uv run --no-project python -m tarfile -l "$$tmpdir"/*.tar.gz)"; \
		printf "%s\n" "$$sdist_listing"; \
		grep -q "containerspec/py.typed" <<< "$$sdist_listing"; \
		grep -q "containerspec/uv_pins.json" <<< "$$sdist_listing"; \
		wheel_listing="$$(uv run --no-project python -m zipfile -l "$$tmpdir"/*.whl)"; \
		printf "%s\n" "$$wheel_listing"; \
		grep -q "containerspec/py.typed" <<< "$$wheel_listing"; \
		grep -q "containerspec/uv_pins.json" <<< "$$wheel_listing"; \
		uv run --no-project python -m zipfile -e "$$tmpdir"/*.whl "$$tmpdir/wheel-extract"; \
		wheel_metadata="$$(echo "$$tmpdir"/wheel-extract/containerspec-*.dist-info/METADATA)"; \
		grep -q "^Requires-Dist: docker.*; extra == '\''build'\''" "$$wheel_metadata"; \
		if grep "^Requires-Dist: docker" "$$wheel_metadata" | grep -qv "extra == '\''build'\''"; then \
			echo "wheel METADATA requires docker outside the 'build' extra" >&2; \
			exit 1; \
		fi; \
		uv venv "$$tmpdir/wheel-env"; \
		uv pip install --python "$$tmpdir/wheel-env/bin/python" "$$tmpdir"/*.whl; \
		(cd "$$tmpdir" && "$$tmpdir/wheel-env/bin/python" "$$repo/scripts/build_check_smoke.py"); \
		uv venv "$$tmpdir/sdist-env"; \
		uv pip install --python "$$tmpdir/sdist-env/bin/python" "$$tmpdir"/*.tar.gz; \
		(cd "$$tmpdir" && "$$tmpdir/sdist-env/bin/python" "$$repo/scripts/build_check_smoke.py"); \
	'

security: lock-check
	uv run --locked --all-extras pip-audit

# `uv run --locked` only asserts uv.lock as part of the implicit sync that
# UV_NO_SYNC disables, so it is inert in a `mise activate` shell. Assert the lock
# and the environment it installs into explicitly, without mutating either, so
# `make check` cannot go green over a manifest or `.venv` that moved.
lock-check:
	uv lock --check
	uv sync --locked --all-extras --check

check: lock-check lint format-check type-check docs-check test build-check

clean:
	rm -rf build/
	rm -rf dist/
	rm -rf site/
	rm -rf *.egg-info
	rm -rf .pytest_cache
	rm -rf .ruff_cache
	rm -rf htmlcov
	find src tests scripts -type d -name __pycache__ -exec rm -rf {} +
	find src tests scripts -type f -name "*.pyc" -delete

build: clean
	uv build
