"""Build-context staging: determinism across processes and temp-dir hygiene."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from docker.errors import ImageNotFound

from containerspec import (
    BindMount,
    BuildError,
    BuildKitBackend,
    CacheMount,
    Copy,
    DockerfileSpec,
    ImageSpec,
    MissingToolError,
    SpecValidationError,
    load_dockerignore,
)
from tests.conftest import FakeDockerClient, cleanup_build_context

_CONTEXT_PREFIX = "containerspec-context-"

_DETERMINISM_SCRIPT = """
import json, os, shutil, sys
from pathlib import PurePosixPath
from containerspec import ImageSpec
from containerspec._staging import staged_name

src = sys.argv[1]
tricky = sys.argv[2:]
spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(src, "/app/app.py")
context_dir, dockerfile = spec._prepare_build_context()
try:
    names = [staged_name(item, basename=PurePosixPath(item).name) for item in tricky]
finally:
    if (
        os.path.basename(context_dir).startswith("containerspec-context-")
        and not os.path.islink(context_dir)
        and os.path.isdir(context_dir)
    ):
        shutil.rmtree(context_dir, ignore_errors=True)
sys.stdout.write(json.dumps({"dockerfile": dockerfile, "names": names}))
"""

_TRICKY_SOURCES = (
    "./src",
    "src",
    "/abs/path/pkg",
    "/abs/path/pkg/",
    "café/mödule.py",
    "日本語/ファイル",
    "a b/c\td",
    "",
)


def _run_with_seed(src: str, seed: str) -> str:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _DETERMINISM_SCRIPT, src, *_TRICKY_SOURCES],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
    )
    return result.stdout


def _leaked_context_dirs() -> set[Path]:
    return set(Path(tempfile.gettempdir()).glob(f"{_CONTEXT_PREFIX}*"))


def _copy_targets(dockerfile: str) -> dict[str, str]:
    """Map each COPY destination to the source it reads from."""
    targets: dict[str, str] = {}
    for line in dockerfile.splitlines():
        if line.startswith("COPY "):
            src, dest = line.removeprefix("COPY ").rsplit(" ", 1)
            targets[dest] = src
    return targets


def _copy_parents_sources(dockerfile: str, dest: str) -> list[str]:
    """The ``COPY --parents`` sources rendered for ``dest``."""
    for line in dockerfile.splitlines():
        if not line.startswith("COPY --parents "):
            continue
        source_text, target = line.removeprefix("COPY --parents ").rsplit(" ", 1)
        if target == dest:
            return source_text.split()
    raise AssertionError(f"No 'COPY --parents ... {dest}' line in:\n{dockerfile}")


def _staged_entries(context_dir: str) -> list[str]:
    """Top-level staged ``ctx_*`` roots inside ``context_dir``."""
    return sorted(top.name for top in Path(context_dir).iterdir() if top.name != "Dockerfile")


def _staged_file_entries(context_dir: str) -> list[str]:
    """Staged ``ctx_*/<filename>`` file paths inside ``context_dir``."""
    entries: list[str] = []
    for top in sorted(Path(context_dir).iterdir(), key=lambda p: p.name):
        if top.name == "Dockerfile":
            continue
        if top.is_dir() and not top.is_symlink():
            children = sorted(top.iterdir(), key=lambda p: p.name)
            if children:
                entries.extend(f"{top.name}/{child.name}" for child in children)
                continue
        entries.append(top.name)
    return sorted(entries)


def _spy_single_file_copies(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Spy on single-file staging copies, forwarding to the real ``shutil.copy2``."""
    spy: MagicMock = MagicMock(wraps=shutil.copy2)
    monkeypatch.setattr(shutil, "copy2", spy)
    return spy


def _staging_complete_record(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    """The single ``containerspec.staging.complete`` record captured so far."""
    (record,) = [rec for rec in caplog.records if rec.message == "containerspec.staging.complete"]
    return record


def _staging_telemetry(
    spec: ImageSpec, caplog: pytest.LogCaptureFixture, *, embed_dockerfile: bool = True
) -> logging.LogRecord:
    """Stage ``spec`` and return the single ``containerspec.staging.complete`` record."""
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="containerspec"):
        context_dir, _ = spec._prepare_build_context(embed_dockerfile=embed_dockerfile)
    cleanup_build_context(context_dir)
    return _staging_complete_record(caplog)


class TestStagedContextDeterminism:
    def test_staged_names_and_dockerfile_stable_across_python_hash_seeds(
        self, tmp_path: Path
    ) -> None:
        """Staged filenames and Dockerfiles must not depend on PYTHONHASHSEED.

        Covers both end-to-end staging and awkward source strings (non-ASCII,
        whitespace, empty, trailing-separator) across two distinct hash seeds,
        and verifies that relocated host-parent spellings collapse while
        distinct basenames remain distinct.
        """
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")

        first_raw = _run_with_seed(str(src), "1")
        second_raw = _run_with_seed(str(src), "12345")

        assert first_raw == second_raw
        result = json.loads(first_raw)
        assert "COPY ctx_" in result["dockerfile"]
        names = result["names"]
        assert len(names) == len(_TRICKY_SOURCES)
        by_src = dict(zip(_TRICKY_SOURCES, names, strict=True))
        # Host-parent-only spelling differences collapse to one staged name.
        assert by_src["./src"] == by_src["src"]
        assert by_src["/abs/path/pkg"] == by_src["/abs/path/pkg/"]
        # Distinct basenames stay distinct.
        assert len(set(names)) == 6

    def test_staged_name_preserves_basename_and_handles_dot_names(self) -> None:
        """Files preserve basename; directories and dot/empty names stay flat under ``ctx_<sha256>``."""
        from containerspec._staging import staged_name

        staged = staged_name(
            "/tmp/project-a/pyproject.toml",
            basename="pyproject.toml",
            src_hash="a" * 64,
        )
        relocated = staged_name(
            "/tmp/project-b/pyproject.toml",
            basename="pyproject.toml",
            src_hash="a" * 64,
        )
        assert staged == relocated
        assert Path(staged).name == "pyproject.toml"
        assert staged.startswith("ctx_")
        assert len(Path(staged).parent.name) == 4 + 64

        dir_a = staged_name(
            "/tmp/worker-1/src",
            basename="src",
            is_dir=True,
            src_hash="b" * 64,
        )
        dir_b = staged_name(
            "/tmp/worker-2/other",
            basename="other",
            is_dir=True,
            src_hash="b" * 64,
        )
        assert dir_a == dir_b
        assert dir_a.startswith("ctx_")
        assert len(dir_a) == 4 + 64
        assert "/" not in dir_a

        special_names = [
            staged_name(special, basename=special, duplicate_index=idx)
            for idx, special in enumerate(("", ".", ".."))
        ]
        assert len(set(special_names)) == 3
        for idx, (special, name) in enumerate(zip(("", ".", ".."), special_names, strict=True)):
            assert name == staged_name(special, basename=special, duplicate_index=idx)
            assert name.startswith("ctx_")
            assert len(name) == 4 + 64
            assert "/" not in name
            assert Path(name).parts == (name,)


class TestBindMountStaging:
    def test_host_bind_source_is_staged_and_rewritten_for_the_builder(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY " not in dockerfile
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert f"--mount=type=bind,source={staged[0]},target=/app/uv.lock" in dockerfile
            staged_path = Path(context_dir) / staged[0]
            assert staged_path.read_text(encoding="utf-8") == "lock = 1\n"
            assert not os.path.samefile(staged_path, lock)
            staged_path.write_text("mutated in staged context\n", encoding="utf-8")
            assert lock.read_text(encoding="utf-8") == "lock = 1\n"
        finally:
            cleanup_build_context(context_dir)

    def test_run_script_host_bind_is_staged_and_rewritten_for_the_builder(
        self, tmp_path: Path
    ) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_script(
            "cat /app/uv.lock\n", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert f"--mount=type=bind,source={staged[0]},target=/app/uv.lock" in dockerfile
            assert (
                f'# run_script() mounts=[BindMount(target="/app/uv.lock", source="{staged[0]}")]'
            ) in dockerfile
            assert str(lock) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_staging_telemetry_counts_one_layer_with_multiple_binds(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = tmp_path / "first.lock"
        second = tmp_path / "second.lock"
        first.write_text("first\n")
        second.write_text("second\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /first /second",
            mounts=[
                BindMount("/first", source=str(first)),
                BindMount("/second", source=str(second)),
            ],
        )

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            context_dir, _ = spec._prepare_build_context()
        try:
            start = next(
                record
                for record in caplog.records
                if record.message == "containerspec.staging.start"
            )
            complete = next(
                record
                for record in caplog.records
                if record.message == "containerspec.staging.complete"
            )
            assert getattr(start, "layer_count", None) == 1
            assert getattr(start, "source_count", None) == 2
            assert getattr(complete, "layer_count", None) == 1
            assert getattr(complete, "staged_count", None) == 2
        finally:
            cleanup_build_context(context_dir)

    def test_bind_directory_filters_ignore_and_shares_staging_with_copy(
        self, tmp_path: Path
    ) -> None:
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "app.py").write_text("x = 1\n")
        (pkg / "skip.pyc").write_bytes(b"pyc")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(pkg), "/app", ignore=("*.pyc",))
            .run_commands("ls /src", mounts=[BindMount("/src", source=str(pkg), ignore=("*.pyc",))])
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            assert f"COPY {staged[0]} /app" in dockerfile
            assert f"--mount=type=bind,source={staged[0]},target=/src" in dockerfile
            assert (Path(context_dir) / staged[0] / "app.py").read_text() == "x = 1\n"
            assert not os.path.samefile(Path(context_dir) / staged[0] / "app.py", pkg / "app.py")
            assert not (Path(context_dir) / staged[0] / "skip.pyc").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_bind_directory_rejects_a_symlink_assisted_escape_and_reenter(
        self, tmp_path: Path
    ) -> None:
        """A staged bind directory gets the same containment check as ``copy()``."""
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "app.py").write_text("x = 1\n")
        (root / "web" / "a").symlink_to(".")
        (root / "web" / "link").symlink_to("a/../web/app.py")
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=root
        ).run_commands(
            "ls /src", mounts=[BindMount("/src", source="web", content_hash="sha256:abc")]
        )
        before = _leaked_context_dirs()

        with pytest.raises(SpecValidationError, match="walks above the copied directory"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_equivalent_relative_spellings_share_staging_between_copy_and_bind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "app.py").write_text("x = 1\n", encoding="utf-8")
        (pkg / "skip.pyc").write_bytes(b"pyc")
        monkeypatch.chdir(tmp_path)

        combined = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy("./pkg", "/app", ignore=("*.pyc",))
            .run_commands("ls /src", mounts=[BindMount("/src", source="pkg", ignore=("*.pyc",))])
        )
        standalone = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "ls /src", mounts=[BindMount("/src", source="pkg", ignore=("*.pyc",))]
        )

        context_dir, dockerfile = combined._prepare_build_context()
        standalone_dir, standalone_dockerfile = standalone._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            assert f"COPY {staged[0]} /app" in dockerfile
            assert f"--mount=type=bind,source={staged[0]},target=/src" in dockerfile
            standalone_staged = _staged_entries(standalone_dir)
            assert standalone_staged == staged
            assert f"--mount=type=bind,source={staged[0]},target=/src" in standalone_dockerfile
        finally:
            cleanup_build_context(context_dir)
            cleanup_build_context(standalone_dir)

    def test_changed_bind_source_fails_after_spec_construction(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )
        lock.write_text("lock = 2\n")
        before = _leaked_context_dirs()

        with pytest.raises(
            ValueError, match=r"BindMount source .* changed after spec construction"
        ):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_explicit_hash_defers_host_directory_io_until_staging(self, tmp_path: Path) -> None:
        source = tmp_path / "pkg"
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "ls /src",
            mounts=[
                BindMount(
                    "/src",
                    source=str(source),
                    content_hash="sha256:abc",
                    ignore=("*.pyc",),
                )
            ],
        )
        source.mkdir()
        (source / "app.py").write_text("x = 1\n")
        (source / "skip.pyc").write_bytes(b"pyc")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            assert f"--mount=type=bind,source={staged[0]},target=/src" in dockerfile
            assert (Path(context_dir) / staged[0] / "app.py").read_text() == "x = 1\n"
            assert not (Path(context_dir) / staged[0] / "skip.pyc").exists()
            assert str(source) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_missing_bind_source_fails_at_build_time_with_the_content_hash_hint(
        self, tmp_path: Path
    ) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock))]
        )
        lock.unlink()
        before = _leaked_context_dirs()

        with pytest.raises(
            FileNotFoundError, match=r"BindMount source .* content_hash=.*hash_copies=False"
        ):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_unhashed_direct_host_bind_fails_closed_at_staging(self) -> None:
        from containerspec.layers import RunCommands

        spec = ImageSpec(
            base="python:3.12",
            pin_digest=False,
            layers=(RunCommands(("ls",), (BindMount("/app", source="pkg"),)),),
        )

        with pytest.raises(SpecValidationError, match="no recorded content hash"):
            spec._prepare_build_context()

    def test_context_dir_inheritance_resolves_a_relative_source(self, tmp_path: Path) -> None:
        root = tmp_path / "checkout"
        root.mkdir()
        (root / "uv.lock").write_text("lock = 1\n")
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=root
        ).run_commands("cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="uv.lock")])

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert f"source={staged[0]}" in dockerfile
            assert "checkout" not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_symlinked_bind_source_is_rejected(self, tmp_path: Path) -> None:
        real = tmp_path / "real.lock"
        real.write_text("lock\n")
        link = tmp_path / "uv.lock"
        link.symlink_to(real)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /app/uv.lock",
            mounts=[BindMount("/app/uv.lock", source=str(link), content_hash="sha256:abc")],
        )

        with pytest.raises(SpecValidationError, match=r"bind mount source .* is a symlink"):
            spec._prepare_build_context()

    def test_uv_sync_stages_host_binds_beside_the_derived_cache_mount(self, tmp_path: Path) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "uv.lock").write_text("lock = 1\n")
        (project / "pyproject.toml").write_text("project = 1\n")
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=project
        ).uv_sync(
            mounts=[
                BindMount("/app/uv.lock", source="uv.lock"),
                CacheMount("/app/.cache"),
                BindMount("/app/pyproject.toml", source="pyproject.toml"),
            ]
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            sources = re.findall(r"--mount=type=bind,source=([^,]+)", dockerfile)
            assert len(sources) == 2
            assert [(Path(context_dir) / source).read_text() for source in sources] == [
                "lock = 1\n",
                "project = 1\n",
            ]
            assert (
                "--mount=type=cache,target=/root/.cache/uv,sharing=locked "
                f"--mount=type=bind,source={sources[0]},target=/app/uv.lock "
                "--mount=type=cache,target=/app/.cache,sharing=locked "
                f"--mount=type=bind,source={sources[1]},target=/app/pyproject.toml "
                '["uv", "sync", "--link-mode=copy", "--cache-dir", "/root/.cache/uv", "--locked"]'
            ) in dockerfile
            assert (
                f'# uv_sync() mounts=[BindMount(target="/app/uv.lock", source="{sources[0]}"), '
                'CacheMount(target="/app/.cache", sharing="locked"), '
                f'BindMount(target="/app/pyproject.toml", source="{sources[1]}")]'
            ) in dockerfile
            assert str(project) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_pnpm_install_lockfile_stages_host_binds_beside_the_derived_store_mount(
        self, tmp_path: Path
    ) -> None:
        project = tmp_path / "project"
        project.mkdir()
        (project / "pnpm-lock.yaml").write_text("lockfileVersion: 9.0\n")
        (project / "package.json").write_text('{"name": "app"}\n')
        spec = ImageSpec.from_registry(
            "node:22-slim", pin_digest=False, context_dir=project
        ).pnpm_install_lockfile(
            mounts=[
                BindMount("/app/pnpm-lock.yaml", source="pnpm-lock.yaml"),
                CacheMount("/app/.cache"),
                BindMount("/app/package.json", source="package.json"),
            ]
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            sources = re.findall(r"--mount=type=bind,source=([^,]+)", dockerfile)
            assert len(sources) == 2
            assert [(Path(context_dir) / source).read_text() for source in sources] == [
                "lockfileVersion: 9.0\n",
                '{"name": "app"}\n',
            ]
            assert (
                "--mount=type=cache,target=/root/.local/share/pnpm/store,sharing=locked "
                "--mount=type=cache,target=/root/.cache/pnpm,sharing=locked "
                f"--mount=type=bind,source={sources[0]},target=/app/pnpm-lock.yaml "
                "--mount=type=cache,target=/app/.cache,sharing=locked "
                f"--mount=type=bind,source={sources[1]},target=/app/package.json "
                '["pnpm", "install", "--frozen-lockfile", "--store-dir", '
                '"/root/.local/share/pnpm/store", '
                '"--config.enable-global-virtual-store=false"]'
            ) in dockerfile
            assert (
                "# pnpm_install_lockfile() mounts=["
                f'BindMount(target="/app/pnpm-lock.yaml", source="{sources[0]}"), '
                'CacheMount(target="/app/.cache", sharing="locked"), '
                f'BindMount(target="/app/package.json", source="{sources[1]}")]'
            ) in dockerfile
            assert str(project) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_bind_sources_keep_their_positions_beside_other_mounts(self, tmp_path: Path) -> None:
        first = tmp_path / "first.lock"
        second = tmp_path / "second.lock"
        first.write_text("first\n")
        second.write_text("second\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /first /second",
            mounts=[
                BindMount("/first", source=str(first)),
                CacheMount("/cache"),
                BindMount("/second", source=str(second)),
            ],
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            sources = re.findall(r"--mount=type=bind,source=([^,]+)", dockerfile)
            assert len(sources) == 2
            assert [(Path(context_dir) / source).read_text() for source in sources] == [
                "first\n",
                "second\n",
            ]
            assert "--mount=type=cache,target=/cache" in dockerfile
            assert (
                f'# run_commands("cat /first /second") mounts=['
                f'BindMount(target="/first", source="{sources[0]}"), '
                f'CacheMount(target="/cache", sharing="locked"), '
                f'BindMount(target="/second", source="{sources[1]}")]'
            ) in dockerfile
            assert str(first) not in dockerfile
            assert str(second) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_bind_context_root_rejects_a_symlink_escaping_the_root(self, tmp_path: Path) -> None:
        root = tmp_path / "checkout"
        root.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "uv.lock").write_text("outside\n")
        (root / "linked").symlink_to(outside, target_is_directory=True)
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=root
        ).run_commands(
            "cat /app/uv.lock",
            mounts=[BindMount("/app/uv.lock", source="linked/uv.lock", content_hash="sha256:abc")],
        )

        with pytest.raises(SpecValidationError, match="outside bind mount context_dir"):
            spec._prepare_build_context()

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_special_file_bind_source_is_rejected_before_copy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "cat /app/pipe",
            mounts=[BindMount("/app/pipe", source=str(pipe), content_hash="sha256:abc")],
        )

        def fail_if_copied(*args: object, **kwargs: object) -> None:
            raise AssertionError("a special file source must be rejected before copy2")

        monkeypatch.setattr(shutil, "copy2", fail_if_copied)
        with pytest.raises(ValueError, match="Unsupported file type for bind mount staging"):
            spec._prepare_build_context()

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_nested_special_file_in_bind_directory_reports_bind_mount_hashing(
        self, tmp_path: Path
    ) -> None:
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        os.mkfifo(pkg / "pipe")

        with pytest.raises(ValueError, match=r"Unsupported file type for bind mount hashing"):
            ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
                "ls /src", mounts=[BindMount("/src", source=str(pkg))]
            )

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_single_pair_staged_hash_threads_bind_mount_label(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_staged_copy_sources

        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)

        with pytest.raises(ValueError, match=r"Unsupported file type for bind mount hashing"):
            hash_staged_copy_sources([("pkg", pipe)], label="bind mount")

    def test_unhashed_direct_run_script_host_bind_fails_closed_everywhere(self) -> None:
        from containerspec.layers import RunScript

        spec = ImageSpec(
            base="python:3.12",
            pin_digest=False,
            layers=(RunScript("ls\n", mounts=(BindMount("/app", source="pkg"),)),),
        )

        for call in (
            spec.to_dockerfile,
            lambda: spec.content_hash(client=None),
            spec._prepare_build_context,
        ):
            with pytest.raises(SpecValidationError, match="no recorded content hash"):
                call()

    def test_host_bind_in_a_transitive_stage_is_staged(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        builder = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .run_commands(
                "cat /build/uv.lock", mounts=[BindMount("/build/uv.lock", source=str(lock))]
            )
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("python:3.12", pin_digest=False).copy_from_stage(
            builder, "/app", "/app"
        )

        context_dir, dockerfile = runtime._prepare_build_context()
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert f"--mount=type=bind,source={staged[0]},target=/build/uv.lock" in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_bind_only_transitive_stage_stages_its_host_sources(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock = 1\n")
        builder = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .run_commands(
                "cat /build/uv.lock", mounts=[BindMount("/build/uv.lock", source=str(lock))]
            )
            .with_stage("builder")
        )
        runtime = ImageSpec.from_registry("python:3.12", pin_digest=False).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=builder)]
        )

        context_dir, dockerfile = runtime._prepare_build_context()
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert f"--mount=type=bind,source={staged[0]},target=/build/uv.lock" in dockerfile
            assert "--mount=type=bind,from=builder,target=/assets" in dockerfile
            assert (Path(context_dir) / staged[0]).read_text() == "lock = 1\n"
        finally:
            cleanup_build_context(context_dir)

    def test_target_stage_stages_reachable_copy_sources(self, tmp_path: Path) -> None:
        sources = {}
        for name in ("ancestor", "selected"):
            source = tmp_path / f"{name}.txt"
            source.write_text(f"{name}\n")
            sources[name] = source
        ancestor = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy(str(sources["ancestor"]), "/ancestor.txt")
            .with_stage("base")
        )
        builder = (
            ImageSpec.from_stage(ancestor)
            .copy(str(sources["selected"]), "/selected.txt")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder, "/out", "/out")
            .copy(
                str(tmp_path / "unreachable.txt"),
                "/unreachable.txt",
                content_hash="sha256:unreachable",
            )
        )

        context_dir, dockerfile = runtime._prepare_build_context(target_stage="builder")
        try:
            copies = _copy_targets(dockerfile)
            assert set(copies) == {"/ancestor.txt", "/selected.txt"}
            assert len(_staged_file_entries(context_dir)) == 2
            for name in ("ancestor", "selected"):
                staged_source = copies[f"/{name}.txt"]
                assert (Path(context_dir) / staged_source).read_text() == f"{name}\n"
            assert "unreachable" not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_target_stage_stages_only_reachable_sources(self, tmp_path: Path) -> None:
        ancestor_lock = tmp_path / "ancestor.lock"
        ancestor_lock.write_text("ancestor\n")
        selected_lock = tmp_path / "selected.lock"
        selected_lock.write_text("selected\n")
        unreachable_lock = tmp_path / "unreachable.lock"
        unreachable_lock.write_text("unreachable\n")
        ancestor = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .run_commands(
                "cat /build/ancestor.lock",
                mounts=[BindMount("/build/ancestor.lock", source=str(ancestor_lock))],
            )
            .with_stage("base")
        )
        builder = (
            ImageSpec.from_stage(ancestor)
            .run_commands(
                "cat /build/selected.lock",
                mounts=[BindMount("/build/selected.lock", source=str(selected_lock))],
            )
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy_from_stage(builder, "/app", "/app")
            .run_commands(
                "cat /build/unreachable.lock",
                mounts=[BindMount("/build/unreachable.lock", source=str(unreachable_lock))],
            )
        )

        context_dir, dockerfile = runtime._prepare_build_context(target_stage="builder")
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 2
            for target, expected in (
                ("/build/ancestor.lock", "ancestor\n"),
                ("/build/selected.lock", "selected\n"),
            ):
                mount = next(line for line in dockerfile.splitlines() if f"target={target}" in line)
                source = re.search(r"--mount=type=bind,source=([^,]+)", mount)
                assert source is not None
                assert source.group(1) in staged
                assert (Path(context_dir) / source.group(1)).read_text() == expected
            assert "unreachable.lock" not in dockerfile
            from_lines = [line for line in dockerfile.splitlines() if line.startswith("FROM ")]
            assert from_lines == [
                "FROM python:3.12-slim AS base",
                "FROM base AS builder",
            ]
        finally:
            cleanup_build_context(context_dir)

        untargeted_dir, _ = runtime._prepare_build_context()
        try:
            # The runtime source is staged once the runtime stage is reachable.
            assert len(_staged_file_entries(untargeted_dir)) == 3
        finally:
            cleanup_build_context(untargeted_dir)


class TestStagedContextCleanup:
    @pytest.mark.asyncio
    async def test_build_removes_staged_context(self, tmp_path: Path) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        before = _leaked_context_dirs()

        await spec.build("warden/test", client=client, backend=AsyncMock())

        assert _leaked_context_dirs() == before

    @pytest.mark.asyncio
    async def test_build_removes_staged_context_on_failure(self, tmp_path: Path) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = RuntimeError("boom")
        before = _leaked_context_dirs()

        saved_path: str | None = None
        try:
            with pytest.raises(BuildError) as exc_info:
                await spec.build("warden/test", client=client, backend=backend)
            saved_path = exc_info.value.dockerfile_path
        finally:
            if saved_path is not None:
                await asyncio.to_thread(Path(saved_path).unlink, missing_ok=True)

        assert _leaked_context_dirs() == before

    @pytest.mark.asyncio
    async def test_build_removes_staged_context_on_missing_tool(self, tmp_path: Path) -> None:
        """MissingToolError/BuildError re-raise ahead of the generic handler.

        That is a separate exit from ``build()``, so it needs its own proof that
        the staged sources are still cleaned up.
        """
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")
        client = MagicMock()
        client.images.get.side_effect = ImageNotFound("not found")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        backend = AsyncMock()
        backend.solve_and_export.side_effect = MissingToolError("no buildah")
        before = _leaked_context_dirs()

        with pytest.raises(MissingToolError):
            await spec.build("warden/test", client=client, backend=backend)

        assert _leaked_context_dirs() == before

    @pytest.mark.parametrize("raw_path", [".", ""], ids=["dot", "empty"])
    def test_cleanup_build_context_refuses_cwd_and_empty_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw_path: str
    ) -> None:
        sentinel = tmp_path / "sentinel.txt"
        sentinel.write_text("keep\n")
        monkeypatch.chdir(tmp_path)

        cleanup_build_context(raw_path)

        assert tmp_path.is_dir()
        assert sentinel.read_text() == "keep\n"

    def test_cleanup_build_context_preserves_unprefixed_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        other_dir = tmp_path / "other-dir"
        other_dir.mkdir()
        sentinel = other_dir / "keep.txt"
        sentinel.write_text("keep\n")

        cleanup_build_context(str(other_dir))

        assert other_dir.is_dir()
        assert sentinel.read_text() == "keep\n"

    def test_cleanup_build_context_preserves_prefixed_symlink_and_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        target_dir = tmp_path / "real-target"
        target_dir.mkdir()
        sentinel = target_dir / "keep.txt"
        sentinel.write_text("keep\n")
        symlink_path = tmp_path / f"{_CONTEXT_PREFIX}link"
        symlink_path.symlink_to(target_dir, target_is_directory=True)

        cleanup_build_context(str(symlink_path))

        assert symlink_path.is_symlink()
        assert target_dir.is_dir()
        assert sentinel.read_text() == "keep\n"

    def test_cleanup_build_context_removes_staged_context_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        staged_dir = tmp_path / f"{_CONTEXT_PREFIX}abc"
        staged_dir.mkdir()
        (staged_dir / "Dockerfile").write_text("FROM scratch\n")

        cleanup_build_context(str(staged_dir))

        assert not staged_dir.exists()


class TestStagedContextDuplicateSources:
    def test_same_source_copied_twice_stages_once_and_rewrites_both(self, tmp_path: Path) -> None:
        """One source, two destinations: staged once, both COPY lines rewritten.

        Previously the second ``copytree`` hit the already-staged name and
        raised ``FileExistsError``, failing the build outright.
        """
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "mod.py").write_text("x = 1\n")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(src), "/a")
            .copy(str(src), "/b")
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            # Both destinations must be served from the one staged copy, and it
            # must carry the real contents — not merely exist.
            targets = _copy_targets(dockerfile)
            assert targets["/a"] == staged[0]
            assert targets["/b"] == staged[0]
            # No COPY instruction may still point at the host path (the ``# copy(...)``
            # provenance comment legitimately keeps it).
            assert f"COPY {src}" not in dockerfile
            assert (Path(context_dir) / staged[0] / "mod.py").read_text() == "x = 1\n"
            # The context Dockerfile on disk must match what the backend is told.
            assert (Path(context_dir) / "Dockerfile").read_text() == dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_distinct_sources_sharing_a_basename_stay_separate(self, tmp_path: Path) -> None:
        """Same basename, different parents: two staged copies, no clobbering."""
        first = tmp_path / "one" / "pkg"
        second = tmp_path / "two" / "pkg"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        (first / "mod.py").write_text("first\n")
        (second / "mod.py").write_text("second\n")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(first), "/a")
            .copy(str(second), "/b")
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/a"] != targets["/b"]
            assert _staged_entries(context_dir) == sorted({targets["/a"], targets["/b"]})
            assert (Path(context_dir) / targets["/a"] / "mod.py").read_text() == "first\n"
            assert (Path(context_dir) / targets["/b"] / "mod.py").read_text() == "second\n"
        finally:
            cleanup_build_context(context_dir)

    def test_identical_content_sources_sharing_a_basename_get_distinct_stable_names(
        self, tmp_path: Path
    ) -> None:
        """Duplicate-content fallbacks stay distinct and independent of their host parents."""

        def make_spec(root: Path) -> ImageSpec:
            sources: list[str] = []
            for number in range(12):
                payload = root / f"copy-{number:02d}" / "payload.txt"
                payload.parent.mkdir(parents=True)
                payload.write_text("same-bytes\n", encoding="utf-8")
                os.chmod(payload, 0o644)
                sources.append(str(payload))
            return ImageSpec.from_registry("python:3.12", pin_digest=False).copy(sources, "/app/")

        first_spec = make_spec(tmp_path / "first")
        second_spec = make_spec(tmp_path / "second")
        first_context, first_dockerfile = first_spec._prepare_build_context()
        second_context, second_dockerfile = second_spec._prepare_build_context()
        try:
            targets = _copy_targets(first_dockerfile)["/app/"].split(" ")
            assert len(targets) == 12
            assert len(set(targets)) == 12
            for target in targets:
                assert target.endswith("/payload.txt")
                assert (Path(first_context) / target).read_text(encoding="utf-8") == (
                    "same-bytes\n"
                )
            assert [line for line in first_dockerfile.splitlines() if line.startswith("COPY ")] == [
                line for line in second_dockerfile.splitlines() if line.startswith("COPY ")
            ]
        finally:
            cleanup_build_context(first_context)
            cleanup_build_context(second_context)

    def test_duplicate_content_across_multi_source_layers_keeps_name_work_linear(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A layer's combined digest does not restart a shared payload's duplicate cursor.

        An auto-hashed source names itself by its own digest, so identical
        payloads in different multi-source layers share one name sequence even
        though each layer hashes to a different combined digest. A cursor split by
        that combined digest would rescan every earlier index per layer, spending
        ``1 + 2 + ... + layer_count`` candidate hashes on ``layer_count`` payloads.
        """
        from containerspec import _build
        from containerspec._staging import staged_name
        from containerspec.layers import Copy

        name_calls: MagicMock = MagicMock(wraps=_build.staged_name)
        monkeypatch.setattr(_build, "staged_name", name_calls)
        layer_count = 8
        source_count = 2 * layer_count
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        for index in range(layer_count):
            layer_dir = tmp_path / f"layer-{index}"
            layer_dir.mkdir()
            payload = layer_dir / "payload.txt"
            payload.write_text("same\n", encoding="utf-8")
            sibling = layer_dir / "sibling.txt"
            sibling.write_text(f"sibling {index}\n", encoding="utf-8")
            spec = spec.copy([str(payload), str(sibling)], f"/layer-{index}/")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            payload_targets = [
                targets[f"/layer-{index}/"].split()[0] for index in range(layer_count)
            ]
            expected_payload_targets = []
            for index in range(layer_count):
                layer = spec.layers[index]
                assert isinstance(layer, Copy)
                expected_payload_targets.append(
                    staged_name(
                        str(tmp_path / f"layer-{index}" / "payload.txt"),
                        basename="payload.txt",
                        src_hash=layer.src_hashes[0],
                        content_hash=layer.content_hash,
                        duplicate_index=index,
                    )
                )
            assert payload_targets == expected_payload_targets
            for target in payload_targets:
                assert target.endswith("/payload.txt")
                assert (Path(context_dir) / target).read_text(encoding="utf-8") == "same\n"
            # Emitted names are unchanged by the cursor, so the resumption only
            # shows up as work: one candidate per source plus at most one fresh
            # candidate when resuming a shared payload.
            assert name_calls.call_count >= source_count
            assert name_calls.call_count <= 2 * source_count
        finally:
            cleanup_build_context(context_dir)

    def test_interleaved_fallback_sources_keep_deterministic_duplicate_names(
        self, tmp_path: Path
    ) -> None:
        """Interleaving source identities does not change each identity's duplicate sequence."""
        from containerspec._staging import staged_name
        from containerspec.layers import Copy

        root = tmp_path / "sources"

        def write_source(relative: str, *, directory: bool = False, payload: str = "same\n") -> str:
            path = root / relative
            if directory:
                path.mkdir(parents=True)
                (path / "payload.txt").write_text(payload, encoding="utf-8")
                (path / "ignored.pyc").write_text("ignored\n", encoding="utf-8")
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(payload, encoding="utf-8")
            return str(path)

        requests = [
            (write_source("one/payload.txt"), None, (), 0),
            (write_source("four/other.txt"), None, (), 0),
            (write_source("two/payload.txt"), None, (), 1),
            (write_source("one/pkg", directory=True), None, (), 0),
            (write_source("explicit-one/payload.txt"), "sha256:explicit", (), 0),
            (write_source("three/payload.txt"), None, (), 2),
            (write_source("two/other", directory=True), None, (), 1),
            (write_source("explicit-two/payload.txt"), "sha256:explicit", (), 1),
            (write_source("ignored-one/pkg", directory=True), None, ("*.pyc",), 0),
            (write_source("ignored-two/other", directory=True), None, ("*.pyc",), 1),
            (write_source("five/payload.txt", payload="different\n"), None, (), 0),
        ]
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False)
        for index, (source, content_hash, ignore, _duplicate_index) in enumerate(requests):
            spec = spec.copy(source, f"/{index:02d}/", content_hash=content_hash, ignore=ignore)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert len(spec.layers) == len(requests)
            for index, (request, layer) in enumerate(zip(requests, spec.layers, strict=True)):
                source, _content_hash, _ignore, duplicate_index = request
                assert isinstance(layer, Copy)
                expected = staged_name(
                    source,
                    basename=Path(source).name,
                    is_dir=Path(source).is_dir(),
                    src_hash=layer.src_hashes[0] if layer.auto_hashed else None,
                    content_hash=layer.content_hash,
                    ignore=layer.ignore,
                    duplicate_index=duplicate_index,
                )
                assert targets[f"/{index:02d}/"] == expected
                assert (Path(context_dir) / expected).exists()
        finally:
            cleanup_build_context(context_dir)

    def test_trailing_separator_source_is_staged_and_rewritten(self, tmp_path: Path) -> None:
        """``copy("pkg/", ...)`` stages directly at ``ctx_<sha256>`` just like ``copy("pkg", ...)``."""
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "mod.py").write_text("x = 1\n")
        with_sep = f"{src}/"
        spec_plain = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(src), "/a")
        spec_sep = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(with_sep, "/a")

        ctx_plain, df_plain = spec_plain._prepare_build_context()
        ctx_sep, df_sep = spec_sep._prepare_build_context()
        try:
            staged = _staged_entries(ctx_sep)
            target = _copy_targets(df_sep)["/a"]
            assert staged == [target]
            assert "/" not in target
            assert target == _copy_targets(df_plain)["/a"]
            assert (Path(ctx_sep) / target / "mod.py").read_text() == "x = 1\n"
        finally:
            cleanup_build_context(ctx_plain)
            cleanup_build_context(ctx_sep)

    def test_multi_source_and_chown_and_transitive_stage_rewriting(self, tmp_path: Path) -> None:
        """Multi-source COPY, --chown, and transitive stage Copy layers are all staged cleanly."""
        f1 = tmp_path / "pyproject.toml"
        f2 = tmp_path / "uv.lock"
        f3 = tmp_path / "stage_file.txt"
        f1.write_text("name = 'demo'\n")
        f2.write_text("lock = 1\n")
        f3.write_text("stage\n")

        stage_a = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy(str(f3), "/stage/stage_file.txt", chown="1000:1000")
            .with_stage("stage_a")
        )
        stage_b = (
            ImageSpec.from_stage(stage_a)
            .copy([str(f1), str(f2)], "/app/", chown="app:app")
            .with_stage("stage_b")
        )
        runtime = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy_from_stage(stage_b, "/app/", "/app/", chown="app:app")
            .copy_from_image("ghcr.io/astral-sh/uv:latest", ["/uv", "/uvx"], "/bin/")
        )

        context_dir, dockerfile = runtime._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 3
            assert f"COPY --chown=1000:1000 {f3}" not in dockerfile
            assert f"COPY --chown=app:app {f1}" not in dockerfile
            assert "COPY --chown=1000:1000 ctx_" in dockerfile
            assert "COPY --chown=app:app ctx_" in dockerfile
            # External and stage copies must never be rewritten
            assert "COPY --from=stage_b --chown=app:app /app/ /app/" in dockerfile
            assert "COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/" in dockerfile
        finally:
            cleanup_build_context(context_dir)


class TestStagedContextLiteralGlobSource:
    def test_bracket_filename_is_staged_verbatim_and_referenced_escaped(
        self, tmp_path: Path
    ) -> None:
        """Docker must read the staged literal filename literally, not as a class."""
        src = tmp_path / "artifact[1].whl"
        src.write_bytes(b"wheel-bytes")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(src), "/app/")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_file_entries(context_dir)
            assert len(staged) == 1
            assert staged[0].endswith("/artifact[1].whl")
            assert _copy_targets(dockerfile)["/app/"] == staged[0].replace("[", "[[]")
            assert (Path(context_dir) / staged[0]).read_bytes() == b"wheel-bytes"
        finally:
            cleanup_build_context(context_dir)

    def test_multi_source_copy_escapes_each_literal_glob_filename(self, tmp_path: Path) -> None:
        filenames = ("artifact[1].whl", "wheel*.whl", "package?.whl", "weird[*]?.txt", "uv.lock")
        sources = [tmp_path / name for name in filenames]
        for source in sources:
            source.write_bytes(b"source-bytes")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(source) for source in sources], "/app/"
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            referenced = _copy_targets(dockerfile)["/app/"].split(" ")
            assert [Path(token).name for token in referenced] == [
                "artifact[[]1].whl",
                "wheel[\\\\*].whl",
                "package[\\\\?].whl",
                "weird[[][\\\\*]][\\\\?].txt",
                "uv.lock",
            ]
            assert sorted(
                Path(token).parent / name for token, name in zip(referenced, filenames, strict=True)
            ) == [Path(entry) for entry in _staged_file_entries(context_dir)]
            for token, filename in zip(referenced, filenames, strict=True):
                staged = Path(context_dir) / Path(token).parent / filename
                assert staged.read_bytes() == b"source-bytes"
        finally:
            cleanup_build_context(context_dir)


class TestStagedContextSymlinksAndIntegrity:
    def test_intra_tree_symlinks_are_staged_verbatim(self, tmp_path: Path) -> None:
        """Intra-tree relative links stay links, including through directory aliases."""
        root = tmp_path / "tree"
        (root / "sub").mkdir(parents=True)
        (root / "target.txt").write_text("hello\n")
        (root / "sub" / "nested.txt").write_text("nested\n")
        (root / "link.txt").symlink_to("target.txt")
        (root / "sub" / "up.txt").symlink_to("../target.txt")
        (root / "alias").symlink_to("sub")
        (root / "through-alias.txt").symlink_to("alias/nested.txt")
        (root / "alias-parent.txt").symlink_to("alias/../target.txt")
        (root / "loop").symlink_to(".")
        (root / "dangling.txt").symlink_to("missing.txt")
        (root / "ping").symlink_to("pong")
        (root / "pong").symlink_to("ping")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(root), "/app")
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert os.readlink(staged_root / "link.txt") == "target.txt"
            assert os.readlink(staged_root / "sub" / "up.txt") == "../target.txt"
            assert os.readlink(staged_root / "through-alias.txt") == "alias/nested.txt"
            assert os.readlink(staged_root / "alias-parent.txt") == "alias/../target.txt"
            assert os.readlink(staged_root / "loop") == "."
            assert os.readlink(staged_root / "dangling.txt") == "missing.txt"
            assert os.readlink(staged_root / "ping") == "pong"
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.parametrize("target_exists", [True, False], ids=["valid-target", "dangling"])
    def test_symlinked_source_root_rejected_at_staging(
        self, tmp_path: Path, target_exists: bool
    ) -> None:
        """An explicit content_hash= source must still be staged, so a link root fails."""
        target = tmp_path / "app.py"
        if target_exists:
            target.write_text("print(1)\n")
        link = tmp_path / "link.py"
        link.symlink_to("app.py")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(link), "/app/app.py", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="is a symlink"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_special_file_source_is_rejected_before_copy_with_explicit_hash(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit hash must not let a FIFO source reach a blocking file copy."""
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(pipe), "/app/pipe", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        def fail_if_copied(*args: object, **kwargs: object) -> None:
            raise AssertionError("a special file source must be rejected before copy2")

        monkeypatch.setattr(shutil, "copy2", fail_if_copied)
        with pytest.raises(
            ValueError, match="Unsupported file type for copy\\(\\) staging"
        ) as exc_info:
            spec._prepare_build_context()

        assert not isinstance(exc_info.value, SpecValidationError)
        assert _leaked_context_dirs() == before

    def test_symlink_added_after_selection_is_not_staged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The membership filter excludes an unvalidated link added before copying."""
        (tmp_path / "outside.txt").write_text("outside\n")
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("x = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(root), "/app", content_hash="sha256:abc"
        )
        real_copytree = shutil.copytree

        def copy_with_late_link(
            src: Path,
            dst: Path,
            *,
            symlinks: bool,
            ignore: Callable[[str, list[str]], set[str]],
            dirs_exist_ok: bool = False,
        ) -> Path:
            (root / "late-link").symlink_to("../outside.txt")
            return real_copytree(
                src, dst, symlinks=symlinks, ignore=ignore, dirs_exist_ok=dirs_exist_ok
            )

        monkeypatch.setattr(shutil, "copytree", copy_with_late_link)
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert (staged_root / "app.py").read_text() == "x = 1\n"
            assert not os.path.lexists(staged_root / "late-link")
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.parametrize(
        "content_hash",
        [
            pytest.param("sha256:abc", id="explicit-hash"),
            pytest.param(None, id="auto-hashed"),
        ],
    )
    def test_selected_file_replaced_with_escaping_symlink_before_copy_is_rejected(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, content_hash: str | None
    ) -> None:
        """Post-copy symlink validation rejects escaping links materialized during staging."""
        (tmp_path / "outside.txt").write_text("host secret\n")
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("x = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(root), "/app", content_hash=content_hash
        )
        real_copytree = shutil.copytree

        def copytree_after_replacement(
            src: Path,
            dst: Path,
            *,
            symlinks: bool,
            ignore: Callable[[str, list[str]], set[str]],
            dirs_exist_ok: bool = False,
        ) -> Path:
            (root / "app.py").unlink()
            (root / "app.py").symlink_to("../outside.txt")
            return real_copytree(
                src, dst, symlinks=symlinks, ignore=ignore, dirs_exist_ok=dirs_exist_ok
            )

        monkeypatch.setattr(shutil, "copytree", copytree_after_replacement)
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_over_staged_excluded_file_fails_staged_reverification(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Staged verification hashes every staged byte without re-applying ignore rules."""
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("x = 1\n")
        (root / "leak.secret").write_text("top-secret\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(root), "/app", ignore=["*.secret"]
        )
        real_copytree = shutil.copytree

        def copytree_including_excluded(
            src: Path,
            dst: Path,
            *,
            symlinks: bool,
            ignore: Callable[[str, list[str]], set[str]],
            dirs_exist_ok: bool = False,
        ) -> Path:
            staged_dir = real_copytree(
                src, dst, symlinks=symlinks, ignore=ignore, dirs_exist_ok=dirs_exist_ok
            )
            (Path(staged_dir) / "leak.secret").write_text("top-secret\n")
            return staged_dir

        monkeypatch.setattr(shutil, "copytree", copytree_including_excluded)
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.parametrize(
        ("links", "link_rel", "target"),
        [
            pytest.param({}, "link.txt", "/etc/hostname", id="absolute-target"),
            pytest.param({}, "link.txt", "../outside.txt", id="parent-escape"),
            pytest.param({}, "sub/link.txt", "../../sub/target.txt", id="escape-and-reenter"),
            pytest.param(
                {"a": "."}, "link.txt", "a/../tree/target.txt", id="dot-symlink-walks-above"
            ),
            pytest.param(
                {"sub/a": ".."},
                "sub/link.txt",
                "a/../tree/target.txt",
                id="nested-parent-symlink-walks-above",
            ),
        ],
    )
    def test_escaping_symlink_rejected_at_staging(
        self, tmp_path: Path, links: dict[str, str], link_rel: str, target: str
    ) -> None:
        """content_hash= skips construction-time hashing, never containment validation."""
        tree = tmp_path / "tree"
        (tree / "sub").mkdir(parents=True)
        (tree / "target.txt").write_text("inside\n")
        (tmp_path / "outside.txt").write_text("outside\n")
        for relative, link_target in links.items():
            (tree / relative).symlink_to(link_target)
        (tree / link_rel).symlink_to(target)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tree), "/app", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree") as exc_info:
            spec._prepare_build_context()

        assert str(tmp_path / "tree") in str(exc_info.value)
        assert _leaked_context_dirs() == before

    def test_interrupted_staging_cleans_up_context_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """BaseException interruptions during staging must not leak temp context directories."""
        src = tmp_path / "app"
        src.mkdir()
        (src / "main.py").write_text("print(1)\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(src), "/app")

        before = _leaked_context_dirs()

        def _interrupt(*args: object, **kwargs: object) -> None:
            raise KeyboardInterrupt

        with monkeypatch.context() as mp:
            mp.setattr(shutil, "copytree", _interrupt)
            with pytest.raises(KeyboardInterrupt):
                spec._prepare_build_context()

        leaked = _leaked_context_dirs() - before
        for path in leaked:
            cleanup_build_context(str(path))
        assert not leaked

    def test_mutated_source_after_spec_construction_raises_with_both_digests(
        self, tmp_path: Path
    ) -> None:
        """Mutating an auto-hashed source before staging fails loudly and cleans up."""
        src = tmp_path / "app.py"
        src.write_text("v = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        expected_prefix = spec.layers[0].content_hash[:16]  # type: ignore[union-attr]
        src.write_text("v = 2\n")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction") as exc_info:
            spec._prepare_build_context()

        msg = str(exc_info.value)
        assert f"expected {expected_prefix}" in msg
        assert "got " in msg
        assert _leaked_context_dirs() == before

    def test_deleted_auto_hashed_source_before_staging_raises_file_not_found(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("v = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        src.unlink()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

    def test_missing_explicit_hash_source_still_renders_then_fails_at_staging(
        self, tmp_path: Path
    ) -> None:
        """Rendering with content_hash= stays disk-free; build() needs a real source."""
        missing = tmp_path / "artifact.tar"
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(missing), "/app/artifact.tar", content_hash="sha256:abc"
        )
        assert f"COPY {missing} /app/artifact.tar" in spec.to_dockerfile()
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_partially_missing_multi_source_copy_fails_at_staging(self, tmp_path: Path) -> None:
        """One present source must not mask another missing source in the same COPY."""
        present = tmp_path / "pyproject.toml"
        present.write_text("name = 'demo'\n")
        missing = tmp_path / "uv.lock"
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(present), str(missing)], "/app/", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError, match=re.escape(str(missing))):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_source_path_through_a_file_fails_at_staging(self, tmp_path: Path) -> None:
        """A path shaped like ``file/child`` reports the missing source, not a raw OS error."""
        not_a_dir = tmp_path / "app.py"
        not_a_dir.write_text("print(1)\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            f"{not_a_dir}/nested.txt", "/app/nested.txt", content_hash="sha256:abc"
        )

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

    def test_escaping_symlink_added_after_construction_is_reported_by_source_path(
        self, tmp_path: Path
    ) -> None:
        """A mutated tree fails closed naming the user's link, not a temp context path."""
        tree = tmp_path / "tree"
        tree.mkdir()
        (tree / "app.py").write_text("x = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(tree), "/app")
        (tmp_path / "outside.txt").write_text("outside\n")
        (tree / "leak.txt").symlink_to("../outside.txt")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree") as exc_info:
            spec._prepare_build_context()

        assert str(tree / "leak.txt") in str(exc_info.value)
        assert _leaked_context_dirs() == before

    def test_empty_explicit_content_hash_still_stages_local_path(self, tmp_path: Path) -> None:
        src = tmp_path / "data.txt"
        src.write_text("hello\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/data.txt", content_hash=""
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert context_dir != "."
            targets = _copy_targets(dockerfile)
            assert targets["/app/data.txt"].startswith("ctx_")
            assert (Path(context_dir) / targets["/app/data.txt"]).read_text() == "hello\n"
        finally:
            cleanup_build_context(context_dir)


class TestMultiSourceStagedReverification:
    """Staged re-verification must frame sources exactly as construction-time hashing did."""

    def _spec(self, tmp_path: Path) -> tuple[ImageSpec, Path, Path, Path]:
        run = tmp_path / "run"
        first_tree = run / "pkg"
        second_tree = run / "tree"
        first_tree.mkdir(parents=True)
        second_tree.mkdir()
        (first_tree / "mod.py").write_text("x = 1\n")
        (second_tree / "mod.py").write_text("x = 1\n")
        lock = run / "uv.lock"
        lock.write_text("version = 1\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(first_tree), str(second_tree), str(lock)], "/app/"
        )
        return spec, first_tree, second_tree, lock

    def test_relocated_multi_source_copy_reverifies_and_stages_each_source(
        self, tmp_path: Path
    ) -> None:
        """Two identically-named trees plus a file re-verify although they share an identity."""
        spec, first_tree, second_tree, lock = self._spec(tmp_path)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            _, *staged_sources, dest = next(
                line for line in dockerfile.splitlines() if line.startswith("COPY ")
            ).split(" ")
            assert dest == "/app/"
            assert len(staged_sources) == 3
            staged = [Path(context_dir) / source for source in staged_sources]
            assert (staged[0] / "mod.py").read_text() == (first_tree / "mod.py").read_text()
            assert (staged[1] / "mod.py").read_text() == (second_tree / "mod.py").read_text()
            assert staged[2].read_text() == lock.read_text()
        finally:
            cleanup_build_context(context_dir)

    def test_mutated_multi_source_member_fails_reverification(self, tmp_path: Path) -> None:
        """A tree that changed after construction must fail re-verification and clean up."""
        spec, first_tree, _, _ = self._spec(tmp_path)
        (first_tree / "mod.py").write_text("x = 2\n")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_multi_source_file_replaced_by_directory_fails_reverification(
        self, tmp_path: Path
    ) -> None:
        """Source kind participates in identity even when the caller's path is unchanged."""
        spec, _, _, lock = self._spec(tmp_path)
        lock.unlink()
        lock.mkdir()
        (lock / "uv.lock").write_text("version = 1\n")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before


class TestStagedContextIgnore:
    def test_relative_source_with_ignore_and_symlink_stages_from_caller_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The documented relative-path form uses the same root for walking and copying."""
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("print(1)\n")
        (root / "cache.pyc").write_bytes(b"cache")
        (root / "target.txt").write_text("target\n")
        (root / "link.txt").symlink_to("target.txt")
        monkeypatch.chdir(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "./tree", "/app", ignore=["*.pyc"]
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert (staged_root / "app.py").read_text() == "print(1)\n"
            assert os.readlink(staged_root / "link.txt") == "target.txt"
            assert not (staged_root / "cache.pyc").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_ignored_escaping_symlink_is_not_validated(self, tmp_path: Path) -> None:
        """ignore= runs before containment, so an excluded escaping link cannot break a copy."""
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("print(1)\n")
        (tmp_path / "outside.txt").write_text("outside\n")
        (root / "leak.txt").symlink_to("../outside.txt")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(root), "/app", ignore=["leak.txt"]
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert (staged_root / "app.py").read_text() == "print(1)\n"
            assert not os.path.lexists(staged_root / "leak.txt")
        finally:
            cleanup_build_context(context_dir)

    def test_staged_context_excludes_ignored_files_and_dirs(self, tmp_path: Path) -> None:
        src = tmp_path / "app"
        (src / "pkg" / "__pycache__").mkdir(parents=True)
        (src / "node_modules" / "dep").mkdir(parents=True)
        (src / "build").mkdir()
        (src / "main.py").write_text("print('main')\n")
        (src / "pkg" / "mod.py").write_text("x = 1\n")
        (src / "pkg" / "__pycache__" / "mod.pyc").write_bytes(b"pyc")
        (src / "stray.pyc").write_bytes(b"pyc")
        (src / "node_modules" / "dep" / "index.js").write_text("1\n")
        (src / "build" / "out.bin").write_bytes(b"bin")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src),
            "/app",
            ignore=["__pycache__", "*.pyc", "node_modules/", "build/out.bin"],
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            staged_root = Path(context_dir) / targets["/app"]
            assert (staged_root / "main.py").read_text() == "print('main')\n"
            assert (staged_root / "pkg" / "mod.py").read_text() == "x = 1\n"
            assert not (staged_root / "pkg" / "__pycache__").exists()
            assert not (staged_root / "stray.pyc").exists()
            assert not (staged_root / "node_modules").exists()
            assert (staged_root / "build").is_dir()
            assert not (staged_root / "build" / "out.bin").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_same_source_with_different_ignore_patterns_stages_separately(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "keep.py").write_text("keep = 1\n")
        (src / "cache.pyc").write_bytes(b"pyc")
        (src / "README.md").write_text("# readme\n")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(src), "/no_pyc", ignore=["*.pyc"])
            .copy(str(src), "/no_md", ignore=["*.md"])
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/no_pyc"] != targets["/no_md"]
            assert _staged_entries(context_dir) == sorted({targets["/no_pyc"], targets["/no_md"]})

            no_pyc_dir = Path(context_dir) / targets["/no_pyc"]
            assert (no_pyc_dir / "keep.py").exists()
            assert (no_pyc_dir / "README.md").exists()
            assert not (no_pyc_dir / "cache.pyc").exists()

            no_md_dir = Path(context_dir) / targets["/no_md"]
            assert (no_md_dir / "keep.py").exists()
            assert (no_md_dir / "cache.pyc").exists()
            assert not (no_md_dir / "README.md").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_same_source_with_same_ignore_patterns_stages_once(self, tmp_path: Path) -> None:
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "keep.py").write_text("keep = 1\n")
        (src / "skip.pyc").write_bytes(b"pyc")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(src), "/a", ignore=["*.pyc"])
            .copy(str(src), "/b", ignore=["*.pyc"])
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            targets = _copy_targets(dockerfile)
            assert targets["/a"] == staged[0]
            assert targets["/b"] == staged[0]
            assert not (Path(context_dir) / staged[0] / "skip.pyc").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_same_source_copied_to_multiple_destinations_stages_once_and_rewrites_all(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "keep.py").write_text("keep = 1\n")
        (src / "skip.pyc").write_bytes(b"pyc")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(src), "/a", ignore=["*.pyc"])
            .copy(str(src), "/b", ignore=["*.pyc"])
            .copy(str(src), "/c", ignore=["*.pyc"])
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            targets = _copy_targets(dockerfile)
            assert targets["/a"] == targets["/b"] == targets["/c"] == staged[0]
            assert (Path(context_dir) / staged[0] / "keep.py").read_text() == "keep = 1\n"
            assert not (Path(context_dir) / staged[0] / "skip.pyc").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_cached_staged_hash_still_rejects_mismatched_second_layer(self, tmp_path: Path) -> None:
        """A cached staged hash must still be checked against every layer's expected hash."""
        src = tmp_path / "pkg"
        src.mkdir()
        mod = src / "mod.py"
        mod.write_text("v = 1\n")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/a", ignore=["*.pyc"]
        )
        # Mutate between the two copy() calls so layer 2 records a distinct expected hash.
        mod.write_text("v = 2\n")
        spec = spec.copy(str(src), "/b", ignore=["*.pyc"])
        # Restore v1 on disk so layer 1 succeeds and populates the staged-hash cache,
        # forcing layer 2 to validate its expected hash against the cached digest.
        mod.write_text("v = 1\n")

        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction") as exc_info:
            spec._prepare_build_context()

        assert not isinstance(exc_info.value, SpecValidationError)
        assert _leaked_context_dirs() == before

    def test_explicit_hash_single_file_with_ignore_fails_at_staging(self, tmp_path: Path) -> None:
        pyc = tmp_path / "cache.pyc"
        pyc.write_bytes(b"pyc")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(pyc), "/app/cache.pyc", content_hash="sha256:abc", ignore=["*.pyc"]
        )
        before = _leaked_context_dirs()

        with pytest.raises(SpecValidationError, match="apply only to directory sources"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_special_file_with_ignore_fails_at_staging_with_the_same_error(
        self, tmp_path: Path
    ) -> None:
        """Hashing and staging reject a non-directory special file identically."""
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(pipe), "/app/pipe", content_hash="sha256:abc", ignore=["*.tmp"]
        )

        with pytest.raises(SpecValidationError, match="apply only to directory sources"):
            spec._prepare_build_context()

    def test_mixed_directory_and_file_with_ignore_stages_dir_filtered_and_file_verbatim(
        self, tmp_path: Path
    ) -> None:
        src_dir = tmp_path / "src_dir"
        src_dir.mkdir()
        (src_dir / "keep.py").write_text("x = 1\n")
        (src_dir / "drop.pyc").write_bytes(b"pyc")
        readme = tmp_path / "README.md"
        readme.write_text("# docs\n")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(src_dir), str(readme)], "/app/", ignore=["*.pyc"]
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            copy_line = next(line for line in dockerfile.splitlines() if line.startswith("COPY "))
            _, staged_dir_rel, staged_readme_rel, dest = copy_line.split(" ")
            assert dest == "/app/"
            staged_dir = Path(context_dir) / staged_dir_rel
            assert (staged_dir / "keep.py").read_text() == "x = 1\n"
            assert not (staged_dir / "drop.pyc").exists()
            assert (Path(context_dir) / staged_readme_rel).read_text() == "# docs\n"
        finally:
            cleanup_build_context(context_dir)

    def test_prepare_build_context_emits_staging_telemetry(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        src_dir = tmp_path / "pkg"
        src_dir.mkdir()
        (src_dir / "mod.py").write_text("x = 1\n")
        readme = tmp_path / "README.md"
        readme.write_text("# hi\n")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy([str(src_dir), str(readme)], "/app/")
            .copy(str(src_dir), "/backup")
        )

        ticks = iter([10.0, 10.025])
        monkeypatch.setattr(time, "monotonic", lambda: next(ticks))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            context_dir, _ = spec._prepare_build_context()
        try:
            start_records = [
                rec for rec in caplog.records if rec.message == "containerspec.staging.start"
            ]
            complete_records = [
                rec for rec in caplog.records if rec.message == "containerspec.staging.complete"
            ]
            assert len(start_records) == 1
            assert len(complete_records) == 1

            start = start_records[0]
            assert getattr(start, "layer_count", None) == 2
            assert getattr(start, "source_count", None) == 3

            complete = complete_records[0]
            assert getattr(complete, "layer_count", None) == 2
            assert getattr(complete, "staged_count", None) == 2
            assert getattr(complete, "elapsed_seconds", None) == 0.025
        finally:
            cleanup_build_context(context_dir)

    def test_staged_name_with_ignore_differs_from_plain(self) -> None:
        from containerspec._staging import staged_name

        plain = staged_name("./src", basename="src")
        filtered = staged_name("./src", basename="src", ignore=("*.pyc",))
        other = staged_name("./src", basename="src", ignore=("*.log",))
        assert plain != filtered
        assert filtered != other
        assert filtered.endswith("/src")

        dir_plain = staged_name("./src", basename="src", is_dir=True, src_hash="a" * 64)
        dir_filtered = staged_name(
            "./src", basename="src", is_dir=True, src_hash="a" * 64, ignore=("*.pyc",)
        )
        dir_other = staged_name(
            "./src", basename="src", is_dir=True, src_hash="a" * 64, ignore=("*.log",)
        )
        assert dir_plain != dir_filtered
        assert dir_filtered != dir_other
        assert "/" not in dir_filtered

    def test_staged_context_trailing_slash_ignore_excludes_dirs_only(self, tmp_path: Path) -> None:
        """``ignore=("build/",)`` omits directory ``build/`` while staging regular file ``scripts/build``."""
        src = tmp_path / "app"
        (src / "build").mkdir(parents=True)
        (src / "scripts").mkdir(parents=True)
        (src / "target_dir").mkdir(parents=True)
        (src / "links").mkdir(parents=True)
        (src / "build" / "artifact.o").write_bytes(b"obj")
        (src / "scripts" / "build").write_text("#!/bin/sh\necho ok\n")
        (src / "links" / "build").symlink_to("../target_dir")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["build/"]
        )
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert not (staged_root / "build").exists()
            assert (staged_root / "scripts" / "build").read_text() == "#!/bin/sh\necho ok\n"
            assert os.readlink(staged_root / "links" / "build") == "../target_dir"
        finally:
            cleanup_build_context(context_dir)

    def test_staged_context_segment_aware_glob_ignore(self, tmp_path: Path) -> None:
        src = tmp_path / "app"
        (src / "sub" / "deep").mkdir(parents=True)
        (src / "sub" / "a.py").write_text("a = 1\n")
        (src / "sub" / "deep" / "b.py").write_text("b = 2\n")

        spec_single = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["sub/*.py"]
        )
        ctx1, df1 = spec_single._prepare_build_context()
        try:
            staged_root = Path(ctx1) / _copy_targets(df1)["/app"]
            assert not (staged_root / "sub" / "a.py").exists()
            assert (staged_root / "sub" / "deep" / "b.py").exists()
        finally:
            cleanup_build_context(ctx1)

        spec_double = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["sub/**/*.py"]
        )
        ctx2, df2 = spec_double._prepare_build_context()
        try:
            staged_root = Path(ctx2) / _copy_targets(df2)["/app"]
            assert not (staged_root / "sub" / "a.py").exists()
            assert not (staged_root / "sub" / "deep" / "b.py").exists()
        finally:
            cleanup_build_context(ctx2)

    def test_staged_context_leading_slash_and_dot_slash_ignore_are_root_anchored(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "app"
        (src / "dist").mkdir(parents=True)
        (src / "sub" / "dist").mkdir(parents=True)
        (src / "dist" / "root.bin").write_bytes(b"root")
        (src / "sub" / "dist" / "nested.bin").write_bytes(b"nested")
        (src / "out.txt").write_text("root-out\n")
        (src / "sub" / "out.txt").write_text("nested-out\n")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["/dist/", "./out.txt"]
        )
        ctx, df = spec._prepare_build_context()
        try:
            staged_root = Path(ctx) / _copy_targets(df)["/app"]
            assert not (staged_root / "dist").exists()
            assert (staged_root / "sub" / "dist" / "nested.bin").read_bytes() == b"nested"
            assert not (staged_root / "out.txt").exists()
            assert (staged_root / "sub" / "out.txt").read_text() == "nested-out\n"
        finally:
            cleanup_build_context(ctx)

    def test_deny_by_default_stages_only_reincluded_entries(self, tmp_path: Path) -> None:
        src = tmp_path / "project"
        (src / "app" / "img").mkdir(parents=True)
        (src / "web" / "public" / "brand").mkdir(parents=True)
        (src / "empty_excluded").mkdir()
        (src / "app" / "main.py").write_text("print(1)\n")
        (src / "app" / "img" / "logo.png").write_bytes(b"app-png")
        (src / "web" / "public" / "brand" / "logo.png").write_bytes(b"brand-png")
        (src / "web" / "public" / "other.txt").write_text("other\n")
        (src / "secrets").mkdir()
        (src / "secrets" / "key.pem").write_text("secret\n")
        (src / "README.md").write_text("readme\n")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src),
            "/app",
            ignore=["/*", "!/app", "**/*.png", "!web/public/brand/*.png"],
        )
        ctx, df = spec._prepare_build_context()
        try:
            staged_root = Path(ctx) / _copy_targets(df)["/app"]
            staged = sorted(
                entry.relative_to(staged_root).as_posix() for entry in staged_root.rglob("*")
            )
            assert staged == [
                "app",
                "app/img",
                "app/main.py",
                "web",
                "web/public",
                "web/public/brand",
                "web/public/brand/logo.png",
            ]
            assert not (staged_root / "empty_excluded").exists()
            assert not (staged_root / "secrets").exists()
        finally:
            cleanup_build_context(ctx)

    def test_reincluded_ancestors_keep_their_mode_bits(self, tmp_path: Path) -> None:
        src = tmp_path / "project"
        brand = src / "web" / "public" / "brand"
        brand.mkdir(parents=True)
        (brand / "logo.png").write_bytes(b"brand-png")
        (src / "web" / "public" / "other.txt").write_text("other\n")
        # ``web`` is excluded by ``/*`` and only staged because a re-included
        # descendant needs it, so its mode must survive the lazy synthesis.
        os.chmod(src / "web", 0o750)  # noqa: S103  # test fixture for restricted directory

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["/*", "!web/public/brand/*.png"]
        )
        ctx, df = spec._prepare_build_context()
        try:
            staged_root = Path(ctx) / _copy_targets(df)["/app"]
            web = staged_root / "web"
            assert stat.S_IMODE(web.stat().st_mode) == 0o750
            assert (web / "public" / "brand" / "logo.png").read_bytes() == b"brand-png"
            assert not (web / "public" / "other.txt").exists()
        finally:
            cleanup_build_context(ctx)

    def test_read_only_reincluded_directory_is_staged(self, tmp_path: Path) -> None:
        from containerspec._staging import remove_tree

        src = tmp_path / "project" / "app"
        vendor = src / "vendor"
        vendor.mkdir(parents=True)
        (vendor / "lib.py").write_text("x = 1\n")
        os.chmod(vendor, 0o555)  # noqa: S103  # test fixture for read-only directory

        try:
            spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
                str(src), "/app", ignore=["/*", "!/vendor"]
            )
            ctx, df = spec._prepare_build_context()
            try:
                staged_root = Path(ctx) / _copy_targets(df)["/app"]
                assert (staged_root / "vendor" / "lib.py").read_text() == "x = 1\n"
                assert stat.S_IMODE((staged_root / "vendor").stat().st_mode) == 0o555
            finally:
                remove_tree(ctx)
        finally:
            # The source tree is the pytest temporary directory, so a read-only
            # vendor directory there blocks the run's own temporary cleanup.
            vendor.chmod(0o755)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_special_file_in_directory_is_rejected_with_explicit_hash(self, tmp_path: Path) -> None:
        """Staging rejects a selected special file even when hashing was skipped."""
        src = tmp_path / "project"
        src.mkdir()
        (src / "main.py").write_text("print(1)\n")
        os.mkfifo(src / "pipe")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="Unsupported file type for copy\\(\\) staging"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_escaping_symlink_at_reincluded_path_is_rejected_at_staging(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "outside.txt").write_text("outside\n")
        src = tmp_path / "project"
        (src / "app").mkdir(parents=True)
        (src / "app" / "leak").symlink_to("../../outside.txt")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", content_hash="sha256:abc", ignore=["/*", "!/app"]
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_pruned_excluded_tree_is_not_read_during_staging(self, tmp_path: Path) -> None:
        src = tmp_path / "project"
        (src / "app").mkdir(parents=True)
        (src / "app" / "main.py").write_text("print(1)\n")
        locked = src / "secrets" / "locked"
        locked.mkdir(parents=True)
        (locked / "secret.txt").write_text("secret\n")
        (src / "secrets" / "leak").symlink_to("/etc/hostname")
        locked.chmod(0o000)

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", content_hash="sha256:abc", ignore=["/*", "!/app"]
        )
        try:
            ctx, df = spec._prepare_build_context()
        finally:
            locked.chmod(0o755)
        try:
            staged_root = Path(ctx) / _copy_targets(df)["/app"]
            assert (staged_root / "app" / "main.py").read_text() == "print(1)\n"
            assert not (staged_root / "secrets").exists()
        finally:
            cleanup_build_context(ctx)

    def test_prepare_build_context_writes_non_ascii_dockerfile_as_utf8(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"GREETING": "café 日本語"})
            .copy(str(src), "/app/app.py")
        )
        ctx, df = spec._prepare_build_context()
        try:
            assert (Path(ctx) / "Dockerfile").read_bytes() == df.encode("utf-8")
            assert "café 日本語" in df
        finally:
            cleanup_build_context(ctx)


class TestHostPathIndependentStaging:
    """Staged COPY paths must depend on source identity/content, never host scratch paths."""

    @staticmethod
    def _copy_lines(dockerfile: str) -> list[str]:
        return [line for line in dockerfile.splitlines() if line.startswith("COPY ")]

    def test_relocated_identical_file_emits_byte_identical_staged_copy_line(
        self, tmp_path: Path
    ) -> None:
        run_1 = tmp_path / "run-1"
        run_2 = tmp_path / "run-2"
        for run in (run_1, run_2):
            run.mkdir()
            (run / "app.py").write_text("print('same')\n")

        spec_1 = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(run_1 / "app.py"), "/app/app.py"
        )
        spec_2 = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(run_2 / "app.py"), "/app/app.py"
        )

        ctx_1, df_1 = spec_1._prepare_build_context()
        ctx_2, df_2 = spec_2._prepare_build_context()
        try:
            copy_1 = self._copy_lines(df_1)
            copy_2 = self._copy_lines(df_2)
            assert len(copy_1) == 1
            assert copy_1 == copy_2
            staged_src = _copy_targets(df_1)["/app/app.py"]
            assert staged_src.startswith("ctx_")
            assert staged_src.endswith("/app.py")
            assert len(Path(staged_src).parent.name) == 4 + 64
            assert (Path(ctx_1) / staged_src).read_text() == "print('same')\n"
        finally:
            cleanup_build_context(ctx_1)
            cleanup_build_context(ctx_2)

    def test_relocated_identical_directory_with_different_basename_emits_identical_copy_line(
        self, tmp_path: Path
    ) -> None:
        worker_1 = tmp_path / "scratch-a" / "worker-r1"
        worker_2 = tmp_path / "scratch-b" / "worker-r2"
        for tree in (worker_1, worker_2):
            (tree / "sub").mkdir(parents=True)
            (tree / "main.py").write_text("print('worker')\n")
            (tree / "sub" / "mod.py").write_text("x = 42\n")

        spec_1 = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(worker_1), "/app"
        )
        spec_2 = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(worker_2), "/app"
        )

        ctx_1, df_1 = spec_1._prepare_build_context()
        ctx_2, df_2 = spec_2._prepare_build_context()
        try:
            copy_1 = self._copy_lines(df_1)
            copy_2 = self._copy_lines(df_2)
            assert len(copy_1) == 1
            assert copy_1 == copy_2
            staged_src = _copy_targets(df_1)["/app"]
            assert staged_src.startswith("ctx_")
            assert "/" not in staged_src
            assert len(staged_src) == 4 + 64
            assert "worker-r1" not in staged_src
            assert "worker-r2" not in staged_src
            assert (Path(ctx_1) / staged_src / "main.py").read_text() == "print('worker')\n"
            assert (Path(ctx_2) / staged_src / "sub" / "mod.py").read_text() == "x = 42\n"
        finally:
            cleanup_build_context(ctx_1)
            cleanup_build_context(ctx_2)

    @pytest.mark.parametrize(
        "content_hash",
        [None, "v1"],
        ids=["auto_hashed", "explicit_hash"],
    )
    def test_multi_source_colliding_basenames_with_different_contents_get_distinct_dirs(
        self, tmp_path: Path, content_hash: str | None
    ) -> None:
        dir_a = tmp_path / "a"
        dir_b = tmp_path / "b"
        dir_a.mkdir()
        dir_b.mkdir()
        file_a = dir_a / "f.txt"
        file_b = dir_b / "f.txt"
        file_a.write_text("from-a\n")
        file_b.write_text("from-b\n")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(file_a), str(file_b)], "/dest/", content_hash=content_hash
        )

        ctx, df = spec._prepare_build_context()
        try:
            tokens = _copy_targets(df)["/dest/"].split(" ")
            assert len(tokens) == 2
            assert tokens[0] != tokens[1]
            assert tokens[0].endswith("/f.txt")
            assert tokens[1].endswith("/f.txt")
            assert (Path(ctx) / tokens[0]).read_text() == "from-a\n"
            assert (Path(ctx) / tokens[1]).read_text() == "from-b\n"
        finally:
            cleanup_build_context(ctx)

    def test_explicit_hash_distinct_files_do_not_clobber_and_relocated_source_matches(
        self, tmp_path: Path
    ) -> None:
        file_a = tmp_path / "dir-a" / "data.txt"
        file_b = tmp_path / "dir-b" / "data.txt"
        file_a.parent.mkdir()
        file_b.parent.mkdir()
        file_a.write_text("alpha\n")
        file_b.write_text("beta\n")

        two_layer_spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(file_a), "/a/data.txt", content_hash="v1")
            .copy(str(file_b), "/b/data.txt", content_hash="v1")
        )
        ctx, df = two_layer_spec._prepare_build_context()
        try:
            targets = _copy_targets(df)
            assert targets["/a/data.txt"] != targets["/b/data.txt"]
            assert (Path(ctx) / targets["/a/data.txt"]).read_text() == "alpha\n"
            assert (Path(ctx) / targets["/b/data.txt"]).read_text() == "beta\n"
        finally:
            cleanup_build_context(ctx)

        # Relocating an explicit-hash file or directory emits the exact same staged path.
        tree_1 = tmp_path / "r1" / "worker-1"
        tree_2 = tmp_path / "r2" / "worker-2"
        tree_1.mkdir(parents=True)
        tree_2.mkdir(parents=True)
        (tree_1 / "cfg.txt").write_text("cfg\n")
        (tree_2 / "cfg.txt").write_text("cfg\n")

        reloc_1 = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(file_a), "/app/data.txt", content_hash="v1")
            .copy(str(tree_1), "/srv", content_hash="v1-tree")
        )
        reloc_2 = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(file_b), "/app/data.txt", content_hash="v1")
            .copy(str(tree_2), "/srv", content_hash="v1-tree")
        )
        ctx_1, df_1 = reloc_1._prepare_build_context()
        ctx_2, df_2 = reloc_2._prepare_build_context()
        try:
            assert self._copy_lines(df_1) == self._copy_lines(df_2)
            assert "/" not in _copy_targets(df_1)["/srv"]
        finally:
            cleanup_build_context(ctx_1)
            cleanup_build_context(ctx_2)

    def test_explicit_hash_same_source_copied_twice_deduplicates_staging(
        self, tmp_path: Path
    ) -> None:
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "mod.py").write_text("x = 1\n")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(src), "/a", content_hash="v1")
            .copy(str(src), "/b", content_hash="v1")
        )
        ctx, df = spec._prepare_build_context()
        try:
            targets = _copy_targets(df)
            assert targets["/a"] == targets["/b"]
            assert _staged_entries(ctx) == [targets["/a"]]
        finally:
            cleanup_build_context(ctx)

    def test_cross_stage_cache_isolation_when_sibling_source_changes(self, tmp_path: Path) -> None:
        src_dir = tmp_path / "pkg"
        src_dir.mkdir()
        (src_dir / "mod.py").write_text("x = 1\n")
        readme = tmp_path / "README.md"
        readme.write_text("v1\n")

        def build_spec() -> ImageSpec:
            stage_a = (
                ImageSpec.from_registry("python:3.12", pin_digest=False)
                .copy([str(src_dir), str(readme)], "/app/")
                .with_stage("stage_a")
            )
            return (
                ImageSpec.from_registry("python:3.12", pin_digest=False)
                .copy_from_stage(stage_a, "/app/", "/from_a/")
                .copy(str(src_dir), "/backup")
            )

        spec_before = build_spec()
        ctx_before, df_before = spec_before._prepare_build_context()
        try:
            targets_before = _copy_targets(df_before)
        finally:
            cleanup_build_context(ctx_before)

        readme.write_text("v2\n")
        spec_after = build_spec()
        ctx_after, df_after = spec_after._prepare_build_context()
        try:
            targets_after = _copy_targets(df_after)
            # Stage B's COPY path for src_dir must not change when Stage A's readme changes.
            assert targets_before["/backup"] == targets_after["/backup"]
            # Stage A's src_dir token also stays identical while its readme token changes.
            a_dir_before, a_readme_before = targets_before["/app/"].split(" ")
            a_dir_after, a_readme_after = targets_after["/app/"].split(" ")
            assert a_dir_before == a_dir_after == targets_before["/backup"]
            assert a_readme_before != a_readme_after
        finally:
            cleanup_build_context(ctx_after)

    def test_manually_constructed_auto_hashed_copy_without_src_hashes_falls_back_cleanly(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import hash_path
        from containerspec.layers import Copy

        src = tmp_path / "app.py"
        src.write_text("print('manual')\n")
        layer = Copy(
            src=str(src),
            dest="/app/app.py",
            content_hash=hash_path(str(src)),
            auto_hashed=True,
            src_is_dir=(False,),
        )
        spec = ImageSpec(base="python:3.12", pin_digest=False, layers=(layer,))

        ctx, df = spec._prepare_build_context()
        try:
            staged_src = _copy_targets(df)["/app/app.py"]
            assert staged_src.endswith("/app.py")
            assert (Path(ctx) / staged_src).read_text() == "print('manual')\n"
        finally:
            cleanup_build_context(ctx)

    @pytest.mark.parametrize("as_dir", [False, True], ids=["file", "directory"])
    def test_mutation_of_duplicate_content_source_is_detected(
        self, tmp_path: Path, as_dir: bool
    ) -> None:
        if as_dir:
            first = tmp_path / "build" / "tree"
            second = tmp_path / "dist" / "tree"
            for root in (first, second):
                root.mkdir(parents=True)
                (root / "payload.txt").write_text("v1\n")
        else:
            first = tmp_path / "build" / "payload.txt"
            second = tmp_path / "dist" / "payload.txt"
            for path in (first, second):
                path.parent.mkdir(parents=True)
                path.write_text("v1\n")

        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(first), "/one")
            .copy(str(second), "/two")
        )

        mutated = second / "payload.txt" if as_dir else second
        mutated.write_text("v2-mutated\n")

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

    def test_distinct_identical_content_sources_preserve_mtime_and_relocation_invariance(
        self, tmp_path: Path
    ) -> None:
        def make_workspace(root: Path) -> tuple[Path, Path]:
            first = root / "first" / "payload.txt"
            second = root / "second" / "payload.txt"
            first.parent.mkdir(parents=True)
            second.parent.mkdir(parents=True)
            first.write_text("same-bytes\n")
            second.write_text("same-bytes\n")
            os.utime(first, (1_700_000_100, 1_700_000_100))
            os.utime(second, (1_700_000_200, 1_700_000_200))
            return first, second

        first_1, second_1 = make_workspace(tmp_path / "worker-r1")
        first_2, second_2 = make_workspace(tmp_path / "worker-r2")

        spec_1 = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(first_1), "/one")
            .copy(str(second_1), "/two")
            .copy(str(second_1), "/two-again")
            .copy(str(first_1), "/one-again")
        )
        spec_2 = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(first_2), "/one")
            .copy(str(second_2), "/two")
            .copy(str(second_2), "/two-again")
            .copy(str(first_2), "/one-again")
        )

        ctx_1, df_1 = spec_1._prepare_build_context()
        ctx_2, df_2 = spec_2._prepare_build_context()
        try:
            targets_1 = _copy_targets(df_1)
            assert targets_1["/one"] != targets_1["/two"]
            assert targets_1["/one"] == targets_1["/one-again"]
            assert targets_1["/two"] == targets_1["/two-again"]
            assert len(_staged_entries(ctx_1)) == 2

            staged_first = Path(ctx_1) / targets_1["/one"]
            staged_second = Path(ctx_1) / targets_1["/two"]
            assert int(os.stat(staged_first).st_mtime) == 1_700_000_100
            assert int(os.stat(staged_second).st_mtime) == 1_700_000_200

            assert self._copy_lines(df_1) == self._copy_lines(df_2)
        finally:
            cleanup_build_context(ctx_1)
            cleanup_build_context(ctx_2)

    def test_explicit_hash_cross_stage_same_hash_stages_distinctly(self, tmp_path: Path) -> None:
        stage_file = tmp_path / "stage-dir" / "f.txt"
        final_file = tmp_path / "final-dir" / "f.txt"
        stage_file.parent.mkdir()
        final_file.parent.mkdir()
        stage_file.write_text("from-stage\n")
        final_file.write_text("from-final\n")

        builder_stage = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(stage_file), "/in/f.txt", content_hash="v1")
            .with_stage("builder")
        )
        # Distinct host sources sharing an explicit hash and basename must
        # receive distinct staged slots across stages without positional keys.
        spec = ImageSpec.from_stage(builder_stage).copy(
            str(final_file), "/out/f.txt", content_hash="v1"
        )

        ctx, df = spec._prepare_build_context()
        try:
            targets = _copy_targets(df)
            assert targets["/in/f.txt"] != targets["/out/f.txt"]
            assert targets["/in/f.txt"].endswith("/f.txt")
            assert targets["/out/f.txt"].endswith("/f.txt")
            assert (Path(ctx) / targets["/in/f.txt"]).read_text() == "from-stage\n"
            assert (Path(ctx) / targets["/out/f.txt"]).read_text() == "from-final\n"
        finally:
            cleanup_build_context(ctx)

    def test_explicit_hash_staged_path_is_invariant_to_unrelated_stages_and_layers(
        self, tmp_path: Path
    ) -> None:
        """Adding or removing unrelated stages or earlier layers keeps explicit-hash COPY tokens identical."""
        target_file = tmp_path / "data.txt"
        target_file.write_text("payload\n")
        target_dir = tmp_path / "pkg"
        target_dir.mkdir()
        (target_dir / "mod.py").write_text("x = 1\n")
        unrelated_file = tmp_path / "other.txt"
        unrelated_file.write_text("unrelated\n")

        plain = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(target_file), "/app/data.txt", content_hash="v1-file")
            .copy(str(target_dir), "/app/pkg", content_hash="v1-dir")
        )

        prep_stage = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .copy(str(unrelated_file), "/tmp/other.txt", content_hash="v1-other")
            .with_stage("prep")
        )
        with_preceding_work = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .env({"UNRELATED": "1"})
            .copy_from_stage(prep_stage, "/tmp/other.txt", "/tmp/other.txt")
            .copy(str(target_file), "/app/data.txt", content_hash="v1-file")
            .copy(str(target_dir), "/app/pkg", content_hash="v1-dir")
        )

        ctx_plain, df_plain = plain._prepare_build_context()
        ctx_extra, df_extra = with_preceding_work._prepare_build_context()
        try:
            targets_plain = _copy_targets(df_plain)
            targets_extra = _copy_targets(df_extra)
            assert targets_plain["/app/data.txt"] == targets_extra["/app/data.txt"]
            assert targets_plain["/app/pkg"] == targets_extra["/app/pkg"]
        finally:
            cleanup_build_context(ctx_plain)
            cleanup_build_context(ctx_extra)

    @pytest.mark.parametrize(
        "explicit_first",
        [False, True],
        ids=["auto_first", "explicit_first"],
    )
    def test_mixed_auto_and_explicit_hash_same_source_stages_once_and_detects_mutation(
        self, tmp_path: Path, explicit_first: bool
    ) -> None:
        """A source copied by both auto-hashed and explicit-hash layers stages once and stays verified."""
        src = tmp_path / "app.py"
        src.write_text("print('v1')\n")

        base = ImageSpec.from_registry("python:3.12", pin_digest=False)
        if explicit_first:
            spec = base.copy(str(src), "/explicit/app.py", content_hash="v1").copy(
                str(src), "/auto/app.py"
            )
        else:
            spec = base.copy(str(src), "/auto/app.py").copy(
                str(src), "/explicit/app.py", content_hash="v1"
            )

        ctx, df = spec._prepare_build_context()
        try:
            targets = _copy_targets(df)
            assert targets["/auto/app.py"] == targets["/explicit/app.py"]
            assert len(_staged_entries(ctx)) == 1
            assert (Path(ctx) / targets["/auto/app.py"]).read_text() == "print('v1')\n"
        finally:
            cleanup_build_context(ctx)

        # Post-construction mutation must still be caught by the auto-hashed layer
        # even when the explicit-hash layer staged the shared slot first.
        src.write_text("print('v2-mutated')\n")
        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()


class TestZeroCopyContext:
    def test_tempdir_isolation_reaches_subprocesses(self, _isolate_tempdir: Path) -> None:
        assert Path(tempfile.gettempdir()) == _isolate_tempdir
        for name in ("TMPDIR", "TEMP", "TMP"):
            assert os.environ[name] == str(_isolate_tempdir)

        result = subprocess.run(
            [sys.executable, "-c", "import tempfile; print(tempfile.gettempdir())"],
            capture_output=True,
            text=True,
            check=True,
        )

        assert Path(result.stdout.strip()) == _isolate_tempdir

    def test_render_failure_leaves_no_temporary_context(self, _isolate_tempdir: Path) -> None:
        spec = ImageSpec.from_registry("python:3.12").add_python("3.12", uv_version="0.14.0")

        with pytest.raises(ValueError, match="requires BuildKit"):
            spec._prepare_build_context(buildkit=False)

        assert list(_isolate_tempdir.iterdir()) == []

    def test_prepares_an_isolated_empty_directory_instead_of_the_working_directory(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).workdir("/app")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert context_dir != "."
            assert Path(context_dir).is_dir()
            assert Path(context_dir).name.startswith(_CONTEXT_PREFIX)
            assert list(Path(context_dir).iterdir()) == []
            assert dockerfile == spec.to_dockerfile(buildkit=True)
        finally:
            cleanup_build_context(context_dir)


class TestDiskFreeBuildContext:
    """A ``hash_copies=False`` spec stages exactly what an explicit empty hash does."""

    def test_staging_matches_the_manual_empty_hash(self, tmp_path: Path) -> None:
        source = tmp_path / "app.py"
        source.write_text("print('hi')\n")
        base = ImageSpec.from_registry("python:3.12", pin_digest=False)
        disk_free = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, hash_copies=False
        ).copy(str(source), "/app/app.py")
        manual = base.copy(str(source), "/app/app.py", content_hash="")

        prepared: list[str] = []
        try:
            ctx_disk_free, df_disk_free = disk_free._prepare_build_context()
            prepared.append(ctx_disk_free)
            ctx_manual, df_manual = manual._prepare_build_context()
            prepared.append(ctx_manual)

            assert df_disk_free == df_manual
            assert _staged_entries(ctx_disk_free) == _staged_entries(ctx_manual)
        finally:
            for context_dir in prepared:
                cleanup_build_context(context_dir)

    def test_a_missing_literal_source_still_fails_at_staging(self, tmp_path: Path) -> None:
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, hash_copies=False).copy(
            str(tmp_path / "artifact.tar"), "/app/artifact.tar"
        )
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.parametrize(
        ("hash_copies", "content_hash"),
        [(False, None), (True, "")],
        ids=["hash-copies-false", "explicit-content-hash"],
    )
    def test_missing_bind_source_omits_disk_free_hint_when_not_auto_hashed(
        self, tmp_path: Path, hash_copies: bool, content_hash: str | None
    ) -> None:
        missing = tmp_path / "uv.lock"
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, hash_copies=hash_copies
        ).run_commands(
            "cat /app/uv.lock",
            mounts=[BindMount("/app/uv.lock", source=str(missing), content_hash=content_hash)],
        )
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError) as exc_info:
            spec._prepare_build_context()

        message = str(exc_info.value)
        assert message.endswith("must exist locally.")
        assert "content_hash=" not in message
        assert "hash_copies=False" not in message
        assert _leaked_context_dirs() == before


class TestStagedContextWithExplicitRoot:
    """Staging resolves ``copy()`` sources against ``context_dir`` roots."""

    @staticmethod
    def _write_service(root: Path, *, marker: str) -> Path:
        (root / "web" / "assets").mkdir(parents=True)
        (root / "web" / "index.html").write_text(f"<h1>{marker}</h1>\n")
        (root / "web" / "assets" / "logo.txt").write_text(f"{marker}\n")
        return root

    @pytest.mark.parametrize(
        ("first_marker", "second_marker"),
        [("one", "two"), ("same", "same")],
        ids=["different-content", "identical-content"],
    )
    def test_same_relative_source_from_two_roots_stages_separately(
        self, tmp_path: Path, first_marker: str, second_marker: str
    ) -> None:
        """Distinct roots never share a slot, even when their base staged keys collide."""
        first = self._write_service(tmp_path / "checkout-1", marker=first_marker)
        second = self._write_service(tmp_path / "checkout-2", marker=second_marker)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=first)
            .copy("web", "/srv/one")
            .copy("web", "/srv/two", context_dir=second)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/srv/one"] != targets["/srv/two"]
            staged_one = Path(context_dir) / targets["/srv/one"]
            staged_two = Path(context_dir) / targets["/srv/two"]
            assert (staged_one / "index.html").read_text() == f"<h1>{first_marker}</h1>\n"
            assert (staged_two / "index.html").read_text() == f"<h1>{second_marker}</h1>\n"
            assert _staged_entries(context_dir) == sorted(
                [targets["/srv/one"], targets["/srv/two"]]
            )
        finally:
            cleanup_build_context(context_dir)

    def test_relocated_roots_emit_identical_staged_copy_lines(self, tmp_path: Path) -> None:
        """Identical trees relocated to another root hash and stage identically."""
        first = self._write_service(tmp_path / "checkout-1", marker="same")
        second = self._write_service(tmp_path / "checkout-2", marker="same")
        spec_first = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=first
        ).copy("web", "/srv/app")
        spec_second = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=second
        ).copy("web", "/srv/app")

        ctx_first, df_first = spec_first._prepare_build_context()
        ctx_second, df_second = spec_second._prepare_build_context()
        try:
            first_lines = [line for line in df_first.splitlines() if line.startswith("COPY ")]
            second_lines = [line for line in df_second.splitlines() if line.startswith("COPY ")]
            assert first_lines == second_lines
            assert str(first) not in df_first
            staged_src = _copy_targets(df_first)["/srv/app"]
            assert (Path(ctx_first) / staged_src / "index.html").read_text() == "<h1>same</h1>\n"
        finally:
            cleanup_build_context(ctx_first)
            cleanup_build_context(ctx_second)

    def test_mutated_source_under_the_root_fails_staged_reverification(
        self, tmp_path: Path
    ) -> None:
        root = self._write_service(tmp_path / "checkout", marker="before")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "web", "/srv/app"
        )
        (root / "web" / "index.html").write_text("<h1>after</h1>\n")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_missing_source_under_the_root_fails_at_build_time(self, tmp_path: Path) -> None:
        root = tmp_path / "checkout"
        root.mkdir()
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "web", "/srv/app", content_hash="sha256:abc"
        )

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

    def test_symlink_escape_is_rejected_at_staging_and_leaves_no_context(
        self, tmp_path: Path
    ) -> None:
        """An explicit-hash copy is disk-free to build, so the root is checked at staging."""
        root = self._write_service(tmp_path / "checkout", marker="one")
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("host secret\n")
        (root / "linked").symlink_to(outside, target_is_directory=True)
        # Construction performs no I/O here, so the escape must fail when staging reads.
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "linked/secret.txt", "/srv/secret.txt", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="outside copy\\(\\) context_dir"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before


class TestRepoRelativeContextStaging:
    """A source with an explicit context root keeps its repository-relative path.

    The staged path is what BuildKit folds into its layer cache key, so keeping
    the source's repository path is what lets a build share layers with a raw
    ``docker buildx build -f <spec.to_dockerfile()> <repo>``. Anything the build
    cannot place unambiguously falls back to a synthetic ``ctx_<sha256>`` path.
    """

    @staticmethod
    def _repo(tmp_path: Path) -> Path:
        root = tmp_path / "repo"
        (root / "web" / "public").mkdir(parents=True)
        (root / "scripts").mkdir()
        (root / "web" / "index.html").write_text("<h1>web</h1>\n", encoding="utf-8")
        (root / "web" / "public" / "logo.png").write_bytes(b"logo")
        (root / "scripts" / "deploy.sh").write_text("#!/bin/sh\necho deploy\n", encoding="utf-8")
        (root / "uv.lock").write_text("lock = 1\n", encoding="utf-8")
        return root

    def test_copy_and_host_bind_keep_their_repository_paths(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/srv/web")
            .copy("scripts/deploy.sh", "/usr/local/bin/deploy.sh")
            .run_commands("cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="uv.lock")])
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY web /srv/web" in dockerfile
            assert "COPY scripts/deploy.sh /usr/local/bin/deploy.sh" in dockerfile
            assert "--mount=type=bind,source=uv.lock,target=/app/uv.lock" in dockerfile
            staged = Path(context_dir)
            assert (staged / "web" / "index.html").read_text(encoding="utf-8") == "<h1>web</h1>\n"
            assert (staged / "scripts" / "deploy.sh").is_file()
            assert (staged / "uv.lock").read_text(encoding="utf-8") == "lock = 1\n"
            assert not [entry.name for entry in staged.iterdir() if entry.name.startswith("ctx_")]
            # Still an isolated copy of the sources, never the caller's tree.
            assert not os.path.samefile(staged / "web" / "index.html", root / "web" / "index.html")
            assert str(root) not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_repo_relative_source_rejects_a_symlink_materialized_during_staging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Post-copy validation resolves every intermediate directory of a staged link.

        ``a/../web/logo.png`` resolves back inside the staged ``web`` tree, so the
        re-entry is only visible once the intermediate directory above it is resolved.
        """
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "index.html").write_text("<h1>web</h1>\n")
        (root / "web" / "logo.png").write_bytes(b"logo")
        (root / "web" / "a").symlink_to(".")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "web", "/srv/web", content_hash="sha256:abc"
        )
        real_copytree = shutil.copytree

        def copytree_after_replacement(
            src: Path,
            dst: Path,
            *,
            symlinks: bool,
            ignore: Callable[[str, list[str]], set[str]],
            dirs_exist_ok: bool = False,
        ) -> Path:
            (root / "web" / "index.html").unlink()
            (root / "web" / "index.html").symlink_to(f"a/../{Path(dst).name}/logo.png")
            return real_copytree(
                src, dst, symlinks=symlinks, ignore=ignore, dirs_exist_ok=dirs_exist_ok
            )

        monkeypatch.setattr(shutil, "copytree", copytree_after_replacement)
        before = _leaked_context_dirs()

        with pytest.raises(SpecValidationError, match="walks above the copied directory"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_lockfile_layer_host_binds_keep_their_repository_paths(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "backend").mkdir(parents=True)
        (root / "frontend").mkdir(parents=True)
        (root / "backend" / "pyproject.toml").write_text(
            "[project]\nname = 'demo'\n", encoding="utf-8"
        )
        (root / "backend" / "uv.lock").write_text("version = 1\n", encoding="utf-8")
        (root / "frontend" / "package.json").write_text('{"name":"web"}\n', encoding="utf-8")
        (root / "frontend" / "pnpm-lock.yaml").write_text(
            "lockfileVersion: '9.0'\n", encoding="utf-8"
        )
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=root)
            .workdir("/app")
            .uv_sync(
                no_install_project=True,
                mounts=[
                    BindMount("/app/pyproject.toml", source="backend/pyproject.toml"),
                    BindMount("/app/uv.lock", source="backend/uv.lock"),
                ],
            )
            .pnpm_install_lockfile(
                mounts=[
                    BindMount("/app/package.json", source="frontend/package.json"),
                    BindMount("/app/pnpm-lock.yaml", source="frontend/pnpm-lock.yaml"),
                ]
            )
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert (
                "--mount=type=bind,source=backend/pyproject.toml,target=/app/pyproject.toml"
                in dockerfile
            )
            assert "--mount=type=bind,source=backend/uv.lock,target=/app/uv.lock" in dockerfile
            assert (
                "--mount=type=bind,source=frontend/package.json,target=/app/package.json"
                in dockerfile
            )
            assert (
                "--mount=type=bind,source=frontend/pnpm-lock.yaml,target=/app/pnpm-lock.yaml"
                in dockerfile
            )
            staged = Path(context_dir)
            assert (staged / "backend" / "uv.lock").read_text(encoding="utf-8") == "version = 1\n"
            assert (staged / "frontend" / "pnpm-lock.yaml").read_text(
                encoding="utf-8"
            ) == "lockfileVersion: '9.0'\n"
            assert not [entry.name for entry in staged.iterdir() if entry.name.startswith("ctx_")]
            assert not os.path.samefile(
                staged / "backend" / "uv.lock", root / "backend" / "uv.lock"
            )
        finally:
            cleanup_build_context(context_dir)

    def test_source_without_a_context_dir_keeps_a_synthetic_path(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(root / "web"), "/srv/web"
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            target = _copy_targets(dockerfile)["/srv/web"]
            assert target.startswith("ctx_")
            assert (Path(context_dir) / target / "index.html").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_context_root_stages_at_the_root_without_an_embedded_dockerfile(
        self, tmp_path: Path
    ) -> None:
        root = self._repo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ".", "/app", ignore=("*.png",)
        )

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert "COPY . /app" in dockerfile
            staged = Path(context_dir)
            assert (staged / "web" / "index.html").is_file()
            assert (staged / "uv.lock").is_file()
            assert not (staged / "web" / "public" / "logo.png").exists()
            assert not (staged / "Dockerfile").exists()
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.asyncio
    async def test_rendered_dockerfile_in_context_root_preserves_copy_root_selector(
        self, tmp_path: Path
    ) -> None:
        root = self._repo(tmp_path)
        (root / ".dockerignore").write_text("**/*.log\n", encoding="utf-8")

        def make_spec() -> ImageSpec:
            return ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
                ".", "/app", ignore=load_dockerignore(root / ".dockerignore")
            )

        rendered = make_spec().to_dockerfile()
        assert "COPY . /app" in rendered
        (root / "Dockerfile").write_text(rendered, encoding="utf-8")
        # Writing into a COPY . input changes its hash, so build from a fresh spec.
        spec = make_spec()
        observed: dict[str, object] = {}

        async def record_export(*_args: object, **kwargs: object) -> None:
            observed["dockerfile"] = str(kwargs["dockerfile"])
            observed["pull"] = kwargs["pull"]

        client = FakeDockerClient()
        with patch.object(
            BuildKitBackend, "solve_and_export", autospec=True, side_effect=record_export
        ):
            await spec.build("warden/test", client=client, backend=BuildKitBackend(), pull=False)

        assert observed == {
            "dockerfile": rendered,
            "pull": False,
        }
        assert client.images.registry_calls == []

    def test_context_root_staging_preserves_private_temp_dir_mode(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        root.chmod(0o755)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ".", "/app"
        )

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert "COPY . /app" in dockerfile
            assert stat.S_IMODE(os.lstat(context_dir).st_mode) == 0o700
        finally:
            cleanup_build_context(context_dir)

    def test_context_root_bind_mount_covers_a_file_copied_on_its_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .run_commands("ls /src", mounts=[BindMount("/src", source=".")])
            .copy("uv.lock", "/app/uv.lock")
        )
        file_copies = _spy_single_file_copies(monkeypatch)

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert "--mount=type=bind,source=.,target=/src" in dockerfile
            assert "COPY uv.lock /app/uv.lock" in dockerfile
            # The root bind already staged every selected source.
            assert file_copies.call_count == 0
            assert (Path(context_dir) / "uv.lock").is_file()
            assert (Path(context_dir) / "web" / "index.html").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_context_root_falls_back_when_the_dockerfile_is_embedded(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ".", "/app"
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert staged_root.parent == Path(context_dir)
            assert staged_root.name.startswith("ctx_")
            assert (staged_root / "web" / "index.html").is_file()
            # The generated Dockerfile never leaks into the copied tree.
            assert not (staged_root / "Dockerfile").exists()
            assert (Path(context_dir) / "Dockerfile").read_text(encoding="utf-8") == dockerfile
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.parametrize(
        ("source", "embed", "expected"),
        [
            pytest.param("Dockerfile", True, None, id="root-dockerfile-embedded"),
            pytest.param("dockerfile", True, None, id="root-dockerfile-case-folded"),
            pytest.param("Dockerfile", False, "Dockerfile", id="root-dockerfile-separate"),
            pytest.param(
                "Dockerfile/child.txt", True, None, id="root-dockerfile-directory-embedded"
            ),
            pytest.param(
                "Dockerfile/child.txt",
                False,
                "Dockerfile/child.txt",
                id="root-dockerfile-directory-separate",
            ),
            pytest.param("pkg/Dockerfile", True, "pkg/Dockerfile", id="nested-dockerfile"),
            pytest.param(".dockerignore", True, None, id="root-dockerignore-embedded"),
            pytest.param(".DOCKERIGNORE", True, None, id="root-dockerignore-case-folded"),
            pytest.param(".dockerignore", False, ".dockerignore", id="root-dockerignore-separate"),
            pytest.param(
                ".dockerignore/child.txt",
                True,
                None,
                id="root-dockerignore-directory-embedded",
            ),
            pytest.param(".containerignore", True, None, id="root-containerignore-embedded"),
            pytest.param(
                ".containerignore",
                False,
                ".containerignore",
                id="root-containerignore-separate",
            ),
            pytest.param("pkg/.dockerignore", True, "pkg/.dockerignore", id="nested-dockerignore"),
        ],
    )
    def test_root_level_dockerfile_is_reserved_only_while_it_is_embedded(
        self, tmp_path: Path, source: str, embed: bool, expected: str | None
    ) -> None:
        root = tmp_path / "repo"
        target = root / source
        target.parent.mkdir(parents=True)
        target.write_text("FROM scratch\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            source, f"/app/{Path(source).name}"
        )

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=embed)
        try:
            staged = _copy_targets(dockerfile)[f"/app/{Path(source).name}"]
            if expected is None:
                assert staged.startswith("ctx_")
            else:
                assert staged == expected
            assert (Path(context_dir) / staged).read_text(encoding="utf-8") == "FROM scratch\n"
        finally:
            cleanup_build_context(context_dir)

    def test_directory_covers_its_own_files_and_stages_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec._staging import load_dockerignore

        root = tmp_path / "repo"
        (root / "backend").mkdir(parents=True)
        (root / "backend" / "pyproject.toml").write_text("name = 'demo'\n", encoding="utf-8")
        (root / "backend" / "uv.lock").write_text("lock = 1\n", encoding="utf-8")
        (root / "backend" / "main.py").write_text("x = 1\n", encoding="utf-8")
        (root / "backend" / "notes.md").write_text("# notes\n", encoding="utf-8")
        (root / ".dockerignore").write_text("backend/notes.md\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(["backend/pyproject.toml", "backend/uv.lock"], "./")
            .copy(
                "backend",
                "/app/backend",
                ignore=load_dockerignore(root / ".dockerignore", subdir="backend"),
            )
        )
        file_copies = _spy_single_file_copies(monkeypatch)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY backend/pyproject.toml backend/uv.lock ./" in dockerfile
            assert "COPY backend /app/backend" in dockerfile
            # The rebased directory selection already holds both manifest files.
            assert file_copies.call_count == 0
            assert (Path(context_dir) / "backend" / "pyproject.toml").is_file()
            assert (Path(context_dir) / "backend" / "main.py").is_file()
            assert not (Path(context_dir) / "backend" / "notes.md").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_context_root_covers_a_subdirectory_staged_on_its_own(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "repo"
        (root / "backend").mkdir(parents=True)
        (root / "backend" / "main.py").write_text("x = 1\n", encoding="utf-8")
        (root / "README.md").write_text("# docs\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/app")
            .copy("backend", "/srv/backend")
        )

        # A second copy of an already-staged directory would fail closed, so the
        # staged tree below is the proof that the covered descendant was reused.
        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert "COPY . /app" in dockerfile
            assert "COPY backend /srv/backend" in dockerfile
            assert (Path(context_dir) / "backend" / "main.py").is_file()
            assert (Path(context_dir) / "README.md").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_same_relative_source_copied_twice_stages_once(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/one")
            .copy("web", "/two")
        )

        # Re-staging the same destination would fail closed, so building at all
        # proves the ledger stages one copy for both layers.
        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/one"] == targets["/two"] == "web"
            assert (Path(context_dir) / "web" / "index.html").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_shared_directory_referenced_across_layers_and_bind_walks_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._repo(tmp_path)
        web_real = Path(os.path.realpath(root / "web"))
        single_spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=root
        ).copy("web", "/one")
        multi_spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/one")
            .copy("./web", "/two")
            .run_commands("ls /mounted", mounts=[BindMount("/mounted", source="web")])
        )

        real_scandir = os.scandir

        def count_host_scans(spec: ImageSpec) -> tuple[int, str]:
            scans = 0

            def counting_scandir(path: Any = ".") -> Any:
                nonlocal scans
                if isinstance(path, str | os.PathLike):
                    raw = os.fspath(path)
                    if isinstance(raw, str):
                        candidate = Path(os.path.realpath(raw))
                        if candidate == web_real or candidate.is_relative_to(web_real):
                            scans += 1
                return real_scandir(path)

            monkeypatch.setattr(os, "scandir", counting_scandir)
            context_dir, dockerfile = spec._prepare_build_context()
            try:
                assert (Path(context_dir) / "web" / "index.html").is_file()
            finally:
                cleanup_build_context(context_dir)
            return scans, dockerfile

        single_scans, _ = count_host_scans(single_spec)
        multi_scans, multi_dockerfile = count_host_scans(multi_spec)

        assert single_scans > 0
        assert multi_scans == single_scans
        assert "COPY web /one" in multi_dockerfile
        assert "COPY ./web /two" in multi_dockerfile
        assert "--mount=type=bind,source=web,target=/mounted" in multi_dockerfile

    def test_directory_selection_mismatch_falls_back_for_both_sources(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "backend").mkdir(parents=True)
        (root / "backend" / "pyproject.toml").write_text("name = 'demo'\n", encoding="utf-8")
        (root / "backend" / "uv.lock").write_text("lock = 1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("backend/pyproject.toml", "./")
            .copy("backend", "/app/backend", ignore=("pyproject.toml",))
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["./"].startswith("ctx_")
            assert targets["/app/backend"].startswith("ctx_")
            # Each side keeps exactly the bytes its own selection describes.
            assert (Path(context_dir) / targets["./"]).read_text(encoding="utf-8") == (
                "name = 'demo'\n"
            )
            staged_backend = Path(context_dir) / targets["/app/backend"]
            assert not (staged_backend / "pyproject.toml").exists()
            assert (staged_backend / "uv.lock").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_root_ignore_that_filters_a_subdirectory_falls_back_for_both(
        self, tmp_path: Path
    ) -> None:
        """An ancestor copy that drops bytes from a subdirectory cannot cover it."""
        root = self._repo(tmp_path)
        (root / "web" / "debug.log").write_text("noise\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/app", ignore=("*.log",))
            .copy("web", "/srv/web")
        )

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/app"].startswith("ctx_")
            assert targets["/srv/web"].startswith("ctx_")
            # Each copy keeps exactly the bytes its own selection describes.
            assert not (Path(context_dir) / targets["/app"] / "web" / "debug.log").exists()
            assert (Path(context_dir) / targets["/srv/web"] / "debug.log").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_case_folded_destinations_fall_back(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, source, name in ((first, "web", "one.txt"), (second, "Web", "two.txt")):
            (root / source).mkdir(parents=True)
            (root / source / name).write_text(root.name, encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=first)
            .copy("web", "/one")
            .copy("Web", "/two", context_dir=second)
        )

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/one"].startswith("ctx_")
            assert targets["/two"].startswith("ctx_")
            assert (Path(context_dir) / targets["/one"] / "one.txt").is_file()
            assert (Path(context_dir) / targets["/two"] / "two.txt").is_file()
            complete = _staging_complete_record(caplog)
            assert getattr(complete, "fallback_reasons", None) == "path_conflict"
        finally:
            cleanup_build_context(context_dir)

    def test_context_root_falls_back_when_a_sibling_source_falls_back(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        outside = tmp_path / "outside.lock"
        outside.write_text("outside\n", encoding="utf-8")
        assets = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(outside), "/srv/outside.lock")
            .with_stage("assets")
        )
        spec = ImageSpec.from_stage(assets, context_dir=root).copy(".", "/app")

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/app"].startswith("ctx_")
            assert targets["/srv/outside.lock"].startswith("ctx_")
            # ``COPY .`` never captures the synthetic sibling.
            staged_root = Path(context_dir) / targets["/app"]
            assert not [
                entry.name for entry in staged_root.iterdir() if entry.name.startswith("ctx_")
            ]
            assert (staged_root / "web" / "index.html").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_covered_descendant_still_reverifies_mutation_after_spec_construction(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "main.js").write_text("console.log('v1')\n", encoding="utf-8")
        (root / "README.md").write_text("# docs\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/srv/web")
            .copy(".", "/app")
        )
        (root / "web" / "main.js").write_text("console.log('v2')\n", encoding="utf-8")
        before = _leaked_context_dirs()

        with pytest.raises(
            ValueError, match=r"copy\(\) source 'web' changed after spec construction"
        ):
            spec._prepare_build_context(embed_dockerfile=False)

        assert _leaked_context_dirs() == before

    def test_covered_bind_mount_still_reverifies_mutation_after_spec_construction(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "main.js").write_text("console.log('v1')\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/app", content_hash="sha256:explicit")
            .run_commands("cat /src/main.js", mounts=[BindMount("/src", source="web")])
        )
        (root / "web" / "main.js").write_text("console.log('v2')\n", encoding="utf-8")
        before = _leaked_context_dirs()

        with pytest.raises(
            ValueError, match=r"BindMount source 'web' changed after spec construction"
        ):
            spec._prepare_build_context(embed_dockerfile=False)

        assert _leaked_context_dirs() == before

    def test_callers_source_spelling_is_rendered_for_relative_sources(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "index.html").write_text("<h1>web</h1>\n", encoding="utf-8")
        (root / "-assets").mkdir()
        (root / "-assets" / "logo.txt").write_text("logo\n", encoding="utf-8")
        (root / "notes[1].txt").write_text("notes\n", encoding="utf-8")
        (root / "uv.lock").write_text("lock = 1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("./web/", "/srv/web")
            .copy("./-assets", "/srv/assets")
            .copy("notes[1].txt", "/app/notes[1].txt")
            .run_commands(
                "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="./uv.lock")]
            )
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY ./web/ /srv/web" in dockerfile
            # ``./`` keeps a sign-prefixed name from reading as a COPY flag.
            assert "COPY ./-assets /srv/assets" in dockerfile
            # A COPY selector escapes glob syntax; a bind source is copied literally.
            assert "COPY notes[[]1].txt /app/notes[1].txt" in dockerfile
            assert "source=uv.lock,target=/app/uv.lock" in dockerfile
            assert (Path(context_dir) / "web" / "index.html").is_file()
            assert (Path(context_dir) / "-assets" / "logo.txt").is_file()
            assert (Path(context_dir) / "notes[1].txt").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_build_dockerfile_matches_the_rendered_dockerfile(self, tmp_path: Path) -> None:
        """A context-root build emits exactly the Dockerfile ``to_dockerfile()`` renders."""
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/srv/web")
            .copy("scripts/deploy.sh", "/usr/local/bin/deploy.sh")
            .run_commands("cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source="uv.lock")])
            .run_commands("ls /src", mounts=[BindMount("/src", source=".")])
        )

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert dockerfile == spec.to_dockerfile()
        finally:
            cleanup_build_context(context_dir)

    def test_literal_glob_filename_keeps_its_path_and_is_escaped(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        root.mkdir()
        (root / "artifact[1].whl").write_bytes(b"wheel")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "artifact[1].whl", "/app/"
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY artifact[[]1].whl /app/" in dockerfile
            assert (Path(context_dir) / "artifact[1].whl").read_bytes() == b"wheel"
        finally:
            cleanup_build_context(context_dir)

    def test_synthetic_fallback_avoids_case_folded_repository_path(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "payload.txt").write_text("outside\n", encoding="utf-8")
        standalone = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(outside), "/outside"
        )
        standalone_context, standalone_dockerfile = standalone._prepare_build_context()
        try:
            synthetic = _copy_targets(standalone_dockerfile)["/outside"]
        finally:
            cleanup_build_context(standalone_context)

        # The staging directory may be on APFS, where these names are one path.
        relative = synthetic.upper()
        root = tmp_path / "repo"
        (root / relative).mkdir(parents=True)
        (root / relative / "payload.txt").write_text("repository\n", encoding="utf-8")
        assets = standalone.with_stage("assets")
        spec = ImageSpec.from_stage(assets, context_dir=root).copy(relative, "/repository")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/repository"] == relative
            assert targets["/outside"].casefold() != relative.casefold()
            assert (Path(context_dir) / targets["/repository"] / "payload.txt").read_text(
                encoding="utf-8"
            ) == "repository\n"
            assert (Path(context_dir) / targets["/outside"] / "payload.txt").read_text(
                encoding="utf-8"
            ) == "outside\n"
        finally:
            cleanup_build_context(context_dir)

    def test_staging_telemetry_reports_legacy_relative_and_fallback_sources(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        root = self._repo(tmp_path)
        outside = tmp_path / "outside.lock"
        outside.write_text("outside\n", encoding="utf-8")
        assets = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(outside), "/srv/outside.lock")
            .with_stage("assets")
        )
        spec = ImageSpec.from_stage(assets, context_dir=root).copy("web", "/srv/web")

        complete = _staging_telemetry(spec, caplog)

        assert getattr(complete, "relative_source_count", None) == 1
        assert getattr(complete, "fallback_source_count", None) == 1
        assert getattr(complete, "fallback_reasons", None) == "missing_context_dir"

    def test_nested_sources_from_different_roots_fall_back(self, tmp_path: Path) -> None:
        roots = [tmp_path / name for name in ("first", "second", "third")]
        for root in roots:
            (root / "web").mkdir(parents=True)
            (root / "web" / "index.html").write_text(f"{root.name}\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=roots[0])
            .copy("web", "/srv/web")
            .copy("web/index.html", "/srv/index.html", context_dir=roots[1])
            .copy("web", "/srv/web-again", context_dir=roots[2])
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            targets = _copy_targets(dockerfile)
            for destination in ("/srv/web", "/srv/web-again", "/srv/index.html"):
                assert targets[destination].startswith("ctx_")
            assert (Path(context_dir) / targets["/srv/web"] / "index.html").read_text(
                encoding="utf-8"
            ) == "first\n"
            assert (Path(context_dir) / targets["/srv/web-again"] / "index.html").read_text(
                encoding="utf-8"
            ) == "third\n"
            assert (Path(context_dir) / targets["/srv/index.html"]).read_text(
                encoding="utf-8"
            ) == "second\n"
        finally:
            cleanup_build_context(context_dir)

    def test_staging_telemetry_reports_a_reserved_dockerfile_path(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/app")
            .copy("web", "/srv/web")
        )

        complete = _staging_telemetry(spec, caplog)

        assert getattr(complete, "relative_source_count", None) == 1
        assert getattr(complete, "fallback_source_count", None) == 1
        assert getattr(complete, "fallback_reasons", None) == "dockerfile_reserved"

    def test_staging_telemetry_reports_root_exclusivity(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        root = self._repo(tmp_path)
        outside = tmp_path / "outside.lock"
        outside.write_text("outside\n", encoding="utf-8")
        assets = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy(str(outside), "/srv/outside.lock")
            .with_stage("assets")
        )
        spec = ImageSpec.from_stage(assets, context_dir=root).copy(".", "/app")

        complete = _staging_telemetry(spec, caplog, embed_dockerfile=False)

        assert getattr(complete, "relative_source_count", None) == 0
        assert getattr(complete, "fallback_source_count", None) == 2
        assert getattr(complete, "fallback_reasons", None) == "missing_context_dir,root_exclusivity"

    def test_staging_telemetry_reports_an_ignore_conflict(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        root = self._repo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("web", "/srv/web")
            .copy("web", "/srv/web-filtered", ignore=("index.html",))
        )

        complete = _staging_telemetry(spec, caplog)

        assert getattr(complete, "relative_source_count", None) == 0
        assert getattr(complete, "fallback_source_count", None) == 2
        assert getattr(complete, "fallback_reasons", None) == "ignore_conflict"

    def test_covered_directory_keeps_its_own_symlink_containment(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "backend").mkdir(parents=True)
        (root / "shared.txt").write_text("shared\n", encoding="utf-8")
        (root / "backend" / "link.txt").symlink_to("../shared.txt")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/app", content_hash="sha256:root")
            .copy("backend", "/srv/backend", content_hash="sha256:backend")
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            spec._prepare_build_context(embed_dockerfile=False)

        assert _leaked_context_dirs() == before

    def test_failed_relative_staging_leaves_no_context_directory(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "main.js").write_text("x = 1\n", encoding="utf-8")
        (tmp_path / "outside.txt").write_text("host secret\n", encoding="utf-8")
        (root / "web" / "leak").symlink_to("../../outside.txt")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "web", "/srv/web", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before


class TestCopyParentsStaging:
    """``Copy(parents=True)`` stages each source under its own relative path."""

    def test_flat_staged_names_are_unchanged_by_the_parents_parameter(self) -> None:
        """A ``parents=False`` name stays byte-identical to its pre-parents value.

        Stable staged names are part of the cross-release cache contract: a
        ``parents=False`` spec must keep producing the same context path, so an
        unchanged copy layer still shares BuildKit cache with earlier releases.
        """
        from containerspec._staging import staged_name

        assert staged_name(
            "packages/a/pyproject.toml", basename="pyproject.toml", src_hash="a" * 64
        ) == ("ctx_7fa13a53bcaf9e89d22beefe28e8060b008477b03cd7ae76369b9489e80be5e9/pyproject.toml")
        assert staged_name("packages/a", basename="a", is_dir=True, src_hash="b" * 64) == (
            "ctx_e248096a75b746be2aebc8ca4cc09238685b59f71489da2ff05679bcc91519b8"
        )

    @staticmethod
    def _monorepo(tmp_path: Path) -> Path:
        root = tmp_path / "repo"
        (root / "packages" / "a").mkdir(parents=True)
        (root / "packages" / "b").mkdir()
        (root / "packages" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'a'\n", encoding="utf-8"
        )
        (root / "packages" / "b" / "pyproject.toml").write_text(
            "[project]\nname = 'b'\n", encoding="utf-8"
        )
        return root

    def test_repository_relative_sources_keep_their_parent_directories(
        self, tmp_path: Path
    ) -> None:
        root = self._monorepo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ["packages/a/pyproject.toml", "packages/b/pyproject.toml"], "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert (
                "COPY --parents packages/a/pyproject.toml packages/b/pyproject.toml /app/"
                in dockerfile
            )
            staged = Path(context_dir)
            assert (staged / "packages" / "a" / "pyproject.toml").read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
            assert (staged / "packages" / "b" / "pyproject.toml").read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'b'\n"
            # Repository-relative placement never adds a synthetic wrapper.
            assert not [entry.name for entry in staged.iterdir() if entry.name.startswith("ctx_")]
        finally:
            cleanup_build_context(context_dir)

    def test_large_monorepo_parents_copy_stages_every_manifest(self, tmp_path: Path) -> None:
        """Many parents-preserving sources sharing one directory stay repository-relative."""
        root = self._monorepo(tmp_path)
        count = 48
        sources: list[str] = []
        for number in range(count):
            package = root / "packages" / f"pkg{number:04d}"
            package.mkdir()
            (package / "pyproject.toml").write_text(
                f"[project]\nname = 'pkg{number:04d}'\n", encoding="utf-8"
            )
            sources.append(f"packages/pkg{number:04d}/pyproject.toml")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            sources, "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert _copy_parents_sources(dockerfile, "/app/") == sources
            staged = Path(context_dir)
            assert (staged / "packages" / "pkg0000" / "pyproject.toml").is_file()
            assert (staged / f"packages/pkg{count - 1:04d}" / "pyproject.toml").is_file()
            assert not [entry for entry in staged.iterdir() if entry.name.startswith("ctx_")]
        finally:
            cleanup_build_context(context_dir)

    def test_repository_relative_staging_materializes_preserved_directory_modes(
        self, tmp_path: Path
    ) -> None:
        """BuildKit copies each preserved ancestor's mode out of the staged context."""
        root = self._monorepo(tmp_path)
        (root / "packages").chmod(0o701)
        (root / "packages" / "a").chmod(0o700)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )

        context_dir, _ = spec._prepare_build_context()
        try:
            staged = Path(context_dir)
            assert stat.S_IMODE((staged / "packages").stat().st_mode) == 0o701
            assert stat.S_IMODE((staged / "packages" / "a").stat().st_mode) == 0o700
        finally:
            cleanup_build_context(context_dir)

    def test_synthetic_fallback_staging_materializes_preserved_directory_modes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The synthetic pivot carries preserved ancestor modes just like a raw build."""
        root = self._monorepo(tmp_path)
        (root / "packages").chmod(0o750)
        (root / "packages" / "a").chmod(0o700)
        monkeypatch.chdir(root)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (selector,) = _copy_parents_sources(dockerfile, "/app/")
            prefix, _, _ = selector.partition("/./")
            staged = Path(context_dir) / prefix
            assert stat.S_IMODE((staged / "packages").stat().st_mode) == 0o750
            assert stat.S_IMODE((staged / "packages" / "a").stat().st_mode) == 0o700
        finally:
            cleanup_build_context(context_dir)

    def test_repository_relative_parents_copy_shares_bytes_with_a_root_copy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._monorepo(tmp_path)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy(".", "/src")
            .copy("packages/a/pyproject.toml", "/app/", parents=True)
        )
        file_copies = _spy_single_file_copies(monkeypatch)

        context_dir, dockerfile = spec._prepare_build_context(embed_dockerfile=False)
        try:
            assert "COPY . /src" in dockerfile
            assert "COPY --parents packages/a/pyproject.toml /app/" in dockerfile
            # The root copy already staged the manifest; the parents copy reuses it.
            assert file_copies.call_count == 0
            assert (Path(context_dir) / "packages" / "a" / "pyproject.toml").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_synthetic_fallback_hides_the_prefix_behind_the_parent_pivot(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._monorepo(tmp_path)
        monkeypatch.chdir(root)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (selector,) = _copy_parents_sources(dockerfile, "/app/")
            prefix, pivot, preserved = selector.partition("/./")
            assert pivot == "/./"
            assert re.fullmatch(r"ctx_[0-9a-f]{64}", prefix)
            assert preserved == "packages/a/pyproject.toml"
            # BuildKit reads up to the pivot and appends the preserved path, so the
            # staged bytes must sit under the prefix at that same relative path.
            assert (Path(context_dir) / prefix / "packages" / "a" / "pyproject.toml").read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
        finally:
            cleanup_build_context(context_dir)

    def test_synthetic_fallback_directory_keeps_its_own_directory_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._monorepo(tmp_path)
        monkeypatch.chdir(root)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "packages/a", "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (selector,) = _copy_parents_sources(dockerfile, "/app/")
            prefix, _, preserved = selector.partition("/./")
            assert preserved == "packages/a"
            assert (Path(context_dir) / prefix / "packages" / "a" / "pyproject.toml").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_flat_and_parents_copies_of_one_file_stage_separately(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._monorepo(tmp_path)
        monkeypatch.chdir(root)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy("packages/a/pyproject.toml", "/flat/")
            .copy("packages/a/pyproject.toml", "/app/", parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            flat = _copy_targets(dockerfile)["/flat/"]
            (parents_selector,) = _copy_parents_sources(dockerfile, "/app/")
            prefix, _, preserved = parents_selector.partition("/./")
            assert flat != parents_selector
            assert flat.endswith("/pyproject.toml")
            assert preserved == "packages/a/pyproject.toml"
            assert (Path(context_dir) / flat).read_text(encoding="utf-8") == (
                "[project]\nname = 'a'\n"
            )
            assert (Path(context_dir) / prefix / "packages" / "a" / "pyproject.toml").read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
            assert (
                len(
                    [
                        entry
                        for entry in Path(context_dir).iterdir()
                        if entry.name.startswith("ctx_")
                    ]
                )
                == 2
            )
        finally:
            cleanup_build_context(context_dir)

    @pytest.mark.parametrize("parents_first", [False, True], ids=["flat-first", "parents-first"])
    def test_mixed_modes_share_repo_bytes_without_sharing_hash_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parents_first: bool
    ) -> None:
        root = self._monorepo(tmp_path)
        base = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
        if parents_first:
            spec = base.copy("packages/a/pyproject.toml", "/app/", parents=True).copy(
                "packages/a/pyproject.toml", "/flat/"
            )
        else:
            spec = base.copy("packages/a/pyproject.toml", "/flat/").copy(
                "packages/a/pyproject.toml", "/app/", parents=True
            )
        file_copies = _spy_single_file_copies(monkeypatch)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "COPY packages/a/pyproject.toml /flat/" in dockerfile
            assert "COPY --parents packages/a/pyproject.toml /app/" in dockerfile
            assert file_copies.call_count == 1
            assert (Path(context_dir) / "packages" / "a" / "pyproject.toml").is_file()
        finally:
            cleanup_build_context(context_dir)

    def test_fallbacks_preserving_different_paths_from_one_file_do_not_alias(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._monorepo(tmp_path)
        (root / "alias").symlink_to("packages", target_is_directory=True)
        monkeypatch.chdir(root)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False)
            .copy("packages/a/pyproject.toml", "/one/", parents=True)
            .copy("alias/a/pyproject.toml", "/two/", parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (first_selector,) = _copy_parents_sources(dockerfile, "/one/")
            (second_selector,) = _copy_parents_sources(dockerfile, "/two/")
            first_prefix, _, first_preserved = first_selector.partition("/./")
            second_prefix, _, second_preserved = second_selector.partition("/./")
            assert first_prefix != second_prefix
            assert first_preserved == "packages/a/pyproject.toml"
            assert second_preserved == "alias/a/pyproject.toml"
            assert (Path(context_dir) / first_prefix / first_preserved).read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
            assert (Path(context_dir) / second_prefix / second_preserved).read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
        finally:
            cleanup_build_context(context_dir)

    def test_fallbacks_from_distinct_roots_do_not_alias_one_real_file(self, tmp_path: Path) -> None:
        """Equal real files can still need different preserved ancestor modes."""
        outer = tmp_path / "outer"
        inner = outer / "inner"
        shared = inner / "shared" / "a"
        shared.mkdir(parents=True)
        (shared / "pyproject.toml").write_text("[project]\nname = 'shared'\n")
        for root, mode, target in (
            (outer, 0o701, "../inner/shared/a"),
            (inner, 0o755, "../shared/a"),
        ):
            (root / "packages").mkdir()
            (root / "packages").chmod(mode)
            (root / "packages" / "a").symlink_to(target, target_is_directory=True)
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=outer)
            .copy("packages/a/pyproject.toml", "/one/", parents=True)
            .copy("packages/a/pyproject.toml", "/two/", context_dir=inner, parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (first_selector,) = _copy_parents_sources(dockerfile, "/one/")
            (second_selector,) = _copy_parents_sources(dockerfile, "/two/")
            first_prefix, _, first_preserved = first_selector.partition("/./")
            second_prefix, _, second_preserved = second_selector.partition("/./")
            assert first_prefix != second_prefix
            assert (
                stat.S_IMODE((Path(context_dir) / first_prefix / "packages").stat().st_mode)
                == 0o701
            )
            assert (
                stat.S_IMODE((Path(context_dir) / second_prefix / "packages").stat().st_mode)
                == 0o755
            )
            assert (Path(context_dir) / first_prefix / first_preserved).read_text() == (
                "[project]\nname = 'shared'\n"
            )
            assert (Path(context_dir) / second_prefix / second_preserved).read_text() == (
                "[project]\nname = 'shared'\n"
            )
        finally:
            cleanup_build_context(context_dir)

    def test_parent_aware_reverification_catches_a_mutated_file(self, tmp_path: Path) -> None:
        root = self._monorepo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )
        (root / "packages" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'changed'\n", encoding="utf-8"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_parent_aware_reverification_catches_a_mutated_directory(self, tmp_path: Path) -> None:
        root = self._monorepo(tmp_path)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a", "/app/", parents=True
        )
        (root / "packages" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'changed'\n", encoding="utf-8"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_parent_aware_reverification_catches_a_mutated_directory_root_mode(
        self, tmp_path: Path
    ) -> None:
        root = self._monorepo(tmp_path)
        package = root / "packages" / "a"
        package.chmod(0o700)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a", "/app/", parents=True
        )
        package.chmod(0o755)
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    @pytest.mark.parametrize("ancestor", ["packages", "packages/a"])
    def test_parent_aware_reverification_catches_a_mutated_parent_directory_mode(
        self, tmp_path: Path, ancestor: str
    ) -> None:
        root = self._monorepo(tmp_path)
        (root / ancestor).chmod(0o700)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )
        (root / ancestor).chmod(0o755)
        before = _leaked_context_dirs()
        context_dir: str | None = None

        try:
            with pytest.raises(ValueError, match="changed after spec construction"):
                context_dir, _ = spec._prepare_build_context()
        finally:
            if context_dir is not None:
                cleanup_build_context(context_dir)

        assert _leaked_context_dirs() == before

    def test_literal_glob_characters_in_the_preserved_path_are_escaped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "repo"
        (root / "packages" / "a").mkdir(parents=True)
        (root / "packages" / "a" / "artifact[1].toml").write_text("literal\n", encoding="utf-8")
        monkeypatch.chdir(root)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "packages/a/artifact[1].toml", "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (selector,) = _copy_parents_sources(dockerfile, "/app/")
            prefix, _, preserved = selector.partition("/./")
            assert preserved == "packages/a/artifact[[]1].toml"
            assert (Path(context_dir) / prefix / "packages" / "a" / "artifact[1].toml").read_text(
                encoding="utf-8"
            ) == "literal\n"
        finally:
            cleanup_build_context(context_dir)

    def test_ignore_conflict_preserves_each_parent_copy_selection(self, tmp_path: Path) -> None:
        root = self._monorepo(tmp_path)
        (root / "packages" / "a" / "ignored.txt").write_text("excluded\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root)
            .copy("packages/a", "/all/", parents=True)
            .copy("packages/a", "/filtered/", parents=True, ignore=["ignored.txt"])
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (all_selector,) = _copy_parents_sources(dockerfile, "/all/")
            (filtered_selector,) = _copy_parents_sources(dockerfile, "/filtered/")
            all_prefix, all_pivot, all_preserved = all_selector.partition("/./")
            filtered_prefix, filtered_pivot, filtered_preserved = filtered_selector.partition("/./")
            assert all_pivot == filtered_pivot == "/./"
            assert all_prefix != filtered_prefix
            assert all_preserved == filtered_preserved == "packages/a"
            assert (Path(context_dir) / all_prefix / all_preserved / "ignored.txt").is_file()
            assert not (
                Path(context_dir) / filtered_prefix / filtered_preserved / "ignored.txt"
            ).exists()
        finally:
            cleanup_build_context(context_dir)

    def test_conflicting_roots_fall_back_with_the_preserved_relative_path(
        self, tmp_path: Path
    ) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, name in ((first, "a"), (second, "b")):
            (root / "packages" / "a").mkdir(parents=True)
            (root / "packages" / "a" / "pyproject.toml").write_text(
                f"[project]\nname = '{name}'\n", encoding="utf-8"
            )
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=first)
            .copy("packages/a/pyproject.toml", "/one/", parents=True)
            .copy("packages/a/pyproject.toml", "/two/", context_dir=second, parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (first_selector,) = _copy_parents_sources(dockerfile, "/one/")
            (second_selector,) = _copy_parents_sources(dockerfile, "/two/")
            first_prefix, _, first_preserved = first_selector.partition("/./")
            second_prefix, _, second_preserved = second_selector.partition("/./")
            assert first_prefix != second_prefix
            assert first_preserved == second_preserved == "packages/a/pyproject.toml"
            assert (Path(context_dir) / first_prefix / first_preserved).read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
            assert (Path(context_dir) / second_prefix / second_preserved).read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'b'\n"
        finally:
            cleanup_build_context(context_dir)

    def test_differing_ancestor_modes_from_two_roots_fall_back_to_synthetic_paths(
        self, tmp_path: Path
    ) -> None:
        """One staged ancestor path cannot carry two roots' directory modes."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, mode, package in ((first, 0o701, "one"), (second, 0o755, "two")):
            (root / "packages" / package).mkdir(parents=True)
            (root / "packages").chmod(mode)
            (root / "packages" / package / "pyproject.toml").write_text(
                f"[project]\nname = '{package}'\n", encoding="utf-8"
            )
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=first)
            .copy("packages/one/pyproject.toml", "/one/", parents=True)
            .copy("packages/two/pyproject.toml", "/two/", context_dir=second, parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            (first_selector,) = _copy_parents_sources(dockerfile, "/one/")
            (second_selector,) = _copy_parents_sources(dockerfile, "/two/")
            first_prefix, first_pivot, first_preserved = first_selector.partition("/./")
            second_prefix, second_pivot, second_preserved = second_selector.partition("/./")
            assert first_pivot == second_pivot == "/./"
            assert first_prefix != second_prefix
            assert first_preserved == "packages/one/pyproject.toml"
            assert second_preserved == "packages/two/pyproject.toml"
        finally:
            cleanup_build_context(context_dir)

    def test_matching_ancestor_modes_keep_repository_relative_paths(self, tmp_path: Path) -> None:
        """Agreeing ancestor modes stay shareable, so the fallback is not blanket."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, package in ((first, "one"), (second, "two")):
            (root / "packages" / package).mkdir(parents=True)
            (root / "packages").chmod(0o755)
            (root / "packages" / package / "pyproject.toml").write_text(
                f"[project]\nname = '{package}'\n", encoding="utf-8"
            )
        spec = (
            ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=first)
            .copy("packages/one/pyproject.toml", "/one/", parents=True)
            .copy("packages/two/pyproject.toml", "/two/", context_dir=second, parents=True)
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert _copy_parents_sources(dockerfile, "/one/") == ["packages/one/pyproject.toml"]
            assert _copy_parents_sources(dockerfile, "/two/") == ["packages/two/pyproject.toml"]
            staged = Path(context_dir)
            assert (staged / "packages" / "one" / "pyproject.toml").is_file()
            assert (staged / "packages" / "two" / "pyproject.toml").is_file()
            assert stat.S_IMODE((staged / "packages").stat().st_mode) == 0o755
        finally:
            cleanup_build_context(context_dir)

    def test_synthetic_prefix_is_host_path_independent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        selectors: list[list[str]] = []
        for name in ("first", "second"):
            root = tmp_path / name / "repo"
            (root / "packages" / "a").mkdir(parents=True)
            (root / "packages" / "a" / "pyproject.toml").write_text(
                "[project]\nname = 'demo'\n", encoding="utf-8"
            )
            monkeypatch.chdir(root)
            spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
                "packages/a/pyproject.toml", "/app/", parents=True
            )
            context_dir, dockerfile = spec._prepare_build_context()
            try:
                selectors.append(_copy_parents_sources(dockerfile, "/app/"))
            finally:
                cleanup_build_context(context_dir)

        assert selectors[0] == selectors[1]


class TestCopyParentsGlobMatchSet:
    """A staged glob copy proves the files it matched are still the same files."""

    @staticmethod
    def _repo(tmp_path: Path) -> Path:
        root = tmp_path / "repo"
        for name in ("a", "b"):
            (root / "packages" / name).mkdir(parents=True)
            (root / "packages" / name / "pyproject.toml").write_text(
                f"[project]\nname = '{name}'\n", encoding="utf-8"
            )
        return root

    @staticmethod
    def _spec(root: Path) -> ImageSpec:
        return ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/*/pyproject.toml", "/app/", parents=True
        )

    def _assert_match_set_drift(self, spec: ImageSpec, *fragments: str) -> str:
        """Stage ``spec`` and return the bounded drift error it must raise."""
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction") as exc_info:
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before
        message = str(exc_info.value)
        for fragment in fragments:
            assert fragment in message
        return message

    def test_an_unchanged_match_set_stages_every_matched_source(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = self._spec(root)

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert _copy_parents_sources(dockerfile, "/app/") == [
                "packages/a/pyproject.toml",
                "packages/b/pyproject.toml",
            ]
            assert (Path(context_dir) / "packages" / "a" / "pyproject.toml").read_text(
                encoding="utf-8"
            ) == "[project]\nname = 'a'\n"
        finally:
            cleanup_build_context(context_dir)

    def test_an_expanded_match_with_glob_characters_stages_as_a_literal(
        self, tmp_path: Path
    ) -> None:
        root = self._repo(tmp_path)
        (root / "packages" / "a" / "artifact[1].toml").write_text("literal = 1\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/*/artifact*.toml", "/app/", parents=True
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert _copy_parents_sources(dockerfile, "/app/") == ["packages/a/artifact[[]1].toml"]
            staged = Path(context_dir) / "packages" / "a"
            assert (staged / "artifact[1].toml").read_text(encoding="utf-8") == "literal = 1\n"
            assert not (staged / "artifact1.toml").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_a_file_matching_the_pattern_added_later_is_rejected(self, tmp_path: Path) -> None:
        """A new workspace manifest must not silently join an already-hashed COPY."""
        root = self._repo(tmp_path)
        spec = self._spec(root)
        (root / "packages" / "c").mkdir()
        (root / "packages" / "c" / "pyproject.toml").write_text(
            "[project]\nname = 'c'\n", encoding="utf-8"
        )

        message = self._assert_match_set_drift(
            spec,
            "packages/*/pyproject.toml",
            "expected 2 matched path(s), got 3",
            "packages/c/pyproject.toml",
        )
        # Only the first change is reported, never the whole matched set.
        assert "packages/b/pyproject.toml" not in message

    def test_a_matched_file_removed_later_is_rejected(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = self._spec(root)
        (root / "packages" / "b" / "pyproject.toml").unlink()

        self._assert_match_set_drift(
            spec,
            "expected 2 matched path(s), got 1",
            "packages/b/pyproject.toml' is no longer matched",
        )

    def test_a_matched_file_renamed_later_is_rejected(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = self._spec(root)
        (root / "packages" / "b").rename(root / "packages" / "renamed")

        self._assert_match_set_drift(
            spec,
            "expected 2 matched path(s), got 2",
            "expected 'packages/b/pyproject.toml', got 'packages/renamed/pyproject.toml'",
        )

    def test_a_pattern_matching_nothing_at_build_time_is_rejected(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        spec = self._spec(root)
        shutil.rmtree(root / "packages")

        self._assert_match_set_drift(
            spec,
            "expected 2 matched path(s), got 0",
            "copy() glob source 'packages/*/pyproject.toml' matched nothing",
        )

    def test_a_later_zero_match_reports_matches_from_earlier_patterns(self, tmp_path: Path) -> None:
        root = self._repo(tmp_path)
        (root / "services" / "a").mkdir(parents=True)
        (root / "services" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'service'\n", encoding="utf-8"
        )
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ("packages/*/pyproject.toml", "services/*/pyproject.toml"),
            "/app/",
            parents=True,
        )
        shutil.rmtree(root / "services")

        self._assert_match_set_drift(
            spec,
            "expected 3 matched path(s), got 2",
            "first differing path 'services/a/pyproject.toml' is no longer matched",
        )

    def test_a_matched_source_replaced_by_a_symlink_is_rejected(self, tmp_path: Path) -> None:
        """Re-expansion keeps the symlink containment rule the snapshot was built with."""
        root = self._repo(tmp_path)
        spec = self._spec(root)
        manifest = root / "packages" / "b" / "pyproject.toml"
        manifest.unlink()
        manifest.symlink_to(root / "packages" / "a" / "pyproject.toml")
        before = _leaked_context_dirs()

        with pytest.raises(SpecValidationError, match="is a symlink"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before

    def test_drift_is_rejected_without_an_explicit_context_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Revalidate a ``context_dir=None`` glob against the active working directory.

        Build staging re-expands the pattern against the current working directory
        and rejects match-set drift.
        """
        root = self._repo(tmp_path)
        monkeypatch.chdir(root)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            "packages/*/pyproject.toml", "/app/", parents=True
        )
        (root / "packages" / "c").mkdir()
        (root / "packages" / "c" / "pyproject.toml").write_text(
            "[project]\nname = 'c'\n", encoding="utf-8"
        )

        self._assert_match_set_drift(spec, "expected 2 matched path(s), got 3")

    @pytest.mark.parametrize("parents", [False, True], ids=["without-parents", "with-parents"])
    @pytest.mark.parametrize(
        ("hash_copies", "copy_kwargs"),
        [
            pytest.param(True, {"content_hash": "sha256:abc"}, id="explicit-hash"),
            pytest.param(False, {}, id="hash-copies-off"),
        ],
    )
    def test_an_unhashed_glob_advises_the_expanding_spelling(
        self, tmp_path: Path, parents: bool, hash_copies: bool, copy_kwargs: dict[str, str]
    ) -> None:
        """An unhashed glob stays raw, so staging names the way to expand it."""
        root = self._repo(tmp_path)
        spec = ImageSpec.from_registry(
            "python:3.12", pin_digest=False, context_dir=root, hash_copies=hash_copies
        ).copy("packages/*/pyproject.toml", "/app/", parents=parents, **copy_kwargs)
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError, match="does not exist at build time") as exc_info:
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before
        message = str(exc_info.value)
        assert "list the literal paths it should match" in message
        assert "drop content_hash= and pass parents=True" in message
        assert "hash_copies=True" in message

    def test_mixed_literal_and_glob_sources_keep_literal_first_revalidation(
        self, tmp_path: Path
    ) -> None:
        """A literal metacharacter path is not expanded beside a real glob source."""
        root = self._repo(tmp_path)
        (root / "packages" / "a" / "artifact[1].toml").write_text("literal\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            ("packages/a/artifact[1].toml", "packages/*/pyproject.toml"),
            "/app/",
            parents=True,
        )
        layer = spec.layers[0]
        assert isinstance(layer, Copy)
        assert layer.source_patterns == (
            "packages/a/artifact[1].toml",
            "packages/*/pyproject.toml",
        )
        (root / "packages" / "a" / "artifact1.toml").write_text("lookalike\n", encoding="utf-8")

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert _copy_parents_sources(dockerfile, "/app/") == [
                "packages/a/artifact[[]1].toml",
                "packages/a/pyproject.toml",
                "packages/b/pyproject.toml",
            ]
            assert (Path(context_dir) / "packages" / "a" / "artifact[1].toml").is_file()
            assert not (Path(context_dir) / "packages" / "a" / "artifact1.toml").exists()
        finally:
            cleanup_build_context(context_dir)

    def test_changed_contents_are_rejected_when_the_match_set_is_unchanged(
        self, tmp_path: Path
    ) -> None:
        """Match-set revalidation complements rather than replaces byte verification."""
        root = self._repo(tmp_path)
        spec = self._spec(root)
        (root / "packages" / "b" / "pyproject.toml").write_text(
            "[project]\nname = 'changed'\n", encoding="utf-8"
        )

        before = _leaked_context_dirs()
        with pytest.raises(ValueError, match="changed after spec construction") as exc_info:
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before
        assert "copy() glob source(s)" not in str(exc_info.value)

    def test_a_literal_path_appearing_later_supersedes_its_glob_interpretation(
        self, tmp_path: Path
    ) -> None:
        """Literal-first revalidation catches a new exact spelling of an expanded pattern."""
        root = self._repo(tmp_path)
        pattern = "packages/a/artifact[1].toml"
        matched = root / "packages" / "a" / "artifact1.toml"
        matched.write_text("glob match\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            pattern, "/app/", parents=True
        )
        (root / "packages" / "a" / "artifact[1].toml").write_text(
            "literal match\n", encoding="utf-8"
        )

        self._assert_match_set_drift(
            spec,
            "expected 1 matched path(s), got 1",
            f"expected 'packages/a/artifact1.toml', got '{pattern}'",
        )

    def test_an_unexpanded_literal_glob_spelling_is_not_revalidated(self, tmp_path: Path) -> None:
        """A literal-only layer keeps its missing-source behavior instead of expanding."""
        root = self._repo(tmp_path)
        literal = root / "packages" / "a" / "artifact[1].toml"
        literal.write_text("literal\n", encoding="utf-8")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False, context_dir=root).copy(
            "packages/a/artifact[1].toml", "/app/", parents=True
        )
        layer = spec.layers[0]
        assert isinstance(layer, Copy)
        assert layer.source_patterns == ()
        literal.unlink()
        (root / "packages" / "a" / "artifact1.toml").write_text("lookalike\n", encoding="utf-8")
        before = _leaked_context_dirs()

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context()

        assert _leaked_context_dirs() == before


class TestGlobalArgBuildContext:
    """The rendered build Dockerfile carries the file-global ``ARG`` prelude."""

    def test_the_build_context_dockerfile_matches_the_public_render(self) -> None:
        base = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("APP", "app1")
            .with_stage("base")
        )
        builder = (
            ImageSpec.from_stage(base).arg("APP").run_commands("echo $APP").with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .global_arg("TIER", "web")
            .copy_from_stage(builder, "/out", "/out")
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert dockerfile == spec.to_dockerfile()
            assert dockerfile.startswith(
                "# syntax=docker/dockerfile:1.7\n"
                "ARG APP=app1\n"
                "ARG TIER=web\n"
                "\n"
                "FROM alpine:3.20 AS base\n"
            )
        finally:
            cleanup_build_context(context_dir)

    def test_a_targeted_build_context_carries_the_complete_file_prelude(self) -> None:
        sibling = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("SIBLING", "s")
            .with_stage("sibling")
        )
        builder = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("BASE_ONLY", "b")
            .with_stage("builder")
        )
        spec = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .global_arg("APP", "a")
            .copy_from_stage(sibling, "/sibling", "/sibling")
            .copy_from_stage(builder, "/out", "/out")
        )

        context_dir, dockerfile = spec._prepare_build_context(target_stage="builder")
        try:
            prelude = [line for line in dockerfile.splitlines() if line.startswith("ARG ")]
            assert prelude == ["ARG SIBLING=s", "ARG BASE_ONLY=b", "ARG APP=a"]
            assert "FROM alpine:3.20 AS builder\n" in dockerfile
            assert "AS sibling" not in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_a_composed_target_build_context_matches_its_public_render(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("base")
        api = ImageSpec.from_stage(base).global_arg("APP", "api").with_stage("api")
        worker = ImageSpec.from_stage(base).global_arg("JOB", "migrate").with_stage("worker")
        df = DockerfileSpec.from_stages(api, worker)
        handle = df.stage("api").spec

        context_dir, dockerfile = handle._prepare_build_context()
        try:
            assert dockerfile == handle.to_dockerfile()
            assert dockerfile.split("FROM", 1)[0] == df.to_dockerfile().split("FROM", 1)[0]
            assert "AS worker" not in dockerfile
        finally:
            cleanup_build_context(context_dir)


class TestPresentationCommentBuildContext:
    """A build-context Dockerfile never carries presentation-only comments."""

    def test_comments_render_publicly_and_stay_out_of_the_build_context(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="Stage rationale.")
            .comment("Step rationale.")
            .run_commands("echo hi")
            .comment("Trailing rationale.")
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert dockerfile == (
                "# syntax=docker/dockerfile:1.7\n"
                "FROM alpine:3.20\n"
                "\n"
                '# run_commands("echo hi")\n'
                "RUN echo hi\n"
            )
            rendered = spec.to_dockerfile()
            assert rendered.count("# Stage rationale.") == 1
            assert rendered.count("# Step rationale.") == 1
            assert rendered.count("# Trailing rationale.") == 1
        finally:
            cleanup_build_context(context_dir)

    def test_staged_copy_build_context_omits_every_presentation_comment(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "app.py"
        source.write_text("print('hi')\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="Stage rationale.")
            .comment("Copy rationale.")
            .copy(str(source), "/app/app.py")
            .comment("Trailing rationale.")
        )

        context_dir, dockerfile = spec._prepare_build_context()
        try:
            assert "Stage rationale." not in dockerfile
            assert "Copy rationale." not in dockerfile
            assert "Trailing rationale." not in dockerfile
            assert (Path(context_dir) / "Dockerfile").read_text(encoding="utf-8") == dockerfile
            assert "COPY " in dockerfile
        finally:
            cleanup_build_context(context_dir)

    def test_a_composed_handle_build_context_omits_every_stage_comment(self) -> None:
        base = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, comment="Shared base."
        ).with_stage("base")
        api = (
            ImageSpec.from_stage(base, comment="API target.")
            .run_commands("echo api")
            .with_stage("api")
        )
        handle = DockerfileSpec.from_stages(api).stage("api").spec

        context_dir, dockerfile = handle._prepare_build_context()
        try:
            assert "# Shared base." not in dockerfile
            assert "# API target." not in dockerfile
            assert "# Shared base." in handle.to_dockerfile()
        finally:
            cleanup_build_context(context_dir)
