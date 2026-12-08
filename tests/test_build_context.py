"""Build-context staging: determinism across processes and temp-dir hygiene."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from docker.errors import ImageNotFound

import containerspec.spec as spec_mod
from containerspec import BuildError, ImageSpec, MissingToolError

_CONTEXT_PREFIX = "containerspec-context-"

_STAGE_SCRIPT = """
import shutil, sys
from containerspec import ImageSpec

src = sys.argv[1]
spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(src, "/app/app.py")
context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
try:
    sys.stdout.write(dockerfile)
finally:
    shutil.rmtree(context_dir, ignore_errors=True)
"""


# Exercises the naming helper directly, so it can cover source strings that the
# COPY path allowlist rejects before they ever reach a Dockerfile.
_NAME_SCRIPT = """
import sys
from containerspec._staging import staged_name
from pathlib import PurePosixPath

for src in sys.argv[1:]:
    sys.stdout.write(staged_name(src, basename=PurePosixPath(src).name) + "\\n")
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


def _run_with_seed(script: str, args: list[str], seed: str) -> str:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        check=True,
        env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "PYTHONIOENCODING": "utf-8"},
    )
    return result.stdout


def _stage_with_seed(src: str, seed: str) -> str:
    return _run_with_seed(_STAGE_SCRIPT, [src], seed)


@pytest.fixture(autouse=True)
def _isolate_tempdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Scope ``tempfile.gettempdir()`` to a per-test directory for xdist isolation."""
    isolated = tmp_path / "_tmp"
    isolated.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(isolated))
    return isolated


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


def _staged_entries(context_dir: str) -> list[str]:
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


class TestStagedContextDeterminism:
    def test_staged_names_stable_across_python_hash_seeds(self, tmp_path: Path) -> None:
        """Staged filenames must not depend on PYTHONHASHSEED.

        Built-in ``hash()`` is salted per process for str, so deriving staged
        names from it makes the emitted Dockerfile — and therefore the image the
        backend produces — differ between otherwise identical runs.
        """
        src = tmp_path / "app.py"
        src.write_text("print('hi')\n")

        outputs = {_stage_with_seed(str(src), seed) for seed in ("1", "2", "12345")}

        assert len(outputs) == 1, f"staged Dockerfile varies across hash seeds: {outputs}"
        assert "COPY ctx_" in outputs.pop()

    def test_staged_name_stable_for_awkward_sources(self) -> None:
        """Non-ASCII, whitespace, empty and trailing-separator sources hash stably.

        ``validate_path`` rejects most of these before they reach a Dockerfile,
        so they are exercised against the naming helper directly — the helper
        must not acquire a hidden dependence on locale or hash seed.
        """
        args = list(_TRICKY_SOURCES)

        outputs = {_run_with_seed(_NAME_SCRIPT, args, seed) for seed in ("1", "2", "12345")}

        assert len(outputs) == 1, f"staged names vary across hash seeds: {outputs}"
        names = outputs.pop().splitlines()
        assert len(names) == len(args)
        # Distinct source strings must not collide, including "src" vs "./src"
        # and a path with and without its trailing separator.
        assert len(set(names)) == len(args)

    def test_staged_name_preserves_basename_and_handles_dot_names(self) -> None:
        """Basename is preserved for Docker COPY into dirs; dot/empty names stay contained."""
        from containerspec._staging import staged_name

        staged = staged_name("/tmp/project/pyproject.toml", basename="pyproject.toml")
        assert Path(staged).name == "pyproject.toml"
        assert staged.startswith("ctx_")
        assert staged == staged_name("/tmp/project/pyproject.toml", basename="pyproject.toml")

        special_names = [staged_name(special, basename=special) for special in ("", ".", "..")]
        assert len(set(special_names)) == 3
        for special, name in zip(("", ".", ".."), special_names, strict=True):
            assert name == staged_name(special, basename=special)
            assert name.startswith("ctx_")
            assert "/" not in name
            assert Path(name).parts == (name,)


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
                Path(saved_path).unlink(missing_ok=True)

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

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)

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

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            targets = _copy_targets(dockerfile)
            assert targets["/a"] != targets["/b"]
            assert _staged_entries(context_dir) == sorted({targets["/a"], targets["/b"]})
            assert (Path(context_dir) / targets["/a"] / "mod.py").read_text() == "first\n"
            assert (Path(context_dir) / targets["/b"] / "mod.py").read_text() == "second\n"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_trailing_separator_source_is_staged_and_rewritten(self, tmp_path: Path) -> None:
        """``copy("pkg/", ...)`` must stage under a real basename, not an empty one."""
        src = tmp_path / "pkg"
        src.mkdir()
        (src / "mod.py").write_text("x = 1\n")
        with_sep = f"{src}/"
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(with_sep, "/a")

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged = _staged_entries(context_dir)
            assert staged == [_copy_targets(dockerfile)["/a"]]
            assert staged[0].endswith("/pkg")
            assert (Path(context_dir) / staged[0] / "mod.py").read_text() == "x = 1\n"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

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

        context_dir, dockerfile = runtime._prepare_build_context(runtime.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)


class TestStagedContextLiteralGlobSource:
    def test_bracket_filename_is_staged_verbatim_and_referenced_escaped(
        self, tmp_path: Path
    ) -> None:
        """Docker must read the staged literal filename literally, not as a class."""
        src = tmp_path / "artifact[1].whl"
        src.write_bytes(b"wheel-bytes")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(src), "/app/")

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            assert staged[0].endswith("/artifact[1].whl")
            assert _copy_targets(dockerfile)["/app/"] == staged[0].replace("[", "[[]")
            assert (Path(context_dir) / staged[0]).read_bytes() == b"wheel-bytes"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_multi_source_copy_escapes_each_literal_glob_filename(self, tmp_path: Path) -> None:
        filenames = ("artifact[1].whl", "wheel*.whl", "package?.whl", "weird[*]?.txt", "uv.lock")
        sources = [tmp_path / name for name in filenames]
        for source in sources:
            source.write_bytes(b"source-bytes")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            [str(source) for source in sources], "/app/"
        )

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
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
            ) == [Path(entry) for entry in _staged_entries(context_dir)]
            for token, filename in zip(referenced, filenames, strict=True):
                staged = Path(context_dir) / Path(token).parent / filename
                assert staged.read_bytes() == b"source-bytes"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)


class TestStagedContextSymlinksAndIntegrity:
    def test_intra_tree_symlinks_are_staged_verbatim(self, tmp_path: Path) -> None:
        """Intra-tree relative links stay links: sibling, parent, cycle, dangling, loop."""
        root = tmp_path / "tree"
        (root / "sub").mkdir(parents=True)
        (root / "target.txt").write_text("hello\n")
        (root / "link.txt").symlink_to("target.txt")
        (root / "sub" / "up.txt").symlink_to("../target.txt")
        (root / "loop").symlink_to(".")
        (root / "dangling.txt").symlink_to("missing.txt")
        (root / "ping").symlink_to("pong")
        (root / "pong").symlink_to("ping")

        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(str(root), "/app")
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert os.readlink(staged_root / "link.txt") == "target.txt"
            assert os.readlink(staged_root / "sub" / "up.txt") == "../target.txt"
            assert os.readlink(staged_root / "loop") == "."
            assert os.readlink(staged_root / "dangling.txt") == "missing.txt"
            assert os.readlink(staged_root / "ping") == "pong"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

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
            spec._prepare_build_context(spec.to_dockerfile())

        assert _leaked_context_dirs() == before

    @pytest.mark.parametrize(
        ("link_rel", "target"),
        [
            pytest.param("link.txt", "/etc/hostname", id="absolute-target"),
            pytest.param("link.txt", "../outside.txt", id="parent-escape"),
            pytest.param("sub/link.txt", "../../sub/target.txt", id="escape-and-reenter"),
        ],
    )
    def test_escaping_symlink_rejected_at_staging(
        self, tmp_path: Path, link_rel: str, target: str
    ) -> None:
        """content_hash= skips construction-time hashing, never containment validation."""
        tree = tmp_path / "tree"
        (tree / "sub").mkdir(parents=True)
        (tmp_path / "outside.txt").write_text("outside\n")
        (tree / link_rel).symlink_to(target)
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(tree), "/app", content_hash="sha256:abc"
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree") as exc_info:
            spec._prepare_build_context(spec.to_dockerfile())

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
                spec._prepare_build_context(spec.to_dockerfile())

        leaked = _leaked_context_dirs() - before
        for path in leaked:
            shutil.rmtree(path, ignore_errors=True)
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
            spec._prepare_build_context(spec.to_dockerfile())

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
            spec._prepare_build_context(spec.to_dockerfile())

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
            spec._prepare_build_context(spec.to_dockerfile())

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
            spec._prepare_build_context(spec.to_dockerfile())

        assert _leaked_context_dirs() == before

    def test_source_path_through_a_file_fails_at_staging(self, tmp_path: Path) -> None:
        """A path shaped like ``file/child`` reports the missing source, not a raw OS error."""
        not_a_dir = tmp_path / "app.py"
        not_a_dir.write_text("print(1)\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            f"{not_a_dir}/nested.txt", "/app/nested.txt", content_hash="sha256:abc"
        )

        with pytest.raises(FileNotFoundError, match="does not exist at build time"):
            spec._prepare_build_context(spec.to_dockerfile())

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
            spec._prepare_build_context(spec.to_dockerfile())

        assert str(tree / "leak.txt") in str(exc_info.value)
        assert _leaked_context_dirs() == before

    def test_empty_explicit_content_hash_still_stages_local_path(self, tmp_path: Path) -> None:
        src = tmp_path / "data.txt"
        src.write_text("hello\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/data.txt", content_hash=""
        )

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            assert context_dir != "."
            targets = _copy_targets(dockerfile)
            assert targets["/app/data.txt"].startswith("ctx_")
            assert (Path(context_dir) / targets["/app/data.txt"]).read_text() == "hello\n"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_copy_rewrite_count_mismatch_fails_closed(self, tmp_path: Path) -> None:
        src = tmp_path / "app.py"
        src.write_text("print(1)\n")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app/app.py"
        )
        altered_dockerfile = "FROM python:3.12\n"
        before = _leaked_context_dirs()

        with pytest.raises(RuntimeError, match="Failed to rewrite all COPY instructions"):
            spec._prepare_build_context(altered_dockerfile)

        assert _leaked_context_dirs() == before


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

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_mutated_multi_source_member_fails_reverification(self, tmp_path: Path) -> None:
        """A tree that changed after construction must fail re-verification and clean up."""
        spec, first_tree, _, _ = self._spec(tmp_path)
        (first_tree / "mod.py").write_text("x = 2\n")
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context(spec.to_dockerfile())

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
            spec._prepare_build_context(spec.to_dockerfile())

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

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert (staged_root / "app.py").read_text() == "print(1)\n"
            assert os.readlink(staged_root / "link.txt") == "target.txt"
            assert not (staged_root / "cache.pyc").exists()
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert (staged_root / "app.py").read_text() == "print(1)\n"
            assert not os.path.lexists(staged_root / "leak.txt")
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged = _staged_entries(context_dir)
            assert len(staged) == 1
            targets = _copy_targets(dockerfile)
            assert targets["/a"] == staged[0]
            assert targets["/b"] == staged[0]
            assert not (Path(context_dir) / staged[0] / "skip.pyc").exists()
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_same_source_copied_to_multiple_destinations_hashes_staged_tree_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import containerspec.spec as spec_module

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

        real_hash_staged_copy_sources = spec_module.hash_staged_copy_sources
        call_count = 0

        def _spy_hash_staged_copy_sources(
            pairs: list[tuple[str, Path]], *, ignore: tuple[str, ...] = ()
        ) -> str:
            nonlocal call_count
            call_count += 1
            return real_hash_staged_copy_sources(pairs, ignore=ignore)

        monkeypatch.setattr(spec_module, "hash_staged_copy_sources", _spy_hash_staged_copy_sources)

        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            assert call_count == 1
            targets = _copy_targets(dockerfile)
            assert targets["/a"] == targets["/b"] == targets["/c"]
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_cached_staged_hash_still_rejects_mismatched_second_layer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A cached staged hash must still be checked against every layer's expected hash."""
        import containerspec.spec as spec_module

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

        real_hash_staged_copy_sources = spec_module.hash_staged_copy_sources
        call_count = 0

        def _spy_hash_staged_copy_sources(
            pairs: list[tuple[str, Path]], *, ignore: tuple[str, ...] = ()
        ) -> str:
            nonlocal call_count
            call_count += 1
            return real_hash_staged_copy_sources(pairs, ignore=ignore)

        monkeypatch.setattr(spec_module, "hash_staged_copy_sources", _spy_hash_staged_copy_sources)
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="changed after spec construction"):
            spec._prepare_build_context(spec.to_dockerfile())

        assert call_count == 1
        assert _leaked_context_dirs() == before

    def test_explicit_hash_single_file_with_ignore_fails_at_staging(self, tmp_path: Path) -> None:
        pyc = tmp_path / "cache.pyc"
        pyc.write_bytes(b"pyc")
        spec = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(pyc), "/app/cache.pyc", content_hash="sha256:abc", ignore=["*.pyc"]
        )
        before = _leaked_context_dirs()

        with pytest.raises(ValueError, match="apply only to directory sources"):
            spec._prepare_build_context(spec.to_dockerfile())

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

        with pytest.raises(ValueError, match="apply only to directory sources"):
            spec._prepare_build_context(spec.to_dockerfile())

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            copy_line = next(line for line in dockerfile.splitlines() if line.startswith("COPY "))
            _, staged_dir_rel, staged_readme_rel, dest = copy_line.split(" ")
            assert dest == "/app/"
            staged_dir = Path(context_dir) / staged_dir_rel
            assert (staged_dir / "keep.py").read_text() == "x = 1\n"
            assert not (staged_dir / "drop.pyc").exists()
            assert (Path(context_dir) / staged_readme_rel).read_text() == "# docs\n"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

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
        monkeypatch.setattr(spec_mod.time, "monotonic", lambda: next(ticks))

        with caplog.at_level(logging.DEBUG, logger="containerspec"):
            context_dir, _ = spec._prepare_build_context(spec.to_dockerfile())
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
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_staged_name_with_ignore_differs_from_plain(self) -> None:
        from containerspec._staging import staged_name

        plain = staged_name("./src", basename="src")
        filtered = staged_name("./src", basename="src", ignore=("*.pyc",))
        other = staged_name("./src", basename="src", ignore=("*.log",))
        assert plain != filtered
        assert filtered != other
        assert filtered.endswith("/src")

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
        context_dir, dockerfile = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged_root = Path(context_dir) / _copy_targets(dockerfile)["/app"]
            assert not (staged_root / "build").exists()
            assert (staged_root / "scripts" / "build").read_text() == "#!/bin/sh\necho ok\n"
            assert os.readlink(staged_root / "links" / "build") == "../target_dir"
        finally:
            shutil.rmtree(context_dir, ignore_errors=True)

    def test_staged_context_segment_aware_glob_ignore(self, tmp_path: Path) -> None:
        src = tmp_path / "app"
        (src / "sub" / "deep").mkdir(parents=True)
        (src / "sub" / "a.py").write_text("a = 1\n")
        (src / "sub" / "deep" / "b.py").write_text("b = 2\n")

        spec_single = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["sub/*.py"]
        )
        ctx1, df1 = spec_single._prepare_build_context(spec_single.to_dockerfile())
        try:
            staged_root = Path(ctx1) / _copy_targets(df1)["/app"]
            assert not (staged_root / "sub" / "a.py").exists()
            assert (staged_root / "sub" / "deep" / "b.py").exists()
        finally:
            shutil.rmtree(ctx1, ignore_errors=True)

        spec_double = ImageSpec.from_registry("python:3.12", pin_digest=False).copy(
            str(src), "/app", ignore=["sub/**/*.py"]
        )
        ctx2, df2 = spec_double._prepare_build_context(spec_double.to_dockerfile())
        try:
            staged_root = Path(ctx2) / _copy_targets(df2)["/app"]
            assert not (staged_root / "sub" / "a.py").exists()
            assert not (staged_root / "sub" / "deep" / "b.py").exists()
        finally:
            shutil.rmtree(ctx2, ignore_errors=True)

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
        ctx, df = spec._prepare_build_context(spec.to_dockerfile())
        try:
            staged_root = Path(ctx) / _copy_targets(df)["/app"]
            assert not (staged_root / "dist").exists()
            assert (staged_root / "sub" / "dist" / "nested.bin").read_bytes() == b"nested"
            assert not (staged_root / "out.txt").exists()
            assert (staged_root / "sub" / "out.txt").read_text() == "nested-out\n"
        finally:
            shutil.rmtree(ctx, ignore_errors=True)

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
        ctx, df = spec._prepare_build_context(spec.to_dockerfile())
        try:
            assert (Path(ctx) / "Dockerfile").read_bytes() == df.encode("utf-8")
            assert "café 日本語" in df
        finally:
            shutil.rmtree(ctx, ignore_errors=True)
