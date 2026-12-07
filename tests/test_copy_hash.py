"""Unit tests for copy() content hashing and validation errors. No Docker required."""

from __future__ import annotations

from pathlib import Path

import pytest


class TestCopyContentHash:
    @pytest.mark.asyncio
    async def test_copy_content_change_busts_cache(self, tmp_path: Path) -> None:
        """Changing a copied file's content produces a different hash -> different tag."""
        from containerspec import ImageSpec

        app_py = tmp_path / "app.py"
        app_py.write_text("print('v1')")
        spec_v1 = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy(str(app_py), "/app/app.py")
            .entrypoint([])
        )
        tag_v1 = spec_v1.tag("test-copy", client=None)

        app_py.write_text("print('v2')")
        spec_v2 = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .copy(str(app_py), "/app/app.py")
            .entrypoint([])
        )
        tag_v2 = spec_v2.tag("test-copy", client=None)

        assert tag_v1 != tag_v2, "Different file content should produce different tags"


class TestCopyUserHash:
    def test_copy_with_explicit_hash(self) -> None:
        """copy() with content_hash= doesn't require file to exist."""
        from containerspec import ImageSpec

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "remote://file.py", "/app/file.py", content_hash="sha256:abc123"
        )
        assert spec.layers[0].content_hash == "sha256:abc123"

    def test_copy_explicit_hash_in_payload(self) -> None:
        """User-provided hash appears in canonical payload."""
        from containerspec import ImageSpec

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "remote://file.py", "/app/file.py", content_hash="sha256:abc123"
        )
        payload = spec._canonical_payload(client=None)
        copy_layer = next(layer for layer in payload["layers"] if layer["type"] == "copy")
        assert copy_layer["content_hash"] == "sha256:abc123"

    def test_copy_different_explicit_hashes_different_tag(self) -> None:
        """Different user-provided hashes produce different tags."""
        from containerspec import ImageSpec

        spec_a = ImageSpec.from_registry("base", pin_digest=False).copy(
            "file.py", "/app/file.py", content_hash="sha256:aaa"
        )
        spec_b = ImageSpec.from_registry("base", pin_digest=False).copy(
            "file.py", "/app/file.py", content_hash="sha256:bbb"
        )
        assert spec_a.tag("test", client=None) != spec_b.tag("test", client=None)


class TestValidationErrors:
    def test_copy_missing_file_no_hash_raises(self) -> None:
        """copy() with missing file and no content_hash raises FileNotFoundError."""
        from containerspec import ImageSpec

        with pytest.raises(FileNotFoundError, match="does not exist"):
            ImageSpec.from_registry("base", pin_digest=False).copy("/nonexistent", "/app")

    def test_build_error_has_context(self) -> None:
        """BuildError includes cmd and stderr for diagnostics."""
        from containerspec.backends import BuildError

        err = BuildError("test failed", cmd=["docker", "build"], stderr="some error")
        assert err.cmd == ["docker", "build"]
        assert err.stderr == "some error"
        assert "docker build" in str(err)
        assert "some error" in str(err)


class TestHashPathIntegrity:
    def test_length_framing_prevents_path_content_boundary_collision(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        (dir_a / "a").write_bytes(b"bc")
        (dir_b / "ab").write_bytes(b"c")
        assert _hash_path(str(dir_a)) != _hash_path(str(dir_b))

    def test_file_mode_change_updates_hash(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        script = tmp_path / "run.sh"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o644)
        hash_before = _hash_path(str(script))
        script.chmod(0o755)
        hash_after = _hash_path(str(script))
        assert hash_before != hash_after

    def test_directory_file_mode_change_updates_hash(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        pkg = tmp_path / "pkg"
        pkg.mkdir()
        script = pkg / "entry.sh"
        script.write_text("#!/bin/sh\n")
        script.chmod(0o644)
        hash_before = _hash_path(str(pkg))
        script.chmod(0o755)
        hash_after = _hash_path(str(pkg))
        assert hash_before != hash_after

    def test_empty_directory_changes_hash(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        root = tmp_path / "tree"
        root.mkdir()
        (root / "file.txt").write_text("data")
        hash_without_empty = _hash_path(str(root))
        (root / "empty_sub").mkdir()
        hash_with_empty = _hash_path(str(root))
        assert hash_without_empty != hash_with_empty

    def test_symlink_cycle_terminates_and_hashes_link_target(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        root = tmp_path / "cyclic"
        root.mkdir()
        (root / "data.txt").write_text("hello")
        loop = root / "loop"
        loop.symlink_to("..")
        h1 = _hash_path(str(root))
        assert len(h1) == 64

        loop.unlink()
        loop.symlink_to(".")
        h2 = _hash_path(str(root))
        assert h1 != h2

    def test_broken_symlink_hashes_without_error(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        broken = tmp_path / "dangling"
        broken.symlink_to("/nonexistent/target/path")
        h = _hash_path(str(broken))
        assert len(h) == 64

    def test_large_file_streamed_in_chunks_detects_tail_change(self, tmp_path: Path) -> None:
        from containerspec.spec import _hash_path

        big = tmp_path / "blob.bin"
        prefix = b"x" * (65536 * 2 + 17)
        big.write_bytes(prefix + b"A")
        h1 = _hash_path(str(big))
        big.write_bytes(prefix + b"B")
        h2 = _hash_path(str(big))
        assert h1 != h2

    def test_multi_source_copy_hashes_all_sources(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        a = tmp_path / "pyproject.toml"
        b = tmp_path / "uv.lock"
        a.write_text("name = 'demo'\n")
        b.write_text("version = 1\n")

        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy([str(a), str(b)], "/app/")
        b.write_text("version = 2\n")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy([str(a), str(b)], "/app/")
        assert spec1.content_hash(client=None) != spec2.content_hash(client=None)


class TestCopyIgnoreHashing:
    def test_modifying_or_adding_ignored_files_does_not_change_hash(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "pkg").mkdir(parents=True)
        (project / "main.py").write_text("print('ok')\n")
        (project / "pkg" / "mod.py").write_text("x = 1\n")
        pycache = project / "__pycache__"
        pycache.mkdir()
        (pycache / "main.cpython-312.pyc").write_bytes(b"\x00\x01")
        node_modules = project / "node_modules" / "leftpad"
        node_modules.mkdir(parents=True)
        (node_modules / "index.js").write_text("module.exports = 1;\n")

        ignore = ["__pycache__", "*.pyc", "node_modules/"]
        spec_before = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=ignore
        )

        (pycache / "main.cpython-312.pyc").write_bytes(b"\xff\xfe\xfd")
        (node_modules / "extra.js").write_text("module.exports = 2;\n")
        (project / "stray.pyc").write_bytes(b"bytecode")
        nested_cache = project / "pkg" / "__pycache__"
        nested_cache.mkdir()
        (nested_cache / "mod.cpython-312.pyc").write_bytes(b"nested")

        spec_after = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=ignore
        )
        assert spec_before.content_hash(client=None) == spec_after.content_hash(client=None)

    def test_modifying_non_ignored_file_changes_hash(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        project.mkdir()
        app_py = project / "app.py"
        app_py.write_text("v = 1\n")
        (project / "ignored.pyc").write_bytes(b"abc")

        ignore = ["*.pyc", "__pycache__"]
        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=ignore
        )
        app_py.write_text("v = 2\n")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=ignore
        )
        assert spec1.content_hash(client=None) != spec2.content_hash(client=None)

    def test_relative_path_ignore_pattern_matches_exact_subpath(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "sub").mkdir(parents=True)
        (project / "other").mkdir(parents=True)
        (project / "sub" / "gen.txt").write_text("v1")
        (project / "other" / "gen.txt").write_text("keep")

        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.txt"]
        )
        (project / "sub" / "gen.txt").write_text("v2")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.txt"]
        )
        assert spec1.content_hash(client=None) == spec2.content_hash(client=None)

        (project / "other" / "gen.txt").write_text("changed")
        spec3 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.txt"]
        )
        assert spec2.content_hash(client=None) != spec3.content_hash(client=None)

    def test_different_ignore_patterns_produce_different_hashes(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        project.mkdir()
        (project / "app.py").write_text("print(1)\n")

        spec_a = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*.pyc"]
        )
        spec_b = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*.log"]
        )
        spec_a_reordered = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*.pyc", "*.pyc"]
        )
        assert spec_a.content_hash(client=None) != spec_b.content_hash(client=None)
        assert spec_a.content_hash(client=None) == spec_a_reordered.content_hash(client=None)

    def test_negation_ignore_pattern_raises_value_error(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        project.mkdir()
        (project / "keep.txt").write_text("keep\n")

        with pytest.raises(ValueError, match="does not support negation patterns"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=["*.txt", "!keep.txt"]
            )

    def test_single_star_does_not_cross_directory_separator(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "sub" / "deep").mkdir(parents=True)
        (project / "sub" / "a.py").write_text("v1\n")
        (project / "sub" / "deep" / "a.py").write_text("deep1\n")

        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.py"]
        )
        # sub/a.py is ignored
        (project / "sub" / "a.py").write_text("v2\n")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.py"]
        )
        assert spec1.content_hash(client=None) == spec2.content_hash(client=None)

        # sub/deep/a.py is NOT ignored by single-star sub/*.py
        (project / "sub" / "deep" / "a.py").write_text("deep2\n")
        spec3 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["sub/*.py"]
        )
        assert spec2.content_hash(client=None) != spec3.content_hash(client=None)

    def test_double_star_matches_nested_files_and_leading_dot_slash(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "sub" / "deep" / "deeper").mkdir(parents=True)
        (project / "sub" / "a.py").write_text("a1\n")
        (project / "sub" / "deep" / "deeper" / "b.py").write_text("b1\n")
        (project / "keep.py").write_text("k1\n")

        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["./sub/**/*.py"]
        )
        (project / "sub" / "a.py").write_text("a2\n")
        (project / "sub" / "deep" / "deeper" / "b.py").write_text("b2\n")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["./sub/**/*.py"]
        )
        assert spec1.content_hash(client=None) == spec2.content_hash(client=None)

        (project / "keep.py").write_text("k2\n")
        spec3 = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["./sub/**/*.py"]
        )
        assert spec2.content_hash(client=None) != spec3.content_hash(client=None)
