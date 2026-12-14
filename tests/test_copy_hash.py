"""Unit tests for copy() content hashing and validation errors. No Docker required."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from containerspec._staging import hash_staged_copy_sources
from containerspec.layers import BindMount, Copy, layer_mounts
from tests.conftest import staged_relative_files

if TYPE_CHECKING:
    from containerspec import ImageSpec


def _copy(src: str | Sequence[str], dest: str, **kwargs: Any) -> ImageSpec:
    """Build a copy() spec on a minimal base, with no registry lookup needed."""
    from containerspec import ImageSpec

    return ImageSpec.from_registry("base", pin_digest=False).copy(src, dest, **kwargs)


class TestCopyCanonicalSourceIdentity:
    """Identical build inputs staged from a fresh scratch parent share one cache key."""

    def _run_dirs(self, tmp_path: Path) -> tuple[Path, Path]:
        run_1 = tmp_path / "run-1"
        run_2 = tmp_path / "run-2"
        for run in (run_1, run_2):
            run.mkdir()
            (run / "app.whl").write_bytes(b"wheel-bytes")
        return run_1, run_2

    def test_relocated_file_shares_payload_render_hash_and_tag(self, tmp_path: Path) -> None:
        """``/tmp/run-1/app.whl`` and ``/tmp/run-2/app.whl`` are one image input."""
        run_1, run_2 = self._run_dirs(tmp_path)
        spec_1 = _copy(str(run_1 / "app.whl"), "/app/app.whl")
        spec_2 = _copy(str(run_2 / "app.whl"), "/app/app.whl")

        payload_1 = spec_1._canonical_payload(client=None)
        payload_2 = spec_2._canonical_payload(client=None)
        assert payload_1["layers"][0]["src"] == "app.whl"
        assert payload_1 == payload_2
        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)

    @pytest.mark.parametrize(
        "filename",
        [pytest.param("-app.py", id="dash"), pytest.param("+app.py", id="plus")],
    )
    def test_leading_sign_file_basenames_share_relocated_identity(
        self, tmp_path: Path, filename: str
    ) -> None:
        """A valid absolute source must not become invalid when reduced to its basename."""
        specs = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            source = run / filename
            source.write_text("print('hi')\n")
            specs.append(_copy(str(source), "/app/"))

        assert specs[0]._canonical_payload(client=None)["layers"][0]["src"] == f"./{filename}"
        assert specs[0].content_hash(client=None) == specs[1].content_hash(client=None)
        assert specs[0].tag("app", client=None) == specs[1].tag("app", client=None)

    def test_relocated_directory_tree_shares_identity_whatever_its_name(
        self, tmp_path: Path
    ) -> None:
        """Docker copies a directory's contents, so its own name never reaches the image."""
        run_1 = tmp_path / "run-1" / "pkg"
        run_2 = tmp_path / "run-2" / "tree"
        for tree in (run_1, run_2):
            (tree / "sub").mkdir(parents=True)
            (tree / "main.py").write_text("print('hi')\n")
            (tree / "sub" / "mod.py").write_text("x = 1\n")

        spec_1 = _copy(str(run_1), "/app")
        spec_2 = _copy(str(run_2), "/app")

        assert spec_1._canonical_payload(client=None)["layers"][0]["src"] == "."
        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)

    def test_distinct_basenames_to_a_destination_without_trailing_slash_stay_distinct(
        self, tmp_path: Path
    ) -> None:
        """Into existing directory ``/data/blob``, the source basename must count."""
        first = tmp_path / "a.bin"
        second = tmp_path / "b.bin"
        first.write_bytes(b"identical")
        second.write_bytes(b"identical")

        spec_a = _copy(str(first), "/data/blob")
        spec_b = _copy(str(second), "/data/blob")

        assert spec_a.content_hash(client=None) != spec_b.content_hash(client=None)
        assert spec_a.tag("app", client=None) != spec_b.tag("app", client=None)

    def test_content_change_at_the_same_canonical_identity_busts_the_cache(
        self, tmp_path: Path
    ) -> None:
        """Same basename, different bytes: only the content half of the identity is equal."""
        run_1, run_2 = self._run_dirs(tmp_path)
        (run_2 / "app.whl").write_bytes(b"different-bytes")

        spec_1 = _copy(str(run_1 / "app.whl"), "/app/app.whl")
        spec_2 = _copy(str(run_2 / "app.whl"), "/app/app.whl")

        assert spec_1.content_hash(client=None) != spec_2.content_hash(client=None)

    def test_relocated_literal_glob_filename_uses_its_basename(self, tmp_path: Path) -> None:
        """An existing bracketed filename is a literal input, not an explicit-hash pattern."""
        specs = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            source = run / "artifact[1].whl"
            source.write_bytes(b"wheel-bytes")
            specs.append(_copy(str(source), "/app/"))

        assert specs[0]._canonical_payload(client=None)["layers"][0]["src"] == "artifact[1].whl"
        assert specs[0].content_hash(client=None) == specs[1].content_hash(client=None)
        assert specs[0].tag("app", client=None) == specs[1].tag("app", client=None)

    def test_canonical_render_escapes_a_literal_bracket_source_like_the_dockerfile(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """For an already-canonical source the hashed render is the emitted Dockerfile."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "artifact[1].whl").write_bytes(b"wheel-bytes")
        spec = _copy("artifact[1].whl", "/app/")

        dockerfile = spec.to_dockerfile()

        assert "COPY artifact[[]1].whl /app/" in dockerfile
        render_sha256 = spec._canonical_payload(client=None)["render_sha256"]
        assert render_sha256 == hashlib.sha256(dockerfile.encode("utf-8")).hexdigest()


class TestMultiSourceCanonicalIdentity:
    def _relocated_inputs(
        self, tmp_path: Path
    ) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
        """Build the same three-source input (two files, one tree) under two scratch parents."""
        layouts = ((tmp_path / "run-1", "pkg"), (tmp_path / "run-2", "tree"))
        built: list[tuple[str, str, str]] = []
        for run, tree_name in layouts:
            tree = run / tree_name
            tree.mkdir(parents=True)
            (tree / "mod.py").write_text("x = 1\n")
            (run / "pyproject.toml").write_text("name = 'demo'\n")
            (run / "uv.lock").write_text("version = 1\n")
            built.append((str(run / "pyproject.toml"), str(run / "uv.lock"), str(tree)))
        return built[0], built[1]

    def test_relocated_sources_hash_identically(self, tmp_path: Path) -> None:
        sources_1, sources_2 = self._relocated_inputs(tmp_path)
        spec_1 = _copy(list(sources_1), "/app/")
        spec_2 = _copy(list(sources_2), "/app/")

        assert spec_1._canonical_payload(client=None)["layers"][0]["src"] == [
            "pyproject.toml",
            "uv.lock",
            ".",
        ]
        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)

    def test_relocated_literal_glob_source_uses_multi_source_basename_framing(
        self, tmp_path: Path
    ) -> None:
        specs = []
        for run_name in ("run-1", "run-2"):
            run = tmp_path / run_name
            run.mkdir()
            (run / "artifact[1].whl").write_bytes(b"wheel-bytes")
            (run / "uv.lock").write_text("version = 1\n")
            specs.append(_copy([str(run / "artifact[1].whl"), str(run / "uv.lock")], "/app/"))

        assert specs[0]._canonical_payload(client=None)["layers"][0]["src"] == [
            "artifact[1].whl",
            "uv.lock",
        ]
        assert specs[0].content_hash(client=None) == specs[1].content_hash(client=None)

    def test_reordered_sources_change_the_hash(self, tmp_path: Path) -> None:
        sources, _ = self._relocated_inputs(tmp_path)
        spec_a = _copy(list(sources), "/app/")
        spec_b = _copy([sources[1], sources[0], sources[2]], "/app/")

        assert spec_a.content_hash(client=None) != spec_b.content_hash(client=None)

    def test_renamed_source_changes_the_hash(self, tmp_path: Path) -> None:
        """Same bytes under a different basename copy to a different path in the image."""
        first_dir = tmp_path / "run-1"
        second_dir = tmp_path / "run-2"
        for run, name in ((first_dir, "pyproject.toml"), (second_dir, "uv.lock")):
            run.mkdir()
            (run / "app.py").write_text("print('hi')\n")
            (run / name).write_text("shared-bytes\n")

        spec_a = _copy([str(first_dir / "app.py"), str(first_dir / "pyproject.toml")], "/app/")
        spec_b = _copy([str(second_dir / "app.py"), str(second_dir / "uv.lock")], "/app/")

        assert spec_a.content_hash(client=None) != spec_b.content_hash(client=None)


class TestDefaultCopyGolden:
    """Locks the v0.7.0 (40d3bcd) cache and rendering contract for default copy()."""

    _V070_CANONICAL_JSON = (
        '{"base": {"ref": "python:3.12-slim"}, '
        '"layers": ['
        '{"path": "/app", "type": "workdir"}, '
        '{"content_hash": "3f45f73a4a96b672a0758472c4d030aa2ea6ac2dc50deddaedc1d900d791fc23", '
        '"dest": "/app/config.toml", "src": "config.toml", "type": "copy"}, '
        '{"content_hash": "ee7a2ae1d7ecf04a3c920a495056bbe5801cb6dd22372f6dcd27c61b19d836d8", '
        '"dest": "/app/pkg", "src": ".", "type": "copy"}'
        '], "pin_digest": false, '
        '"render_sha256": "3cf788f623b2d941bcae772ab73708d77702e27a399fb9b1eff22ebfc1841024"}'
    )
    _V070_CONTENT_HASH = "0c5397e3e4767c90501c20928ac91fbb611bb300f4cf8c78e1ce5e02f6f7cfad"
    _V070_DOCKERFILE = (
        "# syntax=docker/dockerfile:1.7\n"
        "FROM python:3.12-slim\n"
        "\n"
        '# workdir("/app")\n'
        "WORKDIR /app\n"
        "\n"
        '# copy("packages/a/config.toml", "/app/config.toml")\n'
        "COPY packages/a/config.toml /app/config.toml\n"
        "\n"
        '# copy("packages/a/pkg", "/app/pkg")\n'
        "COPY packages/a/pkg /app/pkg\n"
    )

    @staticmethod
    def _fixture_repo(tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        nested_dir = repo / "packages" / "a" / "pkg" / "nested"
        nested_dir.mkdir(parents=True)
        config_file = repo / "packages" / "a" / "config.toml"
        config_file.write_bytes(b"mode = 'release'\n")
        main_file = repo / "packages" / "a" / "pkg" / "main.py"
        main_file.write_bytes(b"print('hello')\n")
        nested_file = nested_dir / "helper.py"
        nested_file.write_bytes(b"VALUE = 42\n")

        # Pin modes explicitly so hashed metadata never depends on host umask.
        nested_dir.chmod(0o755)
        config_file.chmod(0o644)
        main_file.chmod(0o644)
        nested_file.chmod(0o755)
        return repo

    def test_default_file_and_directory_copy_matches_v070_golden(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        repo = self._fixture_repo(tmp_path)
        default_spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo)
            .workdir("/app")
            .copy("packages/a/config.toml", "/app/config.toml")
            .copy("packages/a/pkg", "/app/pkg")
        )
        explicit_false_spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False, context_dir=repo)
            .workdir("/app")
            .copy("packages/a/config.toml", "/app/config.toml", parents=False)
            .copy("packages/a/pkg", "/app/pkg", parents=False)
        )

        for spec in (default_spec, explicit_false_spec):
            assert spec._canonical_json(client=None) == self._V070_CANONICAL_JSON
            assert spec.content_hash(client=None) == self._V070_CONTENT_HASH
            assert spec.to_dockerfile() == self._V070_DOCKERFILE


class TestParentsCopyCanonicalIdentity:
    """``COPY --parents`` copies each source's relative path, so that path is identity."""

    @staticmethod
    def _workspace(tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        for name in ("a", "b"):
            package = repo / "packages" / name
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text("name = 'shared'\n")
            (package / "mod.py").write_text("x = 1\n")
        return repo

    @staticmethod
    def _base(context_dir: Path) -> ImageSpec:
        from containerspec import ImageSpec

        return ImageSpec.from_registry("base", pin_digest=False, context_dir=context_dir)

    @staticmethod
    def _source_identity(spec: ImageSpec) -> str:
        """The copy layer's combined source digest as the canonical payload records it."""
        return spec._canonical_payload(client=None)["layers"][0]["content_hash"]

    def test_same_bytes_under_different_parents_are_distinct_identities(
        self, tmp_path: Path
    ) -> None:
        """Two same-named manifests must not collapse to one basename identity."""
        repo = self._workspace(tmp_path)
        base = self._base(repo)

        first = base.copy("packages/a/pyproject.toml", "/app/", parents=True)
        second = base.copy("packages/b/pyproject.toml", "/app/", parents=True)

        assert first._canonical_payload(client=None)["layers"][0]["src"] == (
            "packages/a/pyproject.toml"
        )
        assert self._source_identity(first) != self._source_identity(second)
        assert first.content_hash(client=None) != second.content_hash(client=None)
        assert first.tag("app", client=None) != second.tag("app", client=None)

    def test_same_named_parent_directories_with_identical_trees_are_distinct(
        self, tmp_path: Path
    ) -> None:
        repo = self._workspace(tmp_path)
        base = self._base(repo)

        first = base.copy("packages/a", "/app/", parents=True)
        second = base.copy("packages/b", "/app/", parents=True)

        assert first._canonical_payload(client=None)["layers"][0]["src"] == "packages/a"
        assert self._source_identity(first) != self._source_identity(second)
        assert first.content_hash(client=None) != second.content_hash(client=None)

    def test_parent_preserved_symlink_assisted_escape_and_reenter_raises(
        self, tmp_path: Path
    ) -> None:
        """A ``COPY --parents`` source is hashed through the same containment check."""
        from containerspec import SpecValidationError

        repo = self._workspace(tmp_path)
        package = repo / "packages" / "a"
        (package / "a").symlink_to(".")
        (package / "link").symlink_to("a/../a/mod.py")

        with pytest.raises(SpecValidationError, match="walks above the copied directory"):
            self._base(repo).copy("packages/a", "/app/", parents=True)

    def test_parent_preserved_directory_root_mode_changes_identity(self, tmp_path: Path) -> None:
        """Unlike a flat directory copy, --parents places the source directory itself."""
        repo = self._workspace(tmp_path)
        package = repo / "packages" / "a"
        package.chmod(0o700)
        base = self._base(repo)
        original = base.copy("packages/a", "/app/", parents=True)

        package.chmod(0o755)
        changed = base.copy("packages/a", "/app/", parents=True)

        assert changed.content_hash(client=None) != original.content_hash(client=None)

    @pytest.mark.parametrize("ancestor", ["packages", "packages/a"])
    def test_preserved_parent_directory_mode_changes_identity(
        self, tmp_path: Path, ancestor: str
    ) -> None:
        """BuildKit carries every preserved ancestor's mode, not only the source root's."""
        repo = self._workspace(tmp_path)
        (repo / ancestor).chmod(0o700)
        base = self._base(repo)
        original = base.copy("packages/a/pyproject.toml", "/app/", parents=True)

        (repo / ancestor).chmod(0o755)
        changed = base.copy("packages/a/pyproject.toml", "/app/", parents=True)

        assert changed.content_hash(client=None) != original.content_hash(client=None)

    def test_relative_spelling_and_relocated_context_share_one_identity(
        self, tmp_path: Path
    ) -> None:
        first_repo = self._workspace(tmp_path)
        second_repo = tmp_path / "checkout-2" / "packages" / "a"
        second_repo.mkdir(parents=True)
        (second_repo / "pyproject.toml").write_text("name = 'shared'\n")

        plain = self._base(first_repo).copy("packages/a/pyproject.toml", "/app/", parents=True)
        dotted = self._base(first_repo).copy("./packages/a/pyproject.toml", "/app/", parents=True)
        relocated = self._base(tmp_path / "checkout-2").copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        )

        assert plain.content_hash(client=None) == dotted.content_hash(client=None)
        assert plain.content_hash(client=None) == relocated.content_hash(client=None)
        assert plain.tag("app", client=None) == relocated.tag("app", client=None)

    @pytest.mark.parametrize(
        ("plain_source", "equivalent_source", "canonical"),
        [
            pytest.param(
                "packages/a/pyproject.toml",
                "./packages//a//pyproject.toml",
                "packages/a/pyproject.toml",
                id="repeated-separators",
            ),
            pytest.param(
                "packages/a",
                "./packages//a/",
                "packages/a",
                id="directory-trailing-separator",
            ),
        ],
    )
    def test_equivalent_separator_spellings_share_one_identity(
        self,
        tmp_path: Path,
        plain_source: str,
        equivalent_source: str,
        canonical: str,
    ) -> None:
        base = self._base(self._workspace(tmp_path))

        plain = base.copy(plain_source, "/app/", parents=True)
        equivalent = base.copy(equivalent_source, "/app/", parents=True)

        assert equivalent._canonical_payload(client=None)["layers"][0]["src"] == canonical
        assert equivalent.content_hash(client=None) == plain.content_hash(client=None)

    def test_omitted_parents_matches_an_explicit_false(self, tmp_path: Path) -> None:
        """The default keeps the flat COPY identity and rendering unchanged."""
        repo = self._workspace(tmp_path)
        base = self._base(repo)

        default = base.copy("packages/a/pyproject.toml", "/app/pyproject.toml")
        explicit = base.copy("packages/a/pyproject.toml", "/app/pyproject.toml", parents=False)

        assert "parents" not in default._canonical_payload(client=None)["layers"][0]
        assert default._canonical_payload(client=None) == explicit._canonical_payload(client=None)
        assert default.content_hash(client=None) == explicit.content_hash(client=None)
        assert default.to_dockerfile() == explicit.to_dockerfile()

    def test_explicit_hash_pattern_keeps_its_dockerfile_identity(self, tmp_path: Path) -> None:
        """A caller-supplied hash source stays a pattern; the caller owns discovery."""
        repo = self._workspace(tmp_path)
        base = self._base(repo)

        pyproject = base.copy(
            "packages/*/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )
        manifests = base.copy(
            "services/*/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        assert pyproject._canonical_payload(client=None)["layers"][0]["src"] == (
            "packages/*/pyproject.toml"
        )
        assert pyproject.content_hash(client=None) != manifests.content_hash(client=None)

    def test_staged_reverification_uses_the_same_parent_aware_identity(
        self, tmp_path: Path
    ) -> None:
        """Build-time re-verification of staged bytes must agree with construction hashing."""
        repo = self._workspace(tmp_path)
        spec = self._base(repo).copy("packages/a/pyproject.toml", "/app/", parents=True)
        staged = tmp_path / "context" / "packages" / "a" / "pyproject.toml"
        staged.parent.mkdir(parents=True)
        staged.write_text("name = 'shared'\n")

        assert hash_staged_copy_sources(
            (("packages/a/pyproject.toml", staged),), parents=True
        ) == self._source_identity(spec)
        assert hash_staged_copy_sources(
            (("packages/a/pyproject.toml", staged),), parents=False
        ) != self._source_identity(spec)

    def test_multi_source_workspace_manifests_keep_distinct_relative_identities(
        self, tmp_path: Path
    ) -> None:
        """The motivating case: same-named manifests stay apart and render ``--parents``."""
        repo = self._workspace(tmp_path)
        base = self._base(repo)
        manifests = ["packages/a/pyproject.toml", "packages/b/pyproject.toml"]

        spec = base.copy(manifests, "/app/", parents=True)
        payload = spec._canonical_payload(client=None)["layers"][0]

        assert payload["src"] == manifests
        assert " ".join(manifests) in spec.to_dockerfile()
        # The pair is one identity that differs from either manifest alone and
        # from the same manifests in another order.
        assert spec.content_hash(client=None) != base.copy(
            manifests[0], "/app/", parents=True
        ).content_hash(client=None)
        assert spec.content_hash(client=None) != base.copy(
            list(reversed(manifests)), "/app/", parents=True
        ).content_hash(client=None)


class TestCopyParentsGlobExpansion:
    """Auto-hashed ``parents=True`` glob sources expand into literals in ``copy()``."""

    @staticmethod
    def _repo(tmp_path: Path) -> Path:
        repo = tmp_path / "repo"
        for name in ("a", "b"):
            package = repo / "packages" / name
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text(f"name = '{name}'\n")
            (package / "mod.py").write_text("x = 1\n")
        nested = repo / "packages" / "a" / "nested"
        nested.mkdir()
        (nested / "extra.toml").write_text("k = 1\n")
        return repo

    @staticmethod
    def _base(context_dir: Path) -> ImageSpec:
        from containerspec import ImageSpec

        return ImageSpec.from_registry("base", pin_digest=False, context_dir=context_dir)

    @staticmethod
    def _layer(spec: ImageSpec) -> Copy:
        layer = spec.layers[0]
        assert isinstance(layer, Copy)
        return layer

    def test_glob_expands_to_the_sorted_literal_snapshot(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        globbed = base.copy("packages/*/pyproject.toml", "/app/", parents=True)
        manual = base.copy(
            ("packages/a/pyproject.toml", "packages/b/pyproject.toml"), "/app/", parents=True
        )

        assert self._layer(globbed).src_paths == (
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )
        assert globbed.content_hash(client=None) == manual.content_hash(client=None)
        assert globbed.tag("app", client=None) == manual.tag("app", client=None)
        assert globbed.to_dockerfile() == manual.to_dockerfile()

    def test_a_single_match_collapses_to_one_source(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        globbed = base.copy("packages/a/*.toml", "/app/", parents=True)

        assert self._layer(globbed).src == "packages/a/pyproject.toml"
        assert globbed.content_hash(client=None) == base.copy(
            "packages/a/pyproject.toml", "/app/", parents=True
        ).content_hash(client=None)

    @pytest.mark.parametrize(
        "pattern",
        [
            pytest.param("packages/[ab]/pyproject.toml", id="character-class"),
            pytest.param("packages/[a-b]/pyproject.toml", id="character-range"),
            pytest.param("packages/?/pyproject.toml", id="question-mark"),
        ],
    )
    def test_single_segment_wildcards_match_one_name(self, tmp_path: Path, pattern: str) -> None:
        spec = self._base(self._repo(tmp_path)).copy(pattern, "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )

    @pytest.mark.parametrize("pattern", ["packages/**/*.toml", "packages/**/**/*.toml"])
    def test_recursive_segment_matches_at_every_depth(self, tmp_path: Path, pattern: str) -> None:
        repo = self._repo(tmp_path)
        spec = self._base(repo).copy(pattern, "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/nested/extra.toml",
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )

    def test_recursive_segment_can_match_zero_directories(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "root.toml").write_text("root = 1\n")

        spec = self._base(repo).copy("packages/**/*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/nested/extra.toml",
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
            "packages/root.toml",
        )

    def test_separated_recursive_segments_compose_in_one_pattern(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "nested" / "deep").mkdir()
        (repo / "packages" / "a" / "nested" / "deep" / "more.toml").write_text("more = 1\n")
        (repo / "packages" / "nested").mkdir()
        (repo / "packages" / "nested" / "root.toml").write_text("root = 1\n")

        spec = self._base(repo).copy("packages/**/nested/**/*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/nested/deep/more.toml",
            "packages/a/nested/extra.toml",
            "packages/nested/root.toml",
        )

    def test_single_star_matches_dotfiles(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / ".hidden.toml").write_text("hidden = 1\n")

        spec = self._base(repo).copy("packages/a/*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/.hidden.toml",
            "packages/a/pyproject.toml",
        )

    def test_trailing_recursive_segment_accepts_its_parent_without_descending(
        self, tmp_path: Path
    ) -> None:
        spec = self._base(self._repo(tmp_path)).copy("packages/**", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("packages",)

    def test_a_whole_recursive_pattern_matches_top_level_entries_only(self, tmp_path: Path) -> None:
        """``**`` never matches the context root, and a matched directory absorbs its tree."""
        repo = self._repo(tmp_path)
        (repo / "README.md").write_text("readme\n")
        spec = self._base(repo).copy("**", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("README.md", "packages")

    def test_expansion_resolves_against_the_working_directory_without_context_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        repo = self._repo(tmp_path)
        monkeypatch.chdir(repo)

        cwd_relative = _copy("packages/*/pyproject.toml", "/app/", parents=True)
        rooted = self._base(repo).copy("packages/*/pyproject.toml", "/app/", parents=True)

        assert self._layer(cwd_relative).src_paths == (
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )
        assert self._layer(cwd_relative).context_dir is None
        assert cwd_relative.content_hash(client=None) == rooted.content_hash(client=None)

    def test_order_follows_the_caller_and_sorts_within_each_source(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        globbed = base.copy(("packages/b/*.toml", "packages/a/*.toml"), "/app/", parents=True)
        manual = base.copy(
            ("packages/b/pyproject.toml", "packages/a/pyproject.toml"), "/app/", parents=True
        )

        assert self._layer(globbed).src_paths == (
            "packages/b/pyproject.toml",
            "packages/a/pyproject.toml",
        )
        assert globbed.content_hash(client=None) == manual.content_hash(client=None)

    def test_literal_and_glob_sources_keep_their_relative_order(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        spec = self._base(repo).copy(
            ("packages/b/mod.py", "packages/*/pyproject.toml", "packages/a/mod.py"),
            "/app/",
            parents=True,
        )

        assert self._layer(spec).src_paths == (
            "packages/b/mod.py",
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
            "packages/a/mod.py",
        )

    def test_a_path_matched_by_two_sources_is_copied_once(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        overlapping = base.copy(
            ("packages/*/pyproject.toml", "packages/a/*.toml"), "/app/", parents=True
        )
        single = base.copy("packages/*/pyproject.toml", "/app/", parents=True)

        assert self._layer(overlapping).src_paths == self._layer(single).src_paths
        assert overlapping.content_hash(client=None) == single.content_hash(client=None)

    def test_normalized_deduplication_keeps_the_first_source_spelling(self, tmp_path: Path) -> None:
        spec = self._base(self._repo(tmp_path)).copy(
            ("./packages//a/pyproject.toml", "packages/*/pyproject.toml"),
            "/app/",
            parents=True,
        )

        assert self._layer(spec).src_paths == (
            "./packages//a/pyproject.toml",
            "packages/b/pyproject.toml",
        )

    def test_nested_matches_from_different_sources_stay_separate(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        spec = self._base(repo).copy(("packages/*", "packages/a/*.toml"), "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a",
            "packages/b",
            "packages/a/pyproject.toml",
        )

    def test_a_matched_directory_absorbs_its_subtree(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        globbed = base.copy("packages/*", "/app/", parents=True)

        assert self._layer(globbed).src_paths == ("packages/a", "packages/b")
        assert globbed.content_hash(client=None) == base.copy(
            ("packages/a", "packages/b"), "/app/", parents=True
        ).content_hash(client=None)

    def test_trailing_slash_matches_directories_only(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "README.md").write_text("readme\n")
        base = self._base(repo)

        directories = base.copy("packages/*/", "/app/", parents=True)
        everything = base.copy("packages/*", "/app/", parents=True)

        assert self._layer(directories).src_paths == ("packages/a", "packages/b")
        assert self._layer(everything).src_paths == (
            "packages/README.md",
            "packages/a",
            "packages/b",
        )

    def test_a_literal_name_containing_glob_metacharacters_stays_literal(
        self, tmp_path: Path
    ) -> None:
        """An existing spelling wins over the pattern it would otherwise read as."""
        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "artifact[1].toml").write_text("literal = 1\n")
        (repo / "packages" / "a" / "artifact1.toml").write_text("decoy = 1\n")
        base = self._base(repo)

        literal = base.copy("packages/a/artifact[1].toml", "/app/", parents=True)
        decoy = base.copy("packages/a/artifact1.toml", "/app/", parents=True)

        assert self._layer(literal).src_paths == ("packages/a/artifact[1].toml",)
        assert literal.content_hash(client=None) != decoy.content_hash(client=None)

    def test_a_literal_symlink_error_does_not_fall_back_to_glob_matches(
        self, tmp_path: Path
    ) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "target.toml").write_text("target = 1\n")
        (repo / "packages" / "a" / "artifact[1].toml").symlink_to("target.toml")
        (repo / "packages" / "a" / "artifact1.toml").write_text("decoy = 1\n")

        with pytest.raises(SpecValidationError, match="is a symlink"):
            self._base(repo).copy("packages/a/artifact[1].toml", "/app/", parents=True)

    def test_a_literal_symlink_error_precedes_a_later_glob_zero_match(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "artifact[1].toml").symlink_to("pyproject.toml")
        monkeypatch.chdir(repo)

        with pytest.raises(SpecValidationError, match=r"artifact\[1\]\.toml.*is a symlink"):
            _copy(
                (
                    "packages/a/artifact[1].toml",
                    "packages/*/missing.toml",
                ),
                "/app/",
                parents=True,
            )

    def test_a_literal_directory_containing_glob_metacharacters_stays_literal(
        self, tmp_path: Path
    ) -> None:
        repo = self._repo(tmp_path)
        literal = repo / "packages" / "a" / "artifact[1]"
        literal.mkdir()
        (literal / "literal.toml").write_text("literal = 1\n")
        decoy = repo / "packages" / "a" / "artifact1"
        decoy.mkdir()
        (decoy / "decoy.toml").write_text("decoy = 1\n")

        spec = self._base(repo).copy("packages/a/artifact[1]", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("packages/a/artifact[1]",)
        assert self._layer(spec).source_patterns == ()
        assert staged_relative_files(spec) == {"literal.toml"}

    def test_a_glob_matching_nothing_names_the_pattern(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)

        with pytest.raises(
            FileNotFoundError,
            match=re.escape("copy() glob source 'packages/*/missing.toml' matched nothing"),
        ):
            self._base(repo).copy("packages/*/missing.toml", "/app/", parents=True)

    @pytest.mark.parametrize(
        ("pattern", "reason"),
        [
            pytest.param("packages/[abc/pyproject.toml", "never closed", id="unclosed-class"),
            pytest.param(
                "packages/[]/pyproject.toml", "malformed character class", id="empty-class"
            ),
            pytest.param(
                "packages/[z-a]/pyproject.toml", "bad character range", id="reversed-range"
            ),
            pytest.param(
                "packages/[-a]/pyproject.toml", "malformed character class", id="leading-dash"
            ),
            pytest.param(
                "packages/a**b/pyproject.toml", "whole path segment", id="embedded-recursive"
            ),
        ],
    )
    def test_malformed_glob_syntax_names_the_copy_source(
        self, tmp_path: Path, pattern: str, reason: str
    ) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        with pytest.raises(SpecValidationError) as exc_info:
            self._base(repo).copy(pattern, "/app/", parents=True)

        message = str(exc_info.value)
        assert f"copy() glob source {pattern!r}" in message
        assert reason in message
        assert "Invalid ignore pattern" not in message

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_unrelated_sibling_directories_are_never_entered(self, tmp_path: Path) -> None:
        """An unrelated tree that cannot be read never fails expansion, because no walk enters it."""
        repo = tmp_path / "repo"
        (repo / "app-one" / "conf").mkdir(parents=True)
        (repo / "app-one" / "conf" / "main.toml").write_text("k = 1\n")
        locked = repo / "locked" / "nested"
        locked.mkdir(parents=True)
        (locked / "secret.toml").write_text("secret\n")
        (repo / "locked").chmod(0o000)
        try:
            spec = self._base(repo).copy("app-*/conf/*.toml", "/app/", parents=True)
            assert self._layer(spec).src_paths == ("app-one/conf/main.toml",)
        finally:
            (repo / "locked").chmod(0o755)

    def test_a_wildcard_never_follows_a_symlinked_directory(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "alias").symlink_to("a")
        spec = self._base(repo).copy("packages/*/pyproject.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )

    def test_a_literal_prefix_symlink_inside_the_tree_is_followed(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "alias").symlink_to("packages")
        spec = self._base(repo).copy("alias/a/*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("alias/a/pyproject.toml",)

    def test_a_literal_prefix_symlink_leaving_the_tree_fails_closed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "pyproject.toml").write_text("name = 'outside'\n")
        (repo / "alias").symlink_to(os.path.relpath(outside, repo))
        monkeypatch.chdir(repo)

        with pytest.raises(SpecValidationError, match="cannot be staged inside the copied tree"):
            _copy("alias/*.toml", "/app/", parents=True)

    def test_a_matched_symlink_source_fails_closed(self, tmp_path: Path) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "link.toml").symlink_to("pyproject.toml")

        with pytest.raises(SpecValidationError, match="is a symlink"):
            self._base(repo).copy("packages/*/*.toml", "/app/", parents=True)

    def test_a_directory_only_glob_skips_a_symlink_to_a_file(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "link.toml").symlink_to("pyproject.toml")
        spec = self._base(repo).copy("packages/*/*/", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("packages/a/nested",)

    def test_a_directory_only_glob_rejects_a_symlink_to_a_directory(self, tmp_path: Path) -> None:
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "alias").symlink_to("nested")

        with pytest.raises(SpecValidationError, match="is a symlink"):
            self._base(repo).copy("packages/*/*/", "/app/", parents=True)

    def test_a_recursive_glob_never_reads_an_unmatched_symlink(self, tmp_path: Path) -> None:
        """A link the pattern does not name is neither validated nor followed."""
        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / "python").symlink_to("/usr/bin/python3")
        spec = self._base(repo).copy("packages/**/*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == (
            "packages/a/nested/extra.toml",
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        )

    def test_a_matched_leading_sign_is_prefixed_for_copy_safety(self, tmp_path: Path) -> None:
        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "+app.toml").write_text("plus = 1\n")
        (repo / "-app.toml").write_text("minus = 1\n")
        spec = self._base(repo).copy("*.toml", "/app/", parents=True)

        assert self._layer(spec).src_paths == ("./+app.toml", "./-app.toml")
        assert self._layer(spec).canonical_src == ("./+app.toml", "./-app.toml")

    @pytest.mark.parametrize(
        "filename",
        [
            pytest.param("spaced name.toml", id="whitespace"),
            pytest.param("directive\nUSER root.toml", id="directive-newline"),
        ],
    )
    def test_a_matched_host_filename_copy_cannot_carry_fails_closed(
        self, tmp_path: Path, filename: str
    ) -> None:
        """An expanded match is validated like any source, so it cannot reach the Dockerfile."""
        from containerspec import SpecValidationError

        repo = self._repo(tmp_path)
        (repo / "packages" / "a" / filename).write_text("k = 1\n")

        with pytest.raises(SpecValidationError, match="Invalid copy src"):
            self._base(repo).copy("packages/a/*.toml", "/app/", parents=True)

    def test_glob_sources_stay_literal_without_parents(self, tmp_path: Path) -> None:
        """``parents=False`` never expands, and says so instead of reporting a missing file."""
        repo = self._repo(tmp_path)

        with pytest.raises(FileNotFoundError, match="only expanded for auto-hashed") as exc_info:
            self._base(repo).copy("packages/*/pyproject.toml", "/app/")

        message = str(exc_info.value)
        assert "content_hash=" in message
        assert "hash_copies=False" in message

    def test_explicit_hash_globs_stay_raw(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        spec = self._base(repo).copy(
            "packages/*/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        assert self._layer(spec).src == "packages/*/pyproject.toml"
        assert self._layer(spec).source_patterns == ()

    def test_expansion_records_the_original_patterns_for_revalidation(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        base = self._base(repo)
        globbed = base.copy(
            ("packages/*/pyproject.toml", "packages/a/mod.py"), "/app/", parents=True
        )
        manual = base.copy(
            ("packages/a/pyproject.toml", "packages/b/pyproject.toml", "packages/a/mod.py"),
            "/app/",
            parents=True,
        )

        assert self._layer(globbed).source_patterns == (
            "packages/*/pyproject.toml",
            "packages/a/mod.py",
        )
        assert self._layer(manual).source_patterns == ()
        assert "source_patterns" not in globbed._canonical_payload(client=None)["layers"][0]
        assert globbed.content_hash(client=None) == manual.content_hash(client=None)

    def test_ignore_filters_each_expanded_directory_source(self, tmp_path: Path) -> None:
        repo = self._repo(tmp_path)
        spec = self._base(repo).copy("packages/*", "/app/", parents=True, ignore=("*.toml",))

        assert staged_relative_files(spec) == {"packages/a/mod.py", "packages/b/mod.py"}

    @pytest.mark.parametrize(
        "pattern",
        [
            pytest.param("./packages/*/pyproject.toml", id="leading-dot-slash"),
            pytest.param("packages//*/pyproject.toml", id="doubled-slash"),
            pytest.param("packages/*/pyproject.toml", id="plain"),
        ],
    )
    def test_glob_path_spellings_normalize_alike_and_stage_cleanly(
        self, tmp_path: Path, pattern: str
    ) -> None:
        """``./`` and doubled-slash glob spellings expand, hash, and revalidate like plain ones."""
        repo = self._repo(tmp_path)
        base = self._base(repo)
        plain = base.copy("packages/*/pyproject.toml", "/app/", parents=True)
        spec = base.copy(pattern, "/app/", parents=True)

        assert (
            self._layer(spec).src_paths
            == self._layer(plain).src_paths
            == (
                "packages/a/pyproject.toml",
                "packages/b/pyproject.toml",
            )
        )
        assert spec.content_hash(client=None) == plain.content_hash(client=None)
        assert self._layer(spec).source_patterns == (pattern,)
        assert staged_relative_files(spec) == {
            "packages/a/pyproject.toml",
            "packages/b/pyproject.toml",
        }


class TestExplicitHashCanonicalIdentity:
    def test_relocated_explicit_hash_sources_share_a_cache_key(self, tmp_path: Path) -> None:
        """An explicit ``content_hash=`` never stats the source, so only its name counts."""
        spec_1 = _copy(str(tmp_path / "run-1" / "artifact.tar"), "/app/", content_hash="sha256:abc")
        spec_2 = _copy(str(tmp_path / "run-2" / "artifact.tar"), "/app/", content_hash="sha256:abc")

        assert spec_1.content_hash(client=None) == spec_2.content_hash(client=None)
        assert spec_1.tag("app", client=None) == spec_2.tag("app", client=None)

    def test_glob_sources_stay_verbatim_and_distinct(self) -> None:
        spec_wheels = _copy(["dist/*.whl", "dist/*.tar.gz"], "/app/", content_hash="sha256:abc")
        spec_sources = _copy(["dist/*.py", "dist/*.tar.gz"], "/app/", content_hash="sha256:abc")

        assert spec_wheels._canonical_payload(client=None)["layers"][0]["src"] == [
            "dist/*.whl",
            "dist/*.tar.gz",
        ]
        assert spec_wheels.content_hash(client=None) != spec_sources.content_hash(client=None)

    @pytest.mark.parametrize(
        "source",
        [
            pytest.param("dist/*.whl", id="star"),
            pytest.param("dist/app?.txt", id="question-mark"),
            pytest.param("dist/a[1].whl", id="character-class"),
        ],
    )
    def test_supported_globs_survive_hashing_and_tagging(self, source: str) -> None:
        spec = _copy(source, "/app/", content_hash="sha256:abc")

        assert spec._canonical_payload(client=None)["layers"][0]["src"] == source
        assert len(spec.content_hash(client=None)) == 64
        assert spec.tag("app", client=None).startswith("app:sha-")
        assert f"COPY {source} /app/" in spec.to_dockerfile()


class TestCopyRawPathValidation:
    """Canonicalisation must never discard a host parent before validating it."""

    @pytest.mark.parametrize(
        "raw_src",
        [
            pytest.param("/tmp/run\nUSER root/app.py", id="directive-newline"),
            pytest.param("/tmp/$(touch pwned)/app.py", id="shell-substitution"),
            pytest.param("/tmp/a b/app.py", id="whitespace"),
        ],
    )
    def test_invalid_parent_fails_closed_at_construction(self, raw_src: str) -> None:
        """The whole host-relative source is validated before canonicalisation drops its parent."""
        with pytest.raises(ValueError, match="copy src"):
            _copy(raw_src, "/app/app.py", content_hash="sha256:abc")


class TestCopyUserHash:
    def test_copy_with_explicit_hash(self) -> None:
        """copy() with content_hash= doesn't require file to exist."""
        from containerspec import ImageSpec
        from containerspec.layers import Copy

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "dist/artifact.tar", "/app/artifact.tar", content_hash="sha256:abc123"
        )
        assert isinstance(spec.layers[0], Copy)
        assert spec.layers[0].content_hash == "sha256:abc123"

    def test_copy_explicit_hash_in_payload(self) -> None:
        """User-provided hash appears in canonical payload."""
        from containerspec import ImageSpec

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "dist/artifact.tar", "/app/artifact.tar", content_hash="sha256:abc123"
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
    def test_copy_missing_file_names_both_disk_free_escape_hatches(self) -> None:
        """copy() with a missing file and no content_hash points at both opt-outs."""
        from containerspec import ImageSpec

        with pytest.raises(FileNotFoundError, match="does not exist") as exc_info:
            ImageSpec.from_registry("base", pin_digest=False).copy("/nonexistent", "/app")

        message = str(exc_info.value)
        assert "content_hash=" in message
        assert "hash_copies=False" in message

    def test_copy_missing_parent_preserving_source_raises_file_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A missing parents source keeps the same absent-source diagnostic."""
        from containerspec import ImageSpec

        monkeypatch.chdir(tmp_path)
        with pytest.raises(FileNotFoundError, match="does not exist"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                "missing/pyproject.toml", "/app/", parents=True
            )

    @pytest.mark.parametrize("target_exists", [True, False], ids=["valid-target", "dangling"])
    def test_copy_symlinked_source_root_raises(self, tmp_path: Path, target_exists: bool) -> None:
        """A symlink root cannot be staged inside the context, so copy() rejects it."""
        from containerspec import ImageSpec

        target = tmp_path / "app.py"
        if target_exists:
            target.write_text("print(1)\n")
        link = tmp_path / "link.py"
        link.symlink_to("app.py")

        with pytest.raises(ValueError, match="is a symlink"):
            ImageSpec.from_registry("base", pin_digest=False).copy(str(link), "/app/app.py")

    @pytest.mark.parametrize(
        ("link_rel", "target"),
        [
            pytest.param("link.txt", "/etc/hostname", id="absolute-target"),
            pytest.param("link.txt", "../outside.txt", id="parent-escape"),
            pytest.param("sub/link.txt", "../../sub/target.txt", id="escape-and-reenter"),
        ],
    )
    def test_copy_escaping_symlink_inside_tree_raises(
        self, tmp_path: Path, link_rel: str, target: str
    ) -> None:
        """Absolute and escaping relative targets would leak host paths to the builder."""
        from containerspec import ImageSpec

        tree = tmp_path / "tree"
        (tree / "sub").mkdir(parents=True)
        (tree / "sub" / "target.txt").write_text("inside\n")
        (tmp_path / "outside.txt").write_text("outside\n")
        (tree / link_rel).symlink_to(target)

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            ImageSpec.from_registry("base", pin_digest=False).copy(str(tree), "/app")

    def test_copy_symlink_chain_escaping_tree_raises(self, tmp_path: Path) -> None:
        """A lexically contained link is still rejected when its chain leaves the tree."""
        from containerspec import ImageSpec

        tree = tmp_path / "tree"
        tree.mkdir()
        (tmp_path / "outside.txt").write_text("outside\n")
        (tree / "hop").symlink_to("../outside.txt")
        (tree / "alias").symlink_to("hop")

        with pytest.raises(ValueError, match="outside the copied directory"):
            ImageSpec.from_registry("base", pin_digest=False).copy(str(tree), "/app")

    @pytest.mark.parametrize(
        ("links", "link_rel"),
        [
            pytest.param({"a": "."}, "link.txt", id="dot-symlink"),
            pytest.param({"sub/a": ".."}, "sub/link.txt", id="nested-parent-symlink"),
        ],
    )
    def test_copy_symlink_assisted_escape_and_reenter_raises(
        self, tmp_path: Path, links: dict[str, str], link_rel: str
    ) -> None:
        """An intra-tree link that cancels a ``..`` still walks above the copied tree.

        ``a/../tree/target.txt`` resolves back inside the tree, so the final
        whole-target check alone accepts it even though an intermediate directory
        on the way left the tree.
        """
        from containerspec import ImageSpec, SpecValidationError

        tree = tmp_path / "tree"
        (tree / "sub").mkdir(parents=True)
        (tree / "target.txt").write_text("inside\n")
        for relative, target in links.items():
            (tree / relative).symlink_to(target)
        (tree / link_rel).symlink_to("a/../tree/target.txt")

        with pytest.raises(SpecValidationError, match="walks above the copied directory"):
            ImageSpec.from_registry("base", pin_digest=False).copy(str(tree), "/app")


class TestHashPathIntegrity:
    def test_length_framing_prevents_path_content_boundary_collision(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        dir_a = tmp_path / "dir_a"
        dir_b = tmp_path / "dir_b"
        dir_a.mkdir()
        dir_b.mkdir()
        (dir_a / "a").write_bytes(b"bc")
        (dir_b / "ab").write_bytes(b"c")
        assert hash_path(str(dir_a)) != hash_path(str(dir_b))

    def test_file_mode_change_updates_hash(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        script = tmp_path / "run.sh"
        script.write_text("#!/bin/sh\necho hi\n")
        script.chmod(0o644)
        hash_before = hash_path(str(script))
        script.chmod(0o755)
        hash_after = hash_path(str(script))
        assert hash_before != hash_after

    def test_directory_root_mode_does_not_change_copy_content_hash(self, tmp_path: Path) -> None:
        """Docker copies a directory's contents, so the host root mode never reaches the image."""
        root = tmp_path / "tree"
        root.mkdir()
        (root / "app.py").write_text("print(1)\n")
        (root / "sub").mkdir()
        (root / "sub" / "data.txt").write_text("data\n")

        hashes = set()
        for mode in (0o700, 0o755, 0o775):
            root.chmod(mode)
            hashes.add(_copy(str(root), "/app").content_hash(client=None))

        assert len(hashes) == 1

    def test_child_directory_mode_change_updates_hash(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        root = tmp_path / "tree"
        root.mkdir()
        child = root / "pkg"
        child.mkdir()
        (child / "module.py").write_text("VALUE = 1\n")
        child.chmod(0o755)
        hash_before = hash_path(str(root))

        child.chmod(0o700)

        assert hash_path(str(root)) != hash_before

    def test_directory_file_mode_change_updates_hash(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        pkg = tmp_path / "pkg"
        pkg.mkdir()
        script = pkg / "entry.sh"
        script.write_text("#!/bin/sh\n")
        script.chmod(0o644)
        hash_before = hash_path(str(pkg))
        script.chmod(0o755)
        hash_after = hash_path(str(pkg))
        assert hash_before != hash_after

    def test_empty_directory_changes_hash(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        root = tmp_path / "tree"
        root.mkdir()
        (root / "file.txt").write_text("data")
        hash_without_empty = hash_path(str(root))
        (root / "empty_sub").mkdir()
        hash_with_empty = hash_path(str(root))
        assert hash_without_empty != hash_with_empty

    def test_intra_tree_symlink_cycle_hashes_link_target(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        root = tmp_path / "cyclic"
        root.mkdir()
        (root / "data.txt").write_text("hello")
        loop = root / "loop"
        loop.symlink_to(".")
        h1 = hash_path(str(root))
        assert len(h1) == 64

        loop.unlink()
        loop.symlink_to("data.txt")
        h2 = hash_path(str(root))
        assert h1 != h2

    def test_intra_tree_relative_symlinks_hash_without_error(self, tmp_path: Path) -> None:
        """Relative links to siblings, parents, missing entries and each other stay hashable."""
        from containerspec._staging import hash_path

        root = tmp_path / "tree"
        (root / "sub").mkdir(parents=True)
        (root / "target.txt").write_text("data")
        (root / "link.txt").symlink_to("target.txt")
        (root / "sub" / "up.txt").symlink_to("../target.txt")
        (root / "dangling.txt").symlink_to("missing.txt")
        (root / "ping").symlink_to("pong")
        (root / "pong").symlink_to("ping")

        assert len(hash_path(str(root))) == 64

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_unreadable_subdirectory_raises_instead_of_hashing_as_empty(
        self, tmp_path: Path
    ) -> None:
        """An unlistable directory must fail loudly, not hash as if it were empty."""
        from containerspec._staging import hash_path

        root = tmp_path / "tree"
        locked = root / "locked"
        locked.mkdir(parents=True)
        (locked / "secret.txt").write_text("data")
        (root / "open.txt").write_text("open")

        locked.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                hash_path(str(root))
        finally:
            locked.chmod(0o755)

    def test_large_file_streamed_in_chunks_detects_tail_change(self, tmp_path: Path) -> None:
        from containerspec._staging import hash_path

        big = tmp_path / "blob.bin"
        prefix = b"x" * (65536 * 2 + 17)
        big.write_bytes(prefix + b"A")
        h1 = hash_path(str(big))
        big.write_bytes(prefix + b"B")
        h2 = hash_path(str(big))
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

    def test_non_utf8_posix_name_hashes_and_stages_via_fsencode(self, tmp_path: Path) -> None:
        """Surrogateescaped POSIX names hash and derive staged names without UnicodeEncodeError."""
        from containerspec._staging import hash_entry, staged_name

        non_utf8 = os.fsdecode(b"caf\xe9.txt")
        sample = tmp_path / "sample.txt"
        sample.write_bytes(b"payload")
        st = os.lstat(sample)

        h1 = hashlib.sha256()
        hash_entry(h1, rel_path=non_utf8, full_path=sample, st=st)
        h2 = hashlib.sha256()
        hash_entry(h2, rel_path="cafe.txt", full_path=sample, st=st)
        assert h1.hexdigest() != h2.hexdigest()

        name_a = staged_name(non_utf8, basename=non_utf8)
        name_b = staged_name(non_utf8, basename=non_utf8)
        assert name_a == name_b
        assert name_a.startswith("ctx_")
        assert name_a.endswith(f"/{non_utf8}")

    def test_tree_hash_is_deterministic_for_non_utf8_names_when_supported(
        self, tmp_path: Path
    ) -> None:
        """A directory with a raw non-UTF-8 filename hashes without encoding errors.

        APFS and similar filesystems reject invalid UTF-8 directory entries, so
        where the raw name cannot exist the same tree with a UTF-8 name still
        proves the walk hashes deterministically. The surrogate-escaped name
        itself is covered on every platform by
        ``test_non_utf8_posix_name_hashes_and_stages_via_fsencode``.
        """
        from containerspec._staging import hash_path

        tree = tmp_path / "tree"
        tree.mkdir()
        raw_name = os.fsdecode(b"caf\xe9.txt")
        entry = tree / raw_name
        try:
            entry.write_bytes(b"v1")
        except OSError as exc:
            if exc.errno != errno.EILSEQ:
                raise
            entry = tree / "cafe.txt"
            entry.write_bytes(b"v1")

        h1 = hash_path(str(tree))
        entry.write_bytes(b"v2")
        h2 = hash_path(str(tree))
        assert len(h1) == 64
        assert h1 != h2


def _pattern_ignores(tmp_path: Path, pattern: str, rel_path: str) -> bool:
    """Whether ``copy()``'s ignore filter excludes ``rel_path`` from its tree."""
    from containerspec._staging import hash_path

    tree = tmp_path / "tree"
    entry = tree / rel_path
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text("data")
    with_entry = hash_path(str(tree), ignore=(pattern,))
    entry.unlink()
    without_entry = hash_path(str(tree), ignore=(pattern,))
    return with_entry == without_entry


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

    @pytest.mark.parametrize("pattern", ["!", "!   "])
    def test_empty_negation_pattern_raises_value_error(self, tmp_path: Path, pattern: str) -> None:
        from containerspec import ImageSpec

        project = tmp_path / "project"
        project.mkdir()
        (project / "keep.txt").write_text("keep\n")

        with pytest.raises(ValueError, match="negation cannot be empty"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=["*.txt", pattern]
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

    @pytest.mark.parametrize(
        ("pattern", "rel_path", "ignored"),
        [
            pytest.param("?.log", "a.log", True, id="question-mark-matches-one-char"),
            pytest.param("?.log", "app.log", False, id="question-mark-not-three-chars"),
            pytest.param("*.py[co]", "mod.pyc", True, id="positive-class-matches"),
            pytest.param("*.py[co]", "mod.pyo", True, id="positive-class-second-char"),
            pytest.param("*.py[co]", "mod.py", False, id="positive-class-requires-a-member"),
            pytest.param("[!.]*", "visible.txt", True, id="negated-class-matches"),
            pytest.param("[!.]*", ".hidden", False, id="negated-class-spares-dotfile"),
            pytest.param("[^a-z]*", "9start.txt", True, id="caret-class-matches"),
            pytest.param("[^a-z]*", "astart.txt", False, id="caret-class-spares-range"),
            pytest.param("logs/**", "logs/a/b.txt", True, id="trailing-double-star-recursive"),
            pytest.param("**", "a/b/c.txt", True, id="standalone-double-star-matches-all"),
            pytest.param("sub/", "sub/nested.txt", True, id="trailing-slash-matches-directory"),
            pytest.param("./sub/*.py", "sub/a.py", True, id="leading-dot-slash-normalised"),
            pytest.param("/dist", "dist", True, id="leading-slash-matches-root"),
            pytest.param("/dist", "sub/dist", False, id="leading-slash-spares-nested"),
            pytest.param("./dist", "dist", True, id="leading-dot-slash-matches-root"),
            pytest.param("./dist", "sub/dist", False, id="leading-dot-slash-spares-nested"),
            pytest.param("*.py", "deep/a.py", True, id="slash-free-matches-any-depth"),
            pytest.param("a\\b.txt", "a\\b.txt", True, id="backslash-is-literal"),
            pytest.param("(a)+$^", "(a)+$^", True, id="metacharacters-match-literally"),
            pytest.param("(a)+$^", "aa", False, id="metacharacters-are-not-a-regex"),
            pytest.param("[]]", "]", True, id="literal-closing-bracket-class-matches"),
            pytest.param("[]]", "a", False, id="literal-closing-bracket-class-spares-other"),
            pytest.param("[^]]", "a", True, id="negated-closing-bracket-class-matches"),
            pytest.param("[^]]", "]", False, id="negated-closing-bracket-class-spares-bracket"),
            pytest.param("[[a]", "[", True, id="nested-open-bracket-class-matches-bracket"),
            pytest.param("[[a]", "a", True, id="nested-open-bracket-class-matches-letter"),
            pytest.param("[[a]", "b", False, id="nested-open-bracket-class-spares-other"),
        ],
    )
    def test_ignore_pattern_matrix(
        self, tmp_path: Path, pattern: str, rel_path: str, ignored: bool
    ) -> None:
        """Every documented glob branch excludes exactly the entries it should."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            assert _pattern_ignores(tmp_path, pattern, rel_path) is ignored

    @pytest.mark.parametrize("pattern", ["[z-a]", "[!a-]", "./", "/", "//", "!/", "!./", "!///"])
    def test_malformed_glob_pattern_raises_at_construction(
        self, tmp_path: Path, pattern: str
    ) -> None:
        """A bad character range or degenerate pattern fails eagerly, before hashing."""
        from containerspec import ImageSpec

        with pytest.raises(ValueError, match="Invalid ignore pattern"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(tmp_path / "not-on-disk"),
                "/app",
                ignore=[pattern],
            )

    def test_trailing_slash_pattern_ignores_directories_only(self, tmp_path: Path) -> None:
        """``build/`` excludes directories named ``build`` but keeps regular files and symlinks."""
        from containerspec._staging import hash_path

        project = tmp_path / "project"
        (project / "build").mkdir(parents=True)
        (project / "scripts").mkdir(parents=True)
        (project / "target_dir").mkdir(parents=True)
        (project / "links").mkdir(parents=True)
        (project / "build" / "out.o").write_bytes(b"v1")
        script_file = project / "scripts" / "build"
        script_file.write_text("#!/bin/sh\necho v1\n")
        dir_link = project / "links" / "build"
        dir_link.symlink_to("../target_dir")

        h_before = hash_path(str(project), ignore=("build/",))

        # Mutating inside the ignored build/ directory must not affect the hash.
        (project / "build" / "out.o").write_bytes(b"v2")
        assert hash_path(str(project), ignore=("build/",)) == h_before

        # Mutating the same-named regular file must bust the hash.
        script_file.write_text("#!/bin/sh\necho v2\n")
        h_after_file = hash_path(str(project), ignore=("build/",))
        assert h_after_file != h_before

        # Changing the symlink-to-directory named "build" must also bust the hash.
        dir_link.unlink()
        dir_link.symlink_to("../scripts")
        h_after_link = hash_path(str(project), ignore=("build/",))
        assert h_after_link != h_after_file

    def test_path_qualified_trailing_slash_pattern_ignores_directory_only(
        self, tmp_path: Path
    ) -> None:
        """``sub/build/`` excludes directory ``sub/build`` while keeping regular file ``sub/build``."""
        from containerspec._staging import hash_path

        dir_tree = tmp_path / "with_dir"
        (dir_tree / "sub" / "build").mkdir(parents=True)
        (dir_tree / "sub" / "build" / "artifact.bin").write_bytes(b"v1")
        h_dir_before = hash_path(str(dir_tree), ignore=("sub/build/",))
        (dir_tree / "sub" / "build" / "artifact.bin").write_bytes(b"v2")
        assert hash_path(str(dir_tree), ignore=("sub/build/",)) == h_dir_before

        file_tree = tmp_path / "with_file"
        (file_tree / "sub").mkdir(parents=True)
        (file_tree / "sub" / "build").write_text("v1\n")
        h_file_before = hash_path(str(file_tree), ignore=("sub/build/",))
        (file_tree / "sub" / "build").write_text("v2\n")
        assert hash_path(str(file_tree), ignore=("sub/build/",)) != h_file_before

        link_tree = tmp_path / "with_link"
        (link_tree / "sub").mkdir(parents=True)
        (link_tree / "real_dir").mkdir()
        (link_tree / "alt_dir").mkdir()
        (link_tree / "sub" / "build").symlink_to("../real_dir")
        h_link_before = hash_path(str(link_tree), ignore=("sub/build/",))
        (link_tree / "sub" / "build").unlink()
        (link_tree / "sub" / "build").symlink_to("../alt_dir")
        assert hash_path(str(link_tree), ignore=("sub/build/",)) != h_link_before

    def test_leading_slash_trailing_slash_ignores_root_dir_only(self, tmp_path: Path) -> None:
        """``/dist/`` excludes root directory ``dist/`` while sparing root file ``dist`` and ``sub/dist/``."""
        from containerspec._staging import hash_path

        dir_tree = tmp_path / "with_dirs"
        (dir_tree / "dist").mkdir(parents=True)
        (dir_tree / "sub" / "dist").mkdir(parents=True)
        (dir_tree / "dist" / "out.bin").write_bytes(b"v1")
        (dir_tree / "sub" / "dist" / "keep.bin").write_bytes(b"k1")

        h_before = hash_path(str(dir_tree), ignore=("/dist/",))
        # Mutating root dist/ is ignored.
        (dir_tree / "dist" / "out.bin").write_bytes(b"v2")
        assert hash_path(str(dir_tree), ignore=("/dist/",)) == h_before
        # Mutating nested sub/dist/ busts the hash.
        (dir_tree / "sub" / "dist" / "keep.bin").write_bytes(b"k2")
        assert hash_path(str(dir_tree), ignore=("/dist/",)) != h_before

        # A regular file named `dist` at root is NOT ignored by `/dist/`.
        file_tree = tmp_path / "with_root_file"
        file_tree.mkdir()
        (file_tree / "dist").write_text("file-v1\n")
        h_file = hash_path(str(file_tree), ignore=("/dist/",))
        (file_tree / "dist").write_text("file-v2\n")
        assert hash_path(str(file_tree), ignore=("/dist/",)) != h_file

    def test_ignore_on_single_regular_file_raises_value_error(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec, SpecValidationError

        pyc = tmp_path / "cache.pyc"
        pyc.write_bytes(b"pyc")

        with pytest.raises(SpecValidationError, match="apply only to directory sources"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(pyc), "/app/cache.pyc", ignore=["*.pyc"]
            )

    def test_ignore_on_multiple_regular_files_only_raises_value_error(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec, SpecValidationError

        a = tmp_path / "a.txt"
        b = tmp_path / "b.pyc"
        a.write_text("a\n")
        b.write_bytes(b"pyc")

        with pytest.raises(SpecValidationError, match="apply only to directory sources"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                [str(a), str(b)], "/app/", ignore=["*.pyc"]
            )

    def test_ignore_on_mixed_directory_and_regular_file_succeeds(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        src_dir = tmp_path / "src_dir"
        src_dir.mkdir()
        (src_dir / "keep.py").write_text("x = 1\n")
        (src_dir / "skip.pyc").write_bytes(b"v1")
        readme = tmp_path / "README.md"
        readme.write_text("# v1\n")

        spec1 = ImageSpec.from_registry("base", pin_digest=False).copy(
            [str(src_dir), str(readme)], "/app/", ignore=["*.pyc"]
        )
        # Mutating an ignored file inside src_dir does not change the hash.
        (src_dir / "skip.pyc").write_bytes(b"v2")
        spec2 = ImageSpec.from_registry("base", pin_digest=False).copy(
            [str(src_dir), str(readme)], "/app/", ignore=["*.pyc"]
        )
        assert spec1.content_hash(client=None) == spec2.content_hash(client=None)

        # Mutating the explicitly named regular file busts the hash.
        readme.write_text("# v2\n")
        spec3 = ImageSpec.from_registry("base", pin_digest=False).copy(
            [str(src_dir), str(readme)], "/app/", ignore=["*.pyc"]
        )
        assert spec2.content_hash(client=None) != spec3.content_hash(client=None)

    def test_ignore_preserves_missing_and_symlink_errors_for_non_directory_sources(
        self, tmp_path: Path
    ) -> None:
        from containerspec import ImageSpec

        missing = tmp_path / "missing.pyc"
        with pytest.raises(FileNotFoundError, match="does not exist"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(missing), "/app/missing.pyc", ignore=["*.pyc"]
            )

        target = tmp_path / "real.pyc"
        target.write_bytes(b"pyc")
        link = tmp_path / "link.pyc"
        link.symlink_to("real.pyc")
        with pytest.raises(ValueError, match="is a symlink"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(link), "/app/link.pyc", ignore=["*.pyc"]
            )

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="POSIX FIFO required")
    def test_ignore_on_special_file_source_raises_directory_error(self, tmp_path: Path) -> None:
        """A non-directory special file is rejected by the ignore rule, not by hashing."""
        from containerspec import ImageSpec, SpecValidationError

        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)

        with pytest.raises(SpecValidationError, match="apply only to directory sources"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(pipe), "/app/pipe", ignore=["*.tmp"]
            )


class TestCopyIgnoreNegation:
    """Ordered ``!`` rules re-include exactly what a later rule matches."""

    @staticmethod
    def _write_dockerignore(tmp_path: Path, text: str) -> tuple[str, ...]:
        from containerspec._staging import load_dockerignore

        path = tmp_path / ".dockerignore"
        path.write_text(text, encoding="utf-8")
        return load_dockerignore(path)

    def test_deny_by_default_ships_only_reincluded_paths(self, tmp_path: Path) -> None:
        """``*`` plus ``!`` re-inclusions excludes and includes exactly those paths."""
        from containerspec import ImageSpec

        patterns = self._write_dockerignore(
            tmp_path, "*\n!app/\n**/*.png\n!web/public/brand/*.png\n"
        )
        assert patterns == ("/*", "!/app", "**/*.png", "!web/public/brand/*.png")

        project = tmp_path / "project"
        (project / "app" / "img").mkdir(parents=True)
        (project / "web" / "public" / "brand").mkdir(parents=True)
        (project / "secrets").mkdir()
        (project / "app" / "main.py").write_text("print(1)\n")
        (project / "app" / "img" / "logo.png").write_bytes(b"app-png")
        (project / "web" / "public" / "brand" / "logo.png").write_bytes(b"brand-png")
        (project / "web" / "public" / "other.txt").write_text("other\n")
        (project / "secrets" / "key.pem").write_text("secret\n")
        (project / "README.md").write_text("readme\n")

        def build() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=patterns
            )

        spec = build()
        assert staged_relative_files(spec) == {"app/main.py", "web/public/brand/logo.png"}

        (project / "app" / "main.py").write_text("print(2)\n")
        mutated_included = build()
        assert mutated_included.content_hash(client=None) != spec.content_hash(client=None)

        (project / "secrets" / "key.pem").write_text("rotated\n")
        (project / "README.md").write_text("readme v2\n")
        (project / "web" / "public" / "other.txt").write_text("other v2\n")
        (project / "app" / "img" / "logo.png").write_bytes(b"app-png-v2")
        rebuilt = build()
        assert rebuilt.content_hash(client=None) == mutated_included.content_hash(client=None)
        assert staged_relative_files(rebuilt) == {"app/main.py", "web/public/brand/logo.png"}

    def test_direct_negation_order_is_semantic(self, tmp_path: Path) -> None:
        """``("*", "!app/")`` and ``("!app/", "*")`` select opposite trees."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "app").mkdir(parents=True)
        (project / "app" / "main.py").write_text("print(1)\n")
        (project / "drop.txt").write_text("drop\n")
        base = ImageSpec.from_registry("base", pin_digest=False)

        included = base.copy(str(project), "/app", ignore=["*", "!app/"])
        assert staged_relative_files(included) == {"app/main.py"}

        excluded = base.copy(str(project), "/app", ignore=["!app/", "*"])
        assert staged_relative_files(excluded) == set()

    def test_dot_negation_is_accepted_as_a_noop(self, tmp_path: Path) -> None:
        """Direct ``!.`` stays symmetric with positive ``.`` and selects the whole tree."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "nested").mkdir(parents=True)
        (project / "root.txt").write_text("root\n")
        (project / "nested" / "keep.txt").write_text("nested\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["!."]
        )

        assert staged_relative_files(spec) == {"root.txt", "nested/keep.txt"}

    def test_double_bang_reincludes_literal_bang_filenames(self, tmp_path: Path) -> None:
        """``!!name`` strips one negation marker and matches a literal ``!name``."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "nested").mkdir(parents=True)
        (project / "!keep.txt").write_text("root literal bang\n")
        (project / "nested" / "!keep.txt").write_text("nested literal bang\n")
        (project / "keep.txt").write_text("ordinary\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*", "!!keep.txt"]
        )

        assert staged_relative_files(spec) == {"!keep.txt", "nested/!keep.txt"}

    def test_standalone_double_star_negation_reincludes_nested_tree(self, tmp_path: Path) -> None:
        """A later ``!**`` reverses a deny-by-default rule at every depth."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "app" / "nested").mkdir(parents=True)
        (project / "root.txt").write_text("root\n")
        (project / "app" / "nested" / "keep.txt").write_text("nested\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*", "!**"]
        )

        assert staged_relative_files(spec) == {"root.txt", "app/nested/keep.txt"}

    def test_later_exclusion_beats_an_earlier_reinclusion(self, tmp_path: Path) -> None:
        """Ancestor re-exclusion (``a``, ``!a/b``, ``a``) strictly excludes ``a/b`` under last-match-wins semantics, intentionally stricter than Docker/Moby's daemon behaviour."""
        from containerspec import ImageSpec

        patterns = self._write_dockerignore(tmp_path, "a\n!a/b\na\n")
        assert patterns == ("/a", "!a/b", "/a")
        project = tmp_path / "project"
        (project / "a").mkdir(parents=True)
        (project / "a" / "b").write_text("b\n")
        (project / "a" / "c").write_text("c\n")
        (project / "keep.py").write_text("keep\n")

        def build() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=patterns
            )

        spec = build()
        assert staged_relative_files(spec) == {"keep.py"}
        (project / "a" / "b").write_text("changed\n")
        assert build().content_hash(client=None) == spec.content_hash(client=None)

    def test_duplicate_reexclusion_removes_the_reincluded_tree(self, tmp_path: Path) -> None:
        """``A``, ``!A``, ``A`` ends excluded because the last match wins."""
        from containerspec import ImageSpec

        patterns = self._write_dockerignore(tmp_path, "A\n!A\nA\n")
        assert patterns == ("/A", "!/A", "/A")
        project = tmp_path / "project"
        (project / "A").mkdir(parents=True)
        (project / "A" / "inside.txt").write_text("inside\n")
        (project / "keep.py").write_text("keep\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=patterns
        )
        assert staged_relative_files(spec) == {"keep.py"}

    def test_negation_class_with_a_slash_reaches_nested_descendants(self, tmp_path: Path) -> None:
        """A ``/`` inside ``[...]`` is not a separator, so pruning must still descend."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "sub" / "ax" / "y").mkdir(parents=True)
        (project / "sub" / "ax" / "y" / "keep.txt").write_text("keep\n")
        (project / "sub" / "ax" / "y" / "drop.txt").write_text("drop\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=["*", "!sub/[a/]x/y/keep.txt"]
        )
        assert staged_relative_files(spec) == {"sub/ax/y/keep.txt"}

    def test_nested_rules_select_only_the_deepest_reinclusion(self, tmp_path: Path) -> None:
        """Re-excluding ``app/*`` and re-including one nested path filters by depth."""
        from containerspec import ImageSpec

        patterns = self._write_dockerignore(
            tmp_path,
            "*\n!app/\napp/*\n!app/config/\napp/config/*\n!app/config/*.json\n",
        )
        project = tmp_path / "project"
        (project / "app" / "config").mkdir(parents=True)
        (project / "app" / "main.py").write_text("print(1)\n")
        (project / "app" / "config" / "settings.json").write_text("{}\n")
        (project / "app" / "config" / "readme.txt").write_text("readme\n")

        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=patterns
        )
        assert staged_relative_files(spec) == {"app/config/settings.json"}

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_pruned_excluded_subtree_is_never_read(self, tmp_path: Path) -> None:
        """An unreadable dir and an escaping link inside a pruned tree never break a copy."""
        from containerspec import ImageSpec

        patterns = self._write_dockerignore(tmp_path, "*\n!app/\n")
        project = tmp_path / "project"
        (project / "app").mkdir(parents=True)
        (project / "app" / "main.py").write_text("print(1)\n")
        locked = project / "secrets" / "locked"
        locked.mkdir(parents=True)
        (locked / "secret.txt").write_text("secret\n")
        (project / "secrets" / "leak").symlink_to("/etc/hostname")
        locked.chmod(0o000)
        try:
            spec = ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=patterns
            )
            assert staged_relative_files(spec) == {"app/main.py"}
            hash_before = spec.content_hash(client=None)
        finally:
            locked.chmod(0o755)

        (locked / "secret.txt").write_text("changed\n")
        rebuilt = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=patterns
        )
        assert rebuilt.content_hash(client=None) == hash_before
        assert staged_relative_files(rebuilt) == {"app/main.py"}

    def test_escaping_symlink_in_a_reincluded_path_is_rejected(self, tmp_path: Path) -> None:
        """Re-including a subtree restores symlink containment validation for it."""
        from containerspec import ImageSpec

        (tmp_path / "outside.txt").write_text("outside\n")
        project = tmp_path / "project"
        (project / "app").mkdir(parents=True)
        (project / "app" / "leak").symlink_to("../../outside.txt")

        with pytest.raises(ValueError, match="cannot be staged inside the copied tree"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=["/*", "!/app"]
            )

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_unreadable_directory_needed_for_reinclusion_propagates(self, tmp_path: Path) -> None:
        """A negation that may match below an unreadable dir must fail, not silently skip."""
        from containerspec import ImageSpec

        project = tmp_path / "project"
        (project / "app" / "locked").mkdir(parents=True)
        (project / "app" / "locked" / "keep.txt").write_text("keep\n")
        locked = project / "app" / "locked"
        locked.chmod(0o000)
        base = ImageSpec.from_registry("base", pin_digest=False)
        try:
            pruned = base.copy(str(project), "/app", ignore=["/*", "!/app", "app/locked"])
            assert staged_relative_files(pruned) == set()

            with pytest.raises(PermissionError):
                base.copy(
                    str(project),
                    "/app",
                    ignore=["/*", "!/app", "app/locked", "!app/locked/keep.txt"],
                )
        finally:
            locked.chmod(0o755)


class TestLoadDockerignore:
    """load_dockerignore() translates .dockerignore rules into copy() ignore patterns."""

    @staticmethod
    def _write(tmp_path: Path, text: str) -> Path:
        path = tmp_path / ".dockerignore"
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def _project_tree(tmp_path: Path) -> Path:
        project = tmp_path / "project"
        (project / "sub").mkdir(parents=True)
        (project / "main.py").write_text("print('ok')\n")
        (project / "README.md").write_text("root readme\n")
        (project / "sub" / "NOTES.md").write_text("nested notes\n")
        return project

    def test_translates_rules_to_root_anchored_patterns_in_file_order(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(
            tmp_path, "# build artifacts\n*.md\nbuild/\n**\n**/*.md\n./src/gen.py\na//b\n"
        )
        assert load_dockerignore(path) == (
            "/*.md",
            "/build",
            "**",
            "**/*.md",
            "src/gen.py",
            "a/b",
        )

    def test_skips_blank_lines_and_column_one_comments_only(self, tmp_path: Path) -> None:
        """An indented ``#`` is a literal rule, exactly as Docker parses it."""
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "\n   \n# comment\n   # indented is a rule\n*.log\n")
        assert load_dockerignore(path) == ("/# indented is a rule", "/*.log")

    def test_strips_utf8_bom(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = tmp_path / ".dockerignore"
        path.write_bytes(b"\xef\xbb\xbf*.log\n")
        assert load_dockerignore(path) == ("/*.log",)

    def test_translates_negation_rules_in_file_order(self, tmp_path: Path) -> None:
        """A leading ``!`` survives translation; whitespace after it is stripped."""
        from containerspec._staging import load_dockerignore

        path = self._write(
            tmp_path,
            "*\n!app/\n! web/public/brand/*.png\n!!literal\n!**\n",
        )
        assert load_dockerignore(path) == (
            "/*",
            "!/app",
            "!web/public/brand/*.png",
            "!/!literal",
            "!**",
        )

    @pytest.mark.parametrize(
        ("rule", "problem"),
        [
            pytest.param("!", "cannot be empty", id="bare-negation"),
            pytest.param("! ", "cannot be empty", id="negation-with-space"),
            pytest.param("!/", "does not name any path", id="negated-slash"),
            pytest.param("!.", "does not name any path", id="negated-dot"),
            pytest.param("!./", "does not name any path", id="negated-dot-slash"),
            pytest.param("!../x", "'..' path segments", id="negated-parent-segment"),
            pytest.param(
                "!a**b.txt", "'**' must be a whole path segment", id="negated-embedded-double-star"
            ),
            pytest.param("!a\\b.txt", "backslash escapes", id="negated-backslash-escape"),
            pytest.param("![!a-z]*", "'[!'", id="negated-bang-class"),
            pytest.param("a\\b.txt", "backslash escapes", id="backslash-escape"),
            pytest.param("src/../secrets", "'..' path segments", id="parent-segment"),
            pytest.param(
                "a**b.txt", "'**' must be a whole path segment", id="embedded-double-star"
            ),
            pytest.param("**.*", "'**' must be a whole path segment", id="double-star-prefix-glob"),
            pytest.param("foo**", "'**' must be a whole path segment", id="trailing-double-star"),
            pytest.param(".", "does not name any path", id="bare-dot"),
            pytest.param("/", "does not name any path", id="bare-slash"),
            pytest.param("./", "does not name any path", id="dot-slash"),
            pytest.param("[!a-z]*", "'[!'", id="bang-class-negation"),
            pytest.param("[a-z", "never closed", id="unclosed-bracket"),
            pytest.param("[z-a]*", "bad character range", id="reversed-range"),
            pytest.param("[a-]*", "malformed character class", id="trailing-range-hyphen"),
            pytest.param("[-a]*", "malformed character class", id="leading-range-hyphen"),
            pytest.param("[]a]*", "malformed character class", id="leading-closing-bracket"),
        ],
    )
    def test_unsupported_rules_fail_closed_with_path_and_line(
        self, tmp_path: Path, rule: str, problem: str
    ) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "# header\n\n" + rule + "\n")
        with pytest.raises(ValueError, match=re.escape(f"{path}:3") + ".*" + re.escape(problem)):
            load_dockerignore(path)

    def test_root_only_rule_ignores_root_markdown_but_not_nested(self, tmp_path: Path) -> None:
        """Docker's slash-free ``*.md`` is root-anchored: nested markdown still ships."""
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = self._project_tree(tmp_path)
        dockerignore = self._write(tmp_path, "*.md\n")

        def copy_project() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=load_dockerignore(dockerignore)
            )

        spec_before = copy_project()
        staged = staged_relative_files(spec_before)
        assert "README.md" not in staged
        assert "sub/NOTES.md" in staged
        assert "main.py" in staged

        # Root markdown is out of the hash; nested markdown is still in it.
        (project / "README.md").write_text("root readme v2\n")
        assert copy_project().content_hash(client=None) == spec_before.content_hash(client=None)
        (project / "sub" / "NOTES.md").write_text("nested notes v2\n")
        assert copy_project().content_hash(client=None) != spec_before.content_hash(client=None)

    def test_double_star_rule_ignores_nested_markdown(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = self._project_tree(tmp_path)
        dockerignore = self._write(tmp_path, "**/*.md\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=load_dockerignore(dockerignore)
        )

        staged = staged_relative_files(spec)
        assert "README.md" not in staged
        assert "sub/NOTES.md" not in staged
        assert "main.py" in staged

        (project / "sub" / "NOTES.md").write_text("nested notes v2\n")
        spec_after = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=load_dockerignore(dockerignore)
        )
        assert spec.content_hash(client=None) == spec_after.content_hash(client=None)

    def test_whole_segment_double_star_rules_exclude_through_staging_and_hashing(
        self, tmp_path: Path
    ) -> None:
        """``**`` spans directories only as a whole segment, in every position."""
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = tmp_path / "project"
        (project / "a" / "x" / "y").mkdir(parents=True)
        (project / "sub").mkdir()
        for name in (
            "keep.txt",
            "skip.txt",
            "sub/skip.txt",
            "sub/deep.txt",
            "a/b.txt",
            "a/x/b.txt",
            "a/x/y/b.txt",
        ):
            (project / name).write_text(name + "\n")
        dockerignore = self._write(tmp_path, "**/skip.txt\nsub/**\na/**/b.txt\n")
        patterns = load_dockerignore(dockerignore)

        def copy_project() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=patterns
            )

        spec_before = copy_project()
        staged = staged_relative_files(spec_before)
        assert "keep.txt" in staged
        assert "skip.txt" not in staged
        assert "sub/skip.txt" not in staged
        assert "sub/deep.txt" not in staged
        assert "a/b.txt" not in staged
        assert "a/x/b.txt" not in staged
        assert "a/x/y/b.txt" not in staged

        (project / "a" / "x" / "b.txt").write_text("excluded change\n")
        assert copy_project().content_hash(client=None) == spec_before.content_hash(client=None)
        (project / "keep.txt").write_text("included change\n")
        assert copy_project().content_hash(client=None) != spec_before.content_hash(client=None)

    def test_build_rule_prunes_root_subtree_but_keeps_src_build(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = tmp_path / "project"
        (project / "src" / "build").mkdir(parents=True)
        (project / "build").mkdir()
        (project / "build" / "out.js").write_text("root build\n")
        (project / "src" / "build" / "keep.js").write_text("nested build\n")
        dockerignore = self._write(tmp_path, "build/\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=load_dockerignore(dockerignore)
        )

        staged = staged_relative_files(spec)
        assert "build/out.js" not in staged
        assert "src/build/keep.js" in staged

    def test_bom_comments_and_blank_lines_flow_through_copy(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = tmp_path / "project"
        project.mkdir()
        (project / "main.py").write_text("print('ok')\n")
        (project / "debug.log").write_text("noisy\n")

        dockerignore = tmp_path / ".dockerignore"
        dockerignore.write_bytes(b"\xef\xbb\xbf# logs\n\n*.log\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=load_dockerignore(dockerignore)
        )

        staged = staged_relative_files(spec)
        assert "main.py" in staged
        assert "debug.log" not in staged

    def test_character_class_rules_work_through_copy(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = tmp_path / "project"
        (project / "sub").mkdir(parents=True)
        (project / "main.py").write_text("print('ok')\n")
        (project / "main.pyc").write_bytes(b"root pyc")
        (project / "main.pyo").write_bytes(b"root pyo")
        (project / "Top.txt").write_text("capitalised\n")
        (project / "sub" / "mod.pyc").write_bytes(b"nested pyc")
        (project / "sub" / "Mod.txt").write_text("nested capitalised\n")
        dockerignore = self._write(tmp_path, "*.py[co]\n[^a-z]*\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            str(project), "/app", ignore=load_dockerignore(dockerignore)
        )

        staged = staged_relative_files(spec)
        assert staged == {"main.py", "sub/mod.pyc", "sub/Mod.txt"}

    def test_literal_exclamation_rules_keep_their_polarity_through_hashing_and_staging(
        self, tmp_path: Path
    ) -> None:
        """A ``!`` starting a path segment is part of the path, not a negation."""
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        project = tmp_path / "project"
        (project / "!secrets").mkdir(parents=True)
        (project / "!secrets" / "key.txt").write_text("re-included secret\n")
        (project / "!secrets" / "other.txt").write_text("excluded secret\n")
        (project / "!").mkdir()
        (project / "!" / "file.txt").write_text("excluded bang directory\n")
        (project / "main.py").write_text("print('ok')\n")
        path = self._write(
            tmp_path, "/!secrets/\n./!secrets/key.txt\n/!/file.txt\n!!secrets/key.txt\n"
        )

        assert load_dockerignore(path) == (
            "/!secrets",
            "/!secrets/key.txt",
            "/!/file.txt",
            "!/!secrets/key.txt",
        )

        def copy_project() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(project), "/app", ignore=load_dockerignore(path)
            )

        spec = copy_project()
        assert staged_relative_files(spec) == {"!secrets/key.txt", "main.py"}
        baseline = spec.content_hash(client=None)

        (project / "!secrets" / "other.txt").write_text("excluded change\n")
        (project / "!" / "file.txt").write_text("excluded change\n")
        assert copy_project().content_hash(client=None) == baseline

        (project / "!secrets" / "key.txt").write_text("re-included change\n")
        reincluded = copy_project()
        assert reincluded.content_hash(client=None) != baseline

        (project / "main.py").write_text("print('included change')\n")
        assert copy_project().content_hash(client=None) != reincluded.content_hash(client=None)


class TestLoadDockerignoreSubdir:
    """``load_dockerignore(..., subdir=)`` rebases every rule onto a subdirectory."""

    @staticmethod
    def _write(tmp_path: Path, text: str) -> Path:
        path = tmp_path / ".dockerignore"
        path.write_text(text, encoding="utf-8")
        return path

    @staticmethod
    def _write_monorepo(root: Path) -> Path:
        """A repository tree whose ``web/`` subtree needs ancestors, negations, and globs."""
        files = (
            "app/main.py",
            "web/index.html",
            "web/main.ts",
            "web/keep.log",
            "web/drop.log",
            "web/dist/bundle.js",
            "web/dist/nested/chunk.js",
            "web/src/index.ts",
            "web/src/main.ts",
            "web/src/web/dist/generated.js",
            "web/a/b.txt",
            "web/a/c.txt",
            "web/generated/out.txt",
            "web/!generated/keep.txt",
            "web/!generated/drop.txt",
            "web/docs/notes.md",
            "other/x.txt",
        )
        for name in files:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"{name}\n")
        return root

    @staticmethod
    def _selected(root: Path, patterns: tuple[str, ...]) -> set[str]:
        from containerspec._staging import iter_tree_entries

        return {rel for rel, _path, _stat in iter_tree_entries(root, patterns)}

    def test_root_subdirs_preserve_the_exact_root_translation(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(
            tmp_path, "# header\n*\n!app/\n**/*.png\n!web/public/brand/*.png\nweb/dist/\n"
        )
        root_translation = load_dockerignore(path)

        for subdir in (None, ".", "./", ".//./"):
            assert load_dockerignore(path, subdir=subdir) == root_translation

    @pytest.mark.parametrize(
        ("subdir", "problem"),
        [
            pytest.param("", "empty or whitespace-only", id="empty"),
            pytest.param("   ", "empty or whitespace-only", id="whitespace"),
            pytest.param("/web", "must be relative", id="absolute"),
            pytest.param("web\\dist", "path separators", id="backslash"),
            pytest.param("web/../dist", "'..' segment", id="parent-segment"),
            pytest.param("..", "'..' segment", id="bare-parent"),
            pytest.param("web/\x00dist", "control characters", id="nul"),
            pytest.param("web\n/dist", "control characters", id="newline"),
            pytest.param("web/\x85dist", "control characters", id="c1-control"),
        ],
    )
    def test_invalid_subdirs_fail_closed(self, tmp_path: Path, subdir: str, problem: str) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "web/dist\n")

        with pytest.raises(ValueError, match=re.escape(problem)):
            load_dockerignore(path, subdir=subdir)

    def test_non_string_subdir_is_a_type_error(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "web/dist\n")

        with pytest.raises(TypeError, match="subdir must be a str or None"):
            load_dockerignore(path, subdir=b"web")  # type: ignore[arg-type]  # runtime boundary

    def test_derives_exact_rule_suffixes_in_file_order(self, tmp_path: Path) -> None:
        """Ancestors become universal rules, inner rules keep only live suffixes."""
        from containerspec._staging import load_dockerignore

        path = self._write(
            tmp_path,
            "*.md\nsub/*.txt\nweb/*\n**/web/dist\nweb/**\n!web/generated\na/**/b\n",
        )

        assert load_dockerignore(path, subdir="web") == (
            "/*",
            "**/web/dist",
            "/dist",
            "**",
            "!/generated",
        )
        assert load_dockerignore(path, subdir="./web//") == load_dockerignore(path, subdir="web")

    def test_treats_glob_metacharacters_in_subdir_as_literal_names(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "web[[]1]/dist\nweb[[]1]/keep.txt\nweb1/dist\n")

        assert load_dockerignore(path, subdir="web[1]") == ("/dist", "/keep.txt")
        assert load_dockerignore(path, subdir="web1") == ("/dist",)

    def test_validates_every_rule_even_when_the_subdir_drops_it(self, tmp_path: Path) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "web/*\nnope**\n")

        with pytest.raises(ValueError, match=re.escape(f"{path}:2") + ".*whole path segment"):
            load_dockerignore(path, subdir="web")

    @pytest.mark.parametrize(
        "rules",
        [
            pytest.param("web\n", id="excluded-subdirectory"),
            pytest.param("!web\n", id="reincluded-subdirectory"),
            pytest.param("web/dist/\n", id="excluded-inner-directory"),
            pytest.param("**/web/dist\n", id="double-star-ancestor"),
            pytest.param("web/**\n", id="trailing-double-star"),
            pytest.param("**/**/dist\n", id="consecutive-double-star"),
            pytest.param("**/*.log\n!web/keep.log\n", id="negation-after-glob"),
            pytest.param("web/[ab]/\nweb/?.log\n", id="character-class-and-question"),
            pytest.param("web/generated/**\n!web/generated/out.txt\n", id="reincluded-file"),
            pytest.param("*\n!web/\nweb/*\n!web/keep.log\n", id="layered-deny-and-reinclusion"),
            pytest.param("web/a\n!web/a/b.txt\nweb/a\n", id="reexcluded-ancestor"),
            pytest.param("web\n!web/**\n", id="universal-reinclusion-after-exclusion"),
            pytest.param(
                "*\n!web/\nweb/!generated\n!web/!generated/keep.txt\n",
                id="literal-exclamation-residuals",
            ),
            pytest.param("**\n", id="universal-exclusion"),
            pytest.param("**\n!web/keep.log\n", id="deny-everything-but-one-reincluded-file"),
        ],
    )
    def test_rebased_selection_matches_the_full_tree_subset(
        self, tmp_path: Path, rules: str
    ) -> None:
        """The derivative selects exactly the entries the full-tree scan keeps under ``web/``."""
        from containerspec._staging import load_dockerignore

        tree = self._write_monorepo(tmp_path / "repo")
        path = self._write(tmp_path, rules)
        full = self._selected(tree, load_dockerignore(path))
        expected = {rel.removeprefix("web/") for rel in full if rel.startswith("web/")}

        rebased = load_dockerignore(path, subdir="web")

        assert self._selected(tree / "web", rebased) == expected

    def test_nested_subdir_selection_matches_the_full_tree_subset(self, tmp_path: Path) -> None:
        """Derivation composes across segments without dropping ordered negations."""
        from containerspec._staging import load_dockerignore

        tree = self._write_monorepo(tmp_path / "repo")
        path = self._write(
            tmp_path,
            "*\n!web/\n!web/src/\nweb/src/*.ts\n!web/src/index.ts\n**/web/dist\n",
        )
        full = self._selected(tree, load_dockerignore(path))
        expected = {rel.removeprefix("web/src/") for rel in full if rel.startswith("web/src/")}

        rebased = load_dockerignore(path, subdir="web/./src")

        assert expected == {"index.ts", "web"}
        assert self._selected(tree / "web" / "src", rebased) == expected

    def test_rebase_preserves_literal_exclamation_in_residual_directory(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import load_dockerignore

        tree = tmp_path / "repo"
        output = tree / "web" / "!generated" / "output.txt"
        output.parent.mkdir(parents=True)
        output.write_text("excluded\n")
        path = self._write(tmp_path, "web/!generated/output.txt\n")
        full = self._selected(tree, load_dockerignore(path))
        expected = {rel.removeprefix("web/") for rel in full if rel.startswith("web/")}

        rebased = load_dockerignore(path, subdir="web")

        assert rebased == ("/!generated/output.txt",)
        assert self._selected(tree / "web", rebased) == expected

    def test_rebases_literal_exclamation_rules_without_inverting_polarity(
        self, tmp_path: Path
    ) -> None:
        from containerspec._staging import load_dockerignore

        path = self._write(tmp_path, "/!secrets/key.txt\n!!secrets/key.txt\n")

        assert load_dockerignore(path) == ("/!secrets/key.txt", "!/!secrets/key.txt")
        assert load_dockerignore(path, subdir="secrets") == ()
        assert load_dockerignore(path, subdir="!secrets") == ("/key.txt", "!/key.txt")

    def test_literal_exclamation_subdir_rebase_ships_the_same_files_through_copy_and_staging(
        self, tmp_path: Path
    ) -> None:
        """A ``!``-prefixed subdirectory keeps its exclusion and re-inclusion after rebasing."""
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        tree = tmp_path / "repo"
        (tree / "!secrets").mkdir(parents=True)
        (tree / "!secrets" / "key.txt").write_text("included\n")
        (tree / "!secrets" / "other.txt").write_text("excluded\n")
        (tree / "main.py").write_text("print('ok')\n")
        path = self._write(tmp_path, "*\n/!secrets/other.txt\n!!secrets/key.txt\n")
        full_patterns = load_dockerignore(path)
        rebased_patterns = load_dockerignore(path, subdir="!secrets")

        def copy_full() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(tree), "/app", ignore=full_patterns
            )

        def copy_secrets() -> ImageSpec:
            return ImageSpec.from_registry(
                "base", pin_digest=False, context_dir=tree / "!secrets"
            ).copy(".", "/app", ignore=rebased_patterns)

        whole = staged_relative_files(copy_full())
        expected = {rel.removeprefix("!secrets/") for rel in whole if rel.startswith("!secrets/")}
        assert expected == {"key.txt"}
        assert staged_relative_files(copy_secrets()) == expected

        before = copy_secrets().content_hash(client=None)
        (tree / "!secrets" / "other.txt").write_text("excluded change\n")
        assert copy_secrets().content_hash(client=None) == before
        (tree / "!secrets" / "key.txt").write_text("included change\n")
        assert copy_secrets().content_hash(client=None) != before

    def test_subdir_rebase_ships_the_same_files_through_copy_and_staging(
        self, tmp_path: Path
    ) -> None:
        """``subdir=`` output drives hashing and staging like a whole-tree copy's subset."""
        from containerspec import ImageSpec
        from containerspec._staging import load_dockerignore

        tree = self._write_monorepo(tmp_path / "repo")
        path = self._write(tmp_path, "*\n!web/\nweb/src/*\n!web/src/index.ts\n")
        full_patterns = load_dockerignore(path)
        rebased_patterns = load_dockerignore(path, subdir="web")

        def copy_full() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False).copy(
                str(tree), "/app", ignore=full_patterns
            )

        def copy_web() -> ImageSpec:
            return ImageSpec.from_registry("base", pin_digest=False, context_dir=tree).copy(
                "web", "/app", ignore=rebased_patterns
            )

        whole = staged_relative_files(copy_full())
        expected = {rel.removeprefix("web/") for rel in whole if rel.startswith("web/")}
        assert {"src/index.ts", "main.ts", "keep.log"} <= expected
        assert "src/main.ts" not in expected
        assert staged_relative_files(copy_web()) == expected

        before = copy_web().content_hash(client=None)
        (tree / "web" / "src" / "main.ts").write_text("excluded change\n")
        assert copy_web().content_hash(client=None) == before
        (tree / "web" / "src" / "index.ts").write_text("included change\n")
        assert copy_web().content_hash(client=None) != before


class TestCopyContextDir:
    """``context_dir=`` resolves copy sources against an explicit host root."""

    @staticmethod
    def _write_project(root: Path, *, marker: str = "same") -> Path:
        (root / "web" / "assets").mkdir(parents=True)
        (root / "web" / "index.html").write_text(f"<h1>{marker}</h1>\n")
        (root / "web" / "assets" / "logo.txt").write_text(f"{marker}\n")
        (root / "scripts").mkdir()
        (root / "scripts" / "entrypoint.sh").write_text(f"#!/bin/sh\necho {marker}\n")
        return root

    @staticmethod
    def _spec(root: Path | str, src: str = "web", dest: str = "/app", **kwargs: Any) -> ImageSpec:
        from containerspec import ImageSpec

        return ImageSpec.from_registry("base", pin_digest=False, context_dir=root).copy(
            src, dest, **kwargs
        )

    @staticmethod
    def _staged_index_content(spec: ImageSpec) -> set[str]:
        """Every staged ``index.html`` body, proving which roots staging actually read."""
        from tests.conftest import cleanup_build_context

        context_dir, _dockerfile = spec._prepare_build_context()
        try:
            return {path.read_text() for path in Path(context_dir).rglob("index.html")}
        finally:
            cleanup_build_context(context_dir)

    def test_identical_trees_under_different_roots_render_and_hash_alike(
        self, tmp_path: Path
    ) -> None:
        first = self._write_project(tmp_path / "checkout-1")
        second = self._write_project(tmp_path / "checkout-2")

        spec_first = self._spec(first)
        spec_second = self._spec(str(second))  # a plain str root is accepted too

        assert spec_first.to_dockerfile() == spec_second.to_dockerfile()
        assert "COPY web /app" in spec_first.to_dockerfile()
        assert str(first) not in spec_first.to_dockerfile()
        assert spec_first.content_hash(client=None) == spec_second.content_hash(client=None)
        assert staged_relative_files(spec_first) == staged_relative_files(spec_second)

    def test_per_call_context_dir_overrides_the_spec_default(self, tmp_path: Path) -> None:
        first = self._write_project(tmp_path / "checkout-1", marker="one")
        second = self._write_project(tmp_path / "checkout-2", marker="two")
        direct_second = self._spec(second)

        overridden = self._spec(first, context_dir=Path(second))

        assert overridden.content_hash(client=None) == direct_second.content_hash(client=None)
        assert overridden.content_hash(client=None) != self._spec(first).content_hash(client=None)

    def test_from_stage_inherits_and_overrides_the_context_default(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        first = self._write_project(tmp_path / "checkout-1", marker="one")
        second = self._write_project(tmp_path / "checkout-2", marker="two")
        stage = self._spec(first).with_stage("builder")

        inherited = ImageSpec.from_stage(stage).copy("web", "/app")
        overridden = ImageSpec.from_stage(stage, context_dir=second).copy("web", "/app")

        # The parent stage reads ``first`` either way; only the child layer's root moves.
        assert self._staged_index_content(inherited) == {"<h1>one</h1>\n"}
        assert self._staged_index_content(overridden) == {"<h1>one</h1>\n", "<h1>two</h1>\n"}

    def test_sources_resolve_against_the_root_not_the_process_cwd(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = self._write_project(tmp_path / "repo")
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)

        spec = self._spec(root)

        assert staged_relative_files(spec) == {"index.html", "assets/logo.txt"}

    @pytest.mark.parametrize(
        ("value", "error"),
        [
            pytest.param(b"/tmp/repo", TypeError, id="bytes"),
            pytest.param(42, TypeError, id="non-path"),
            pytest.param("", ValueError, id="empty"),
            pytest.param("   ", ValueError, id="whitespace"),
            pytest.param("/tmp/re\x00po", ValueError, id="nul"),
        ],
    )
    def test_invalid_context_dir_values_are_rejected_at_construction(
        self, value: object, error: type[Exception]
    ) -> None:
        from containerspec import ImageSpec

        with pytest.raises(error, match="context_dir"):
            ImageSpec.from_registry(
                "base",
                pin_digest=False,
                context_dir=value,  # type: ignore[arg-type]  # runtime boundary
            )

    def test_rejects_absolute_and_parent_sources_when_a_root_is_set(self, tmp_path: Path) -> None:
        root = self._write_project(tmp_path / "repo")

        with pytest.raises(ValueError, match="must be relative"):
            self._spec(root, "/etc/passwd", "/app/passwd")
        with pytest.raises(ValueError, match=re.escape("'..' segment")):
            self._spec(root, "../secrets", "/app/secrets")

        # A name containing dots is not a parent segment.
        dotted = self._spec(root, "web/..notes.txt", "/app/notes.txt", content_hash="sha256:x")
        assert "COPY web/..notes.txt /app/notes.txt" in dotted.to_dockerfile()

    def test_explicit_content_hash_stays_disk_free_with_a_context_root(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = tmp_path / "not-checked-out"

        def fail_filesystem_access(*args: object, **kwargs: object) -> None:
            raise AssertionError("explicit content_hash= must not access the filesystem")

        monkeypatch.setattr(os, "stat", fail_filesystem_access)
        monkeypatch.setattr(os, "lstat", fail_filesystem_access)

        spec = self._spec(missing, "artifact.whl", "/app/artifact.whl", content_hash="sha256:abc")

        assert "COPY artifact.whl /app/artifact.whl" in spec.to_dockerfile()
        assert len(spec.content_hash(client=None)) == 64

    def test_missing_source_under_the_root_names_the_source(self, tmp_path: Path) -> None:
        root = self._write_project(tmp_path / "repo")

        with pytest.raises(FileNotFoundError, match=re.escape("web/missing.py")):
            self._spec(root, "web/missing.py", "/app/missing.py")

    def test_symlinked_source_is_rejected(self, tmp_path: Path) -> None:
        root = self._write_project(tmp_path / "repo")
        (root / "web" / "linked.py").symlink_to(root / "web" / "index.html")

        with pytest.raises(ValueError, match="is a symlink"):
            self._spec(root, "web/linked.py", "/app/linked.py")

    def test_intermediate_symlink_escaping_the_root_is_rejected(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "secret.txt").write_text("host secret\n")
        root = self._write_project(tmp_path / "repo")
        (root / "linked").symlink_to(outside, target_is_directory=True)

        with pytest.raises(ValueError, match="outside copy\\(\\) context_dir"):
            self._spec(root, "linked/secret.txt", "/app/secret.txt")

    def test_intermediate_symlink_escape_is_rejected_even_when_the_leaf_is_missing(
        self, tmp_path: Path
    ) -> None:
        root = self._write_project(tmp_path / "repo")
        outside = tmp_path / "outside"
        outside.mkdir()
        (root / "linked").symlink_to(outside, target_is_directory=True)

        with pytest.raises(ValueError, match="outside copy\\(\\) context_dir"):
            self._spec(root, "linked/missing.txt", "/app/missing.txt")

    def test_symlink_assisted_escape_and_reenter_under_the_root_is_rejected(
        self, tmp_path: Path
    ) -> None:
        """A context-relative tree rejects links that walk above it and come back by name."""
        from containerspec import SpecValidationError

        root = self._write_project(tmp_path / "repo")
        (root / "web" / "a").symlink_to(".")
        (root / "web" / "link.txt").symlink_to("a/../web/index.html")

        with pytest.raises(SpecValidationError, match="walks above the copied directory"):
            self._spec(root, "web", "/app")

    def test_symlinked_context_root_is_resolved_for_a_dot_source(self, tmp_path: Path) -> None:
        root = self._write_project(tmp_path / "real")
        link = tmp_path / "linked-checkout"
        link.symlink_to(root, target_is_directory=True)

        spec = self._spec(link, ".", "/app")

        assert staged_relative_files(spec) == {
            "web/index.html",
            "web/assets/logo.txt",
            "scripts/entrypoint.sh",
        }
        assert spec.content_hash(client=None) == self._spec(root, ".", "/app").content_hash(
            client=None
        )

    def test_missing_or_non_directory_root_fails_clearly(self, tmp_path: Path) -> None:
        root_file = tmp_path / "not-a-repo"
        root_file.write_text("file, not a directory\n")

        with pytest.raises(ValueError, match="not accessible"):
            self._spec(tmp_path / "absent", "web", "/app")
        with pytest.raises(ValueError, match="not a directory"):
            self._spec(root_file, "web", "/app")

    def test_ignore_patterns_apply_inside_the_context_root(self, tmp_path: Path) -> None:
        root = self._write_project(tmp_path / "repo")
        (root / "web" / "notes.tmp").write_text("noise\n")

        spec = self._spec(root, ignore=["*.tmp"])

        assert staged_relative_files(spec) == {"index.html", "assets/logo.txt"}


_HOST_BIND_METHODS = ("run_commands", "run_script", "uv_sync", "pnpm_install_lockfile")


def _attach_host_bind(method: str, spec: ImageSpec, mount: BindMount) -> ImageSpec:
    """Attach one host bind through the fluent method that owns the mount slot."""
    if method == "run_commands":
        return spec.run_commands("true", mounts=[mount])
    if method == "run_script":
        return spec.run_script("true", mounts=[mount])
    if method == "uv_sync":
        return spec.uv_sync(mounts=[mount])
    if method == "pnpm_install_lockfile":
        return spec.pnpm_install_lockfile(mounts=[mount])
    raise AssertionError(f"unknown mount method {method!r}")


def _only_copy(spec: ImageSpec) -> Copy:
    """Return the single copy layer a one-copy spec carries."""
    layer = spec.layers[0]
    assert isinstance(layer, Copy)
    return layer


def _disk_free_spec(**kwargs: Any) -> ImageSpec:
    """Build a disk-free spec on a minimal base, with no registry lookup needed."""
    from containerspec import ImageSpec

    return ImageSpec.from_registry("base", pin_digest=False, hash_copies=False, **kwargs)


def _record_stat_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """Record every ``os.stat``/``os.lstat`` path requested during the test body."""
    calls: list[object] = []
    real_stat = os.stat
    real_lstat = os.lstat

    def recording(original: Any) -> Any:
        def recorded(path: object, *args: object, **kwargs: object) -> object:
            calls.append(path)
            return original(path, *args, **kwargs)

        return recorded

    monkeypatch.setattr(os, "stat", recording(real_stat))
    monkeypatch.setattr(os, "lstat", recording(real_lstat))
    return calls


class TestHashCopiesConstructionPolicy:
    """``hash_copies=False`` skips construction-time host hashing at the spec boundary."""

    def test_no_host_filesystem_access_across_construction_render_hash_and_tag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _record_stat_calls(monkeypatch)

        spec = (
            _disk_free_spec(context_dir="/not-checked-out")
            .copy("packages/*/pyproject.toml", "/app/", parents=True)
            .copy("web", "/app/web", ignore=("*.pyc", "node_modules/"))
            .copy("./artifact.tar", "/app/artifact.tar")
        )
        dockerfile = spec.to_dockerfile()
        content_hash = spec.content_hash(client=None)
        tag = spec.tag("app", client=None)

        assert calls == []
        assert "COPY --parents packages/*/pyproject.toml /app/" in dockerfile
        assert "COPY web /app/web" in dockerfile
        assert len(content_hash) == 64
        assert tag.startswith("app:sha-")

    def test_disk_free_copy_still_validates_the_layer_before_returning(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec import SpecValidationError

        calls = _record_stat_calls(monkeypatch)

        with pytest.raises(SpecValidationError, match="requires a directory destination"):
            _disk_free_spec().copy(("first.py", "second.py"), "/app/not-a-directory")

        assert calls == []

    @pytest.mark.parametrize("method", _HOST_BIND_METHODS)
    def test_a_host_bind_records_an_empty_hash_without_reading_the_source(
        self, method: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls = _record_stat_calls(monkeypatch)

        prepared = _attach_host_bind(
            method, _disk_free_spec(), BindMount("/app/data", source="not-checked-out/data")
        )
        recorded = layer_mounts(prepared.layers[-1])[0]
        dockerfile = prepared.to_dockerfile()
        content_hash = prepared.content_hash(client=None)
        tag = prepared.tag("app", client=None)

        assert calls == []
        assert isinstance(recorded, BindMount)
        assert recorded.content_hash == ""
        assert recorded.auto_hashed is False
        assert "--mount=type=bind" in dockerfile
        assert len(content_hash) == 64
        assert tag.startswith("app:sha-")

    @pytest.mark.parametrize("method", _HOST_BIND_METHODS)
    def test_a_host_bind_still_names_both_escape_hatches_without_the_policy(
        self, method: str
    ) -> None:
        from containerspec import ImageSpec

        with pytest.raises(FileNotFoundError, match="hash_copies=False") as exc_info:
            _attach_host_bind(
                method,
                ImageSpec.from_registry("base", pin_digest=False),
                BindMount("/app/data", source="missing-host-data"),
            )

        assert "content_hash=" in str(exc_info.value)

    def test_stage_and_image_binds_gain_no_host_hash_under_either_policy(self) -> None:
        from containerspec import ImageSpec

        stage = ImageSpec.from_registry("alpine:3.20", pin_digest=False).with_stage("assets")
        mounts = (
            BindMount("/srv", from_stage=stage),
            BindMount("/tools", from_image="acme/tools:1"),
        )

        for spec in (_disk_free_spec(), ImageSpec.from_registry("base", pin_digest=False)):
            prepared = spec.run_commands("true", mounts=mounts)

            assert layer_mounts(prepared.layers[-1]) == mounts

    def test_a_directly_constructed_unhashed_host_bind_still_fails_closed(self) -> None:
        from containerspec import ImageSpec, SpecValidationError
        from containerspec.layers import RunCommands

        spec = ImageSpec(
            base="base",
            layers=(
                RunCommands(commands=("true",), mounts=(BindMount("/app/data", source="data"),)),
            ),
            hash_copies=False,
        )

        for call in (
            spec.to_dockerfile,
            lambda: spec.content_hash(client=None),
            spec._prepare_build_context,
        ):
            with pytest.raises(SpecValidationError, match="no recorded content hash"):
                call()

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(0, id="zero"),
            pytest.param(1, id="one"),
            pytest.param("false", id="string"),
            pytest.param(None, id="none"),
        ],
    )
    def test_hash_copies_must_be_a_bool_at_every_entry_point(self, value: object) -> None:
        from containerspec import ImageSpec, SpecValidationError

        stage = ImageSpec.from_registry("base", pin_digest=False).with_stage("builder")

        with pytest.raises(SpecValidationError, match="hash_copies must be a bool"):
            ImageSpec.from_registry("base", pin_digest=False, hash_copies=value)  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(SpecValidationError, match="hash_copies must be a bool"):
            ImageSpec(base="base", hash_copies=value)  # type: ignore[arg-type]  # runtime type boundary
        if value is not None:
            with pytest.raises(SpecValidationError, match="hash_copies must be a bool"):
                ImageSpec.from_stage(stage, hash_copies=value)  # type: ignore[arg-type]  # runtime type boundary

    def test_an_explicit_content_hash_wins_over_the_policy(self, tmp_path: Path) -> None:
        source = tmp_path / "artifact.tar"
        source.write_bytes(b"artifact")
        spec = _disk_free_spec().copy(str(source), "/app/artifact.tar", content_hash="sha256:abc")

        layer = _only_copy(spec)
        assert layer.content_hash == "sha256:abc"
        assert layer.auto_hashed is False

    @pytest.mark.parametrize("method", _HOST_BIND_METHODS)
    def test_an_explicit_host_bind_hash_wins_over_the_policy(self, method: str) -> None:
        mount = BindMount("/app/data", source="not-checked-out/data", content_hash="sha256:abc")

        prepared = _attach_host_bind(method, _disk_free_spec(), mount)

        assert layer_mounts(prepared.layers[-1])[0] == mount

    @pytest.mark.parametrize("method", _HOST_BIND_METHODS)
    def test_a_disk_free_host_bind_matches_the_manual_empty_hash(self, method: str) -> None:
        from containerspec import ImageSpec

        source = "not-checked-out/data"
        disk_free = _attach_host_bind(
            method,
            _disk_free_spec(),
            BindMount("/app/data", source=source, ignore=("*.pyc",)),
        )
        manual = _attach_host_bind(
            method,
            ImageSpec.from_registry("base", pin_digest=False),
            BindMount("/app/data", source=source, content_hash="", ignore=("*.pyc",)),
        )

        assert disk_free == manual
        assert disk_free.layers == manual.layers
        assert disk_free._canonical_payload(client=None) == manual._canonical_payload(client=None)
        assert disk_free._canonical_json(client=None) == manual._canonical_json(client=None)
        assert disk_free.to_dockerfile() == manual.to_dockerfile()
        assert disk_free.content_hash(client=None) == manual.content_hash(client=None)
        assert disk_free.tag("app", client=None) == manual.tag("app", client=None)

    def test_an_existing_local_copy_is_not_hashed_while_the_default_policy_still_hashes(
        self, tmp_path: Path
    ) -> None:
        from containerspec import ImageSpec

        source = tmp_path / "app.py"
        source.write_text("print('hi')\n")

        disk_free = _disk_free_spec().copy(str(source), "/app/app.py")
        hashed = ImageSpec.from_registry("base", pin_digest=False).copy(str(source), "/app/app.py")

        assert _only_copy(disk_free).content_hash == ""
        assert _only_copy(disk_free).auto_hashed is False
        assert len(_only_copy(hashed).content_hash) == 64
        assert _only_copy(hashed).auto_hashed is True

    def test_the_policy_is_canonically_invisible(self) -> None:
        from containerspec import ImageSpec

        disk_free = _disk_free_spec().copy("./app", "/app")
        manual = ImageSpec.from_registry("base", pin_digest=False).copy(
            "./app", "/app", content_hash=""
        )

        assert disk_free == manual
        assert disk_free.layers == manual.layers
        assert disk_free._canonical_payload(client=None) == manual._canonical_payload(client=None)
        assert disk_free._canonical_json(client=None) == manual._canonical_json(client=None)
        assert disk_free.to_dockerfile() == manual.to_dockerfile()
        assert disk_free.content_hash(client=None) == manual.content_hash(client=None)
        assert disk_free.tag("app", client=None) == manual.tag("app", client=None)
        assert "hash_copies" not in disk_free._canonical_payload(client=None)

    def test_the_default_policy_changes_identity_of_the_same_copy(self, tmp_path: Path) -> None:
        from containerspec import ImageSpec

        source = tmp_path / "app.py"
        source.write_text("print('hi')\n")

        disk_free = _disk_free_spec().copy(str(source), "/app/app.py")
        hashed = ImageSpec.from_registry("base", pin_digest=False).copy(str(source), "/app/app.py")

        assert disk_free != hashed
        assert disk_free.content_hash(client=None) != hashed.content_hash(client=None)
