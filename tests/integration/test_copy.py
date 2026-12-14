"""Real Docker builds for staged copies, dockerignore, and mount types."""

from __future__ import annotations

import io
import os
import subprocess
import tarfile
import uuid
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest

from tests.integration.helpers import (
    _CACHE_MARKER_COMMAND,
    _buildx_build_rendered_dockerfile,
    _default_buildkit_backend,
    _docker_image_exists,
    _docker_run,
    _e2e_syntax_for_backend,
    _make_backend,
    _pin_e2e_image,
    _pin_e2e_syntax,
    _unlink_if_present,
)

if TYPE_CHECKING:
    from containerspec import DockerfileSpec, ImageSpec

pytestmark = [pytest.mark.e2e, pytest.mark.usefixtures("_require_docker")]


def _assert_image_files(tag: str, expected: Mapping[str, str]) -> None:
    """Every expected file holds its exact bytes at its image path."""
    for path, content in expected.items():
        result = _docker_run(tag, "cat", path, timeout=30)
        assert result.returncode == 0, f"{path}: {result.stderr.decode(errors='replace')}"
        assert result.stdout.decode() == content, path


def _assert_image_paths_absent(tag: str, paths: list[str]) -> None:
    """None of the image paths exist, proving a source was not copied."""
    script = (
        'for path in "$@"; do if [ -e "$path" ]; then echo "unexpected $path" >&2; exit 1; fi; done'
    )
    result = _docker_run(tag, "sh", "-c", script, "sh", *paths, timeout=30)
    assert result.returncode == 0, result.stderr.decode(errors="replace")


class TestCopyParentsBuildkitSemantics:
    """Real Docker BuildKit builds for ``Copy(parents=True)``.

    The syntax frontend is pinned to ``docker/dockerfile:1.20``, the first
    stable frontend for ``COPY --parents``. Assertions inspect the files inside
    the built image, or a rejection raised before any image is built, never the
    rendered Dockerfile.
    """

    # Same-basename manifests, a nested directory tree, and a filename Docker's
    # glob parser would treat as a character class. Workspace paths double as
    # image paths under ``/app/``, so the expected contents stay one mapping.
    _MONOREPO_FILES: ClassVar[Mapping[str, str]] = {
        "packages/a/pyproject.toml": "[project]\nname = 'a'\n",
        "packages/b/pyproject.toml": "[project]\nname = 'b'\n",
        "src/main.py": "print('hello from main')\n",
        "src/lib/util.py": "VALUE = 'util'\n",
        "[draft].txt": "draft notes\n",
    }
    _IMAGE_FILES: ClassVar[Mapping[str, str]] = {
        f"/app/{path}": content for path, content in _MONOREPO_FILES.items()
    }
    # A sibling inside a matched package, so a glob source can prove it selects
    # the file it matched rather than the directory that contains it.
    _SIBLING_DECOY: ClassVar[str] = "packages/a/workspace.py"

    @classmethod
    def _write_monorepo_workspace(cls, root: Path) -> None:
        for path, content in cls._MONOREPO_FILES.items():
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        (root / cls._SIBLING_DECOY).write_text("x = 1\n", encoding="utf-8")

    @staticmethod
    def _monorepo_spec(base: ImageSpec) -> ImageSpec:
        return (
            base.copy(
                ["packages/a/pyproject.toml", "packages/b/pyproject.toml"],
                "/app/",
                parents=True,
            )
            .copy("src", "/app/", parents=True)
            .copy("[draft].txt", "/app/", parents=True)
            .entrypoint([])
        )

    @classmethod
    def _assert_preserved_image_contents(cls, tag: str) -> None:
        """Every copied source sits at its preserved relative path, bytes intact."""
        _assert_image_files(tag, cls._IMAGE_FILES)
        assert cls._synthetic_prefix_leaks(tag) == [], "the staging prefix reached the image"

    @staticmethod
    def _synthetic_prefix_leaks(tag: str) -> list[str]:
        """Paths under ``/app`` that still carry a staging ``ctx_`` prefix."""
        found = _docker_run(tag, "find", "/app", "-name", "ctx_*", timeout=30)
        assert found.returncode == 0, found.stderr.decode(errors="replace")
        return found.stdout.decode().split()

    @staticmethod
    def _image_tree(tag: str) -> dict[str, tuple[str, int, bytes]]:
        """Every entry under ``/app`` keyed by path, with kind, mode, and file bytes."""
        archived = _docker_run(tag, "tar", "-C", "/app", "-cf", "-", ".", timeout=60)
        assert archived.returncode == 0, archived.stderr.decode(errors="replace")
        entries: dict[str, tuple[str, int, bytes]] = {}
        with tarfile.open(fileobj=io.BytesIO(archived.stdout), mode="r:") as tree:
            for member in tree.getmembers():
                if member.name in (".", "./"):
                    continue
                payload = b""
                if member.isfile():
                    extracted = tree.extractfile(member)
                    assert extracted is not None, member.name
                    with extracted:
                        payload = extracted.read()
                entries[member.name] = (
                    "dir" if member.isdir() else "file",
                    member.mode,
                    payload,
                )
        return entries

    @pytest.mark.asyncio
    async def test_copy_parents_directory_modes_match_a_raw_buildx_build(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        (repo / "packages" / "a").mkdir(parents=True)
        (repo / "packages").chmod(0o701)
        (repo / "packages" / "a").chmod(0o700)
        (repo / "packages" / "a" / "pyproject.toml").write_text("name = 'a'\n")
        syntax = _pin_e2e_image("docker/dockerfile:1.20")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("packages/a/", "/app/", parents=True)
            .entrypoint([])
        )

        staged = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-staged-modes"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        raw_tag = docker_tag_factory("containerspec-test-copy-parents-raw-modes")
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(spec.to_dockerfile(syntax=syntax))
        raw = _buildx_build_rendered_dockerfile(context=repo, dockerfile=dockerfile, tag=raw_tag)
        assert raw.returncode == 0, raw.stderr.decode(errors="replace")

        for path in ("/app/packages", "/app/packages/a"):
            staged_mode = _docker_run(staged.tag, "stat", "-c", "%a", path)
            raw_mode = _docker_run(raw_tag, "stat", "-c", "%a", path)
            assert staged_mode.returncode == 0, staged_mode.stderr.decode(errors="replace")
            assert raw_mode.returncode == 0, raw_mode.stderr.decode(errors="replace")
            assert staged_mode.stdout == raw_mode.stdout, path

    @pytest.mark.asyncio
    async def test_copy_parents_glob_source_builds_matched_manifests_at_their_paths(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("packages/*/pyproject.toml", "/app/", parents=True)
            .entrypoint([])
        )

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-glob"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        _assert_image_files(
            built.tag,
            {
                "/app/packages/a/pyproject.toml": self._MONOREPO_FILES["packages/a/pyproject.toml"],
                "/app/packages/b/pyproject.toml": self._MONOREPO_FILES["packages/b/pyproject.toml"],
            },
        )
        # The glob selects the two manifests only, so nothing else in the tree lands.
        _assert_image_paths_absent(
            built.tag, ["/app/src", "/app/[draft].txt", f"/app/{self._SIBLING_DECOY}"]
        )

    @pytest.mark.asyncio
    async def test_copy_parents_glob_synthetic_fallback_build_keeps_preserved_paths(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        # No context root: expansion resolves against the working directory and
        # every matched manifest stages under a synthetic ctx_<sha256> prefix that
        # BuildKit strips at the /./ pivot.
        monkeypatch.chdir(repo)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy("packages/*/pyproject.toml", "/app/", parents=True)
            .entrypoint([])
        )

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-glob-fallback"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        _assert_image_files(
            built.tag,
            {
                "/app/packages/a/pyproject.toml": self._MONOREPO_FILES["packages/a/pyproject.toml"],
                "/app/packages/b/pyproject.toml": self._MONOREPO_FILES["packages/b/pyproject.toml"],
            },
        )
        assert self._synthetic_prefix_leaks(built.tag) == [], "the staging prefix reached the image"
        _assert_image_paths_absent(built.tag, [f"/app/{self._SIBLING_DECOY}"])

    @pytest.mark.asyncio
    async def test_copy_parents_recursive_glob_builds_nested_files_at_their_paths(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        workspace: Mapping[str, str] = {
            "src/config.toml": "level = 'root'\n",
            "src/lib/settings.toml": "level = 'lib'\n",
            "src/lib/nested/deep.toml": "level = 'deep'\n",
            "src/lib/notes.md": "not a manifest\n",
        }
        for path, content in workspace.items():
            destination = repo / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("src/**/*.toml", "/app/", parents=True)
            .entrypoint([])
        )

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-recursive-glob"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        _assert_image_files(
            built.tag,
            {
                f"/app/{path}": content
                for path, content in workspace.items()
                if path.endswith(".toml")
            },
        )
        # The recursive glob selects manifests at every depth and nothing else.
        _assert_image_paths_absent(built.tag, ["/app/src/lib/notes.md"])

    @pytest.mark.asyncio
    async def test_copy_parents_repo_relative_build_preserves_monorepo_paths(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        spec = self._monorepo_spec(
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
        )

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-repo-relative"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        self._assert_preserved_image_contents(built.tag)

    @pytest.mark.asyncio
    async def test_copy_parents_synthetic_fallback_build_strips_the_pivot_prefix(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        # No context root: every source stages under a synthetic ctx_<sha256>
        # prefix, and BuildKit strips it at the /./ pivot so the image keeps
        # only the preserved relative paths.
        monkeypatch.chdir(repo)
        spec = self._monorepo_spec(ImageSpec.from_registry(_pin_e2e_image("alpine:3.20")))

        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-fallback"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_image("docker/dockerfile:1.20"),
        )

        self._assert_preserved_image_contents(built.tag)

    @pytest.mark.asyncio
    async def test_copy_parents_glob_build_matches_a_raw_buildx_build(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        syntax = _pin_e2e_image("docker/dockerfile:1.20")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("packages/*/pyproject.toml", "/app/", parents=True)
            .entrypoint([])
        )

        staged = await spec.build(
            docker_tag_factory("containerspec-test-copy-parents-glob-staged"),
            backend=_default_buildkit_backend(),
            syntax=syntax,
        )
        raw_tag = docker_tag_factory("containerspec-test-copy-parents-glob-raw")
        dockerfile = tmp_path / "Dockerfile"
        dockerfile.write_text(spec.to_dockerfile(syntax=syntax))
        raw = _buildx_build_rendered_dockerfile(context=repo, dockerfile=dockerfile, tag=raw_tag)
        assert raw.returncode == 0, raw.stderr.decode(errors="replace")

        # Paths, kinds, directory modes, and file bytes must agree: an expanded
        # glob has to render and stage exactly like the literals it matched.
        assert self._image_tree(staged.tag) == self._image_tree(raw_tag)

    @pytest.mark.asyncio
    async def test_copy_parents_glob_match_set_drift_is_rejected_before_the_build(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .copy("packages/*/pyproject.toml", "/app/", parents=True)
            .entrypoint([])
        )
        added = repo / "packages" / "c" / "pyproject.toml"
        added.parent.mkdir()
        added.write_text("[project]\nname = 'c'\n", encoding="utf-8")
        repository = docker_tag_factory("containerspec-test-copy-parents-glob-drift")
        backend = _default_buildkit_backend()
        syntax = _pin_e2e_image("docker/dockerfile:1.20")
        expected_tag = spec.tag(repository, client=None, syntax=syntax)

        async def reject_docker_cli(*args: object, **kwargs: object) -> None:
            pytest.fail("a drifted glob match set reached the Docker CLI")

        monkeypatch.setattr("containerspec.backends.run_command", reject_docker_cli)
        with pytest.raises(ValueError, match="changed after spec construction") as exc_info:
            await spec.build(repository, backend=backend, syntax=syntax)

        message = str(exc_info.value)
        assert "packages/*/pyproject.toml" in message
        assert "expected 2 matched path(s)" in message
        assert "got 3" in message
        assert "packages/c/pyproject.toml" in message
        assert not _docker_image_exists(expected_tag), (
            "a drifted glob match set still produced an image"
        )

    @pytest.mark.asyncio
    async def test_copy_parents_manifest_layer_cache_survives_a_source_only_edit(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        repo = tmp_path / "repo"
        self._write_monorepo_workspace(repo)
        # BuildKit's cache outlives this test. Unique manifest bytes prevent
        # earlier runs from supplying the markers this cache check compares.
        cache_namespace = uuid.uuid4().hex
        (repo / "packages" / "b" / "pyproject.toml").write_text(
            f"[project]\nname = 'b-{cache_namespace}'\n", encoding="utf-8"
        )
        (repo / "app").mkdir()
        (repo / "app" / "main.py").write_text("print('v1')\n", encoding="utf-8")
        base = _pin_e2e_image("alpine:3.20")
        syntax = _pin_e2e_image("docker/dockerfile:1.20")

        def build_spec() -> ImageSpec:
            return (
                ImageSpec.from_registry(base, context_dir=repo)
                .copy(
                    ["packages/a/pyproject.toml", "packages/b/pyproject.toml"],
                    "/app/",
                    parents=True,
                )
                .run_commands(_CACHE_MARKER_COMMAND)
                .copy("app/main.py", "/app/bin/main.py")
                .entrypoint([])
            )

        def read_marker(tag: str) -> str:
            result = _docker_run(tag, "cat", "/etc/cache-marker", timeout=30)
            assert result.returncode == 0, result.stderr.decode(errors="replace")
            marker = result.stdout.strip()
            assert len(marker) == 32, marker
            return marker.decode()

        backend = _default_buildkit_backend()
        cold = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-cold"),
            backend=backend,
            syntax=syntax,
        )

        # A source-only edit sits below the marker layer, so an equal marker
        # proves the COPY --parents manifest layer and the install marker were
        # both replayed from cache.
        (repo / "app" / "main.py").write_text("print('v2')\n", encoding="utf-8")
        warm = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-warm"),
            backend=backend,
            syntax=syntax,
        )
        assert read_marker(warm.tag) == read_marker(cold.tag), (
            "a source-only edit invalidated the COPY --parents manifest layer"
        )

        # Editing one workspace manifest must invalidate that layer and rerun
        # the marker.
        (repo / "packages" / "a" / "pyproject.toml").write_text(
            "[project]\nname = 'a-edited'\n", encoding="utf-8"
        )
        rebuilt = await build_spec().build(
            docker_tag_factory("containerspec-test-copy-parents-cache-rebuilt"),
            backend=backend,
            syntax=syntax,
        )
        assert read_marker(rebuilt.tag) != read_marker(cold.tag), (
            "editing a copied manifest did not invalidate the COPY --parents layer"
        )


class TestGlobalArgsExpandedCopiesAndComments:
    """Real BuildKit build of one composed file: global ARGs, expanded copies, and comments.

    A ``DockerfileSpec`` whose runtime stage combines a file-global ``ARG``
    prelude, bare in-stage ``arg()`` declarations, ``copy_from_stage(...,
    expand=True)`` from a build stage, and ``copy_from_image(..., expand=True)``
    from the pinned base image, with stage and instruction comments rendered
    under ``comments=False``. The build runs through ``docker buildx build
    --build-arg`` exactly as an external caller would drive it, and every
    assertion inspects the built image or the public content hash.
    """

    # One variant per app so the ``--build-arg APP=app2`` override is only
    # proven when the selected file carries app2's exact bytes.
    _WORKSPACE: ClassVar[Mapping[str, str]] = {
        "apps/app1/hello.txt": "hello from app1\n",
        "apps/app2/hello.txt": "hello from app2\n",
    }

    @classmethod
    def _write_workspace(cls, repo: Path) -> None:
        for path, content in cls._WORKSPACE.items():
            destination = repo / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(content, encoding="utf-8")

    @staticmethod
    def _compose(
        base: str,
        repo: Path,
        *,
        builder_stage_comment: str | None = None,
        runtime_stage_comment: str | None = None,
        instruction_comment: str | None = None,
    ) -> DockerfileSpec:
        """Compose the multi-stage file, attaching presentation comments when given.

        The relative copy sources are statted against ``repo`` at construction,
        which is what content hashing requires.
        """
        from containerspec import Arg, DockerfileSpec, ImageSpec

        builder = (
            ImageSpec.from_registry(base, context_dir=repo, comment=builder_stage_comment)
            .copy("apps/app1", "/out/apps/app1")
            .copy("apps/app2", "/out/apps/app2")
            .with_stage("builder")
        )
        # Bare in-stage declarations bring the global ARGs into stage scope;
        # Docker resets ARG scope at every FROM, so they are never injected.
        # The runtime starts from the pinned base, not from the builder stage,
        # so the builder's staging tree stays behind in the builder.
        runtime = (
            ImageSpec.from_registry(base, comment=runtime_stage_comment).arg("APP").arg("ASSET")
        )
        if instruction_comment is not None:
            runtime = runtime.comment(instruction_comment)
        return DockerfileSpec.from_stages(
            runtime.copy_from_stage(builder, "/out/apps/$APP/hello.txt", "/srv/", expand=True)
            .copy_from_image(base, "/etc/$ASSET", "/etc/external/", expand=True)
            .entrypoint([])
            .with_stage("runtime"),
            global_args=[Arg("APP", "app1"), Arg("ASSET", "os-release")],
        )

    def test_expanded_copies_build_the_selected_files_under_real_buildkit(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        builder_comment = "Both variants are staged here; only one reaches the runtime."
        runtime_comment = "The runtime image copies the variant the build argument selects."
        instruction_comment = "The build argument selects which variant is copied."
        base = _pin_e2e_image("alpine:3.20")
        syntax = _pin_e2e_syntax()
        repo = tmp_path / "repo"
        self._write_workspace(repo)
        df = self._compose(
            base,
            repo,
            builder_stage_comment=builder_comment,
            runtime_stage_comment=runtime_comment,
            instruction_comment=instruction_comment,
        )

        rendered = df.to_dockerfile(comments=False, syntax=syntax)
        # Human rationale survives; only the generated method annotations go.
        prelude = rendered[: rendered.index("\nFROM ")]
        assert prelude.index("ARG APP=app1") < prelude.index("ARG ASSET=os-release")
        assert f"# {builder_comment}" in rendered
        assert f"# {runtime_comment}" in rendered
        assert f"# {instruction_comment}" in rendered
        assert "# copy_from_stage(" not in rendered
        assert "# copy_from_image(" not in rendered
        assert "# copy(" not in rendered
        assert "# arg(" not in rendered
        assert "# entrypoint(" not in rendered

        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(rendered, encoding="utf-8")
        tag = docker_tag_factory("containerspec-test-composed-args-expand")
        result = _buildx_build_rendered_dockerfile(
            context=repo,
            dockerfile=dockerfile_path,
            tag=tag,
            build_args={"APP": "app2"},
        )
        assert result.returncode == 0, result.stderr.decode(errors="replace")

        # The stage copy resolved $APP to the overridden value: exact app2 bytes.
        selected = _docker_run(tag, "cat", "/srv/hello.txt", timeout=30)
        assert selected.returncode == 0, selected.stderr.decode(errors="replace")
        assert selected.stdout.decode() == self._WORKSPACE["apps/app2/hello.txt"]

        # The image copy resolved the second global ARG to its default value.
        expected_asset = _docker_run(base, "cat", "/etc/os-release", timeout=30)
        assert expected_asset.returncode == 0, expected_asset.stderr.decode(errors="replace")
        copied_asset = _docker_run(tag, "cat", "/etc/external/os-release", timeout=30)
        assert copied_asset.returncode == 0, copied_asset.stderr.decode(errors="replace")
        assert copied_asset.stdout == expected_asset.stdout

        # The unselected variant never landed and the builder's staging tree
        # stayed in the builder stage. An unset ASSET would have expanded to
        # /etc and copied all of it into /etc/external/.
        _assert_image_paths_absent(tag, ["/out", "/etc/external/alpine-release"])

    def test_stage_and_instruction_comments_leave_the_composed_hash_unchanged(
        self, tmp_path: Path
    ) -> None:
        base = _pin_e2e_image("alpine:3.20")
        syntax = _pin_e2e_syntax()
        repo = tmp_path / "repo"
        self._write_workspace(repo)

        def composed(**comments: str) -> DockerfileSpec:
            return self._compose(base, repo, **comments)

        commented = (
            composed(
                builder_stage_comment="Builder rationale.",
                runtime_stage_comment="Runtime rationale.",
                instruction_comment="Copy rationale.",
            )
            .stage("runtime")
            .spec
        )
        edited = (
            composed(
                builder_stage_comment="Edited builder rationale.",
                runtime_stage_comment="Edited runtime rationale.",
                instruction_comment="Edited copy rationale.",
            )
            .stage("runtime")
            .spec
        )
        plain = composed().stage("runtime").spec

        assert commented.content_hash(syntax=syntax) == plain.content_hash(syntax=syntax)
        assert edited.content_hash(syntax=syntax) == plain.content_hash(syntax=syntax)


class TestBuildkitCopyChmodAndMounts:
    """Real BuildKit builds for ``COPY --chmod``, cache mounts, bind mounts, and secret mounts.

    Secrets have no ``build(secrets=...)`` forwarding by design: a ``SecretMount``
    is rendered into the Dockerfile and the caller passes the secret to the
    builder on the command line, which is what these tests exercise.
    """

    @pytest.mark.asyncio
    async def test_copy_chmod_sets_the_mode_and_keeps_the_file_executable(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec

        source = tmp_path / "run.sh"
        source.write_text("#!/bin/sh\necho chmod-ok\n")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(str(source), "/usr/local/bin/run.sh", chmod="755")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-copy-chmod"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        mode = _docker_run(built.tag, "stat", "-c", "%a", "/usr/local/bin/run.sh", timeout=30)
        assert mode.returncode == 0, mode.stderr.decode()
        assert mode.stdout.decode().strip() == "755"

        executed = _docker_run(built.tag, "/usr/local/bin/run.sh", timeout=30)
        assert executed.returncode == 0, executed.stderr.decode()
        assert executed.stdout.decode().strip() == "chmod-ok"

    @pytest.mark.asyncio
    async def test_cache_mount_is_writable_by_the_non_root_build_user(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import CacheMount, ImageSpec

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("python:3.12-slim"))
            .user(uid=1000, gid=1000, name="app")
            .run_commands(
                "echo cached > /var/cache/app/marker",
                "test -s /var/cache/app/marker",
                mounts=[CacheMount("/var/cache/app")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-cache-mount"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        # The RUN succeeded as uid 1000, so the mount was owned by that user; a
        # root-owned mount would have failed the build with EACCES.
        leftover = _docker_run(built.tag, "sh", "-c", "test ! -e /var/cache/app/marker")
        assert leftover.returncode == 0, leftover.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_reads_a_host_context_file_without_baking_it_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        lock = tmp_path / "uv.lock"
        lock.write_text("lock-version = 1\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                "if printf 'unexpected-write\\n' > /app/uv.lock 2>/dev/null; then "
                "echo 'host bind was writable' >&2; exit 1; fi && "
                "grep -q 'lock-version = 1' /app/uv.lock && "
                "printf 'host-bind-ok\\n' > /etc/bind-mount-host.txt",
                mounts=[BindMount("/app/uv.lock", source=str(lock))],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-host"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-host.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "host-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_reads_a_repository_relative_source_without_baking_it_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        repo = tmp_path / "repo"
        repo.mkdir()
        (repo / "uv.lock").write_text("repo-lock-version = 2\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), context_dir=repo)
            .run_commands(
                "grep -q 'repo-lock-version = 2' /app/uv.lock && "
                "printf 'repo-bind-ok\\n' > /etc/bind-mount-repo.txt",
                mounts=[BindMount("/app/uv.lock", source="uv.lock")],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-repo"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-repo.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "repo-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_relative_target_uses_the_active_workdir(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        lock = tmp_path / "uv.lock"
        lock.write_text("relative-target-ok\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .workdir("/app")
            .run_commands(
                "grep -q 'relative-target-ok' uv.lock && "
                "printf 'relative-bind-ok\\n' > /etc/bind-mount-relative.txt",
                mounts=[BindMount("uv.lock", source=str(lock))],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-relative"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-relative.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "relative-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /app/uv.lock", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_from_image_reads_a_file_without_baking_it_into_the_image(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        spec = (
            ImageSpec.from_registry(base)
            .run_commands(
                "grep -q 'Alpine Linux' /image-assets/etc/os-release && "
                "printf 'image-bind-ok\\n' > /etc/bind-mount-image.txt",
                mounts=[
                    BindMount(
                        "/image-assets/etc/os-release",
                        source="/etc/os-release",
                        from_image=base,
                    )
                ],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-image"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-image.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "image-bind-ok"

        baked = _docker_run(
            built.tag, "sh", "-c", "test ! -e /image-assets/etc/os-release", timeout=30
        )
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_bind_mount_from_stage_reads_an_artifact_without_baking_it_into_the_image(
        self, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        base = _pin_e2e_image("alpine:3.20")
        builder = (
            ImageSpec.from_registry(base)
            .run_commands("mkdir -p /srv && printf 'stage-artifact\\n' > /srv/artifact.txt")
            .with_stage("builder")
        )
        runtime = (
            ImageSpec.from_registry(base, stage_name="runtime")
            .run_commands(
                'test "$(cat /srv/artifact.txt)" = stage-artifact && '
                "printf 'stage-bind-ok\\n' > /etc/bind-mount-stage.txt",
                mounts=[
                    BindMount("/srv/artifact.txt", source="/srv/artifact.txt", from_stage=builder)
                ],
            )
            .entrypoint([])
        )
        built = await runtime.build(
            docker_tag_factory("containerspec-test-bind-mount-stage"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-stage.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "stage-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /srv/artifact.txt", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()

    @pytest.mark.asyncio
    async def test_rw_bind_mount_allows_writes_without_baking_the_source_into_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import BindMount, ImageSpec

        scratch = tmp_path / "scratch"
        scratch.mkdir()
        (scratch / "seed.txt").write_text("seed\n", encoding="utf-8")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                "printf 'written-during-run\\n' > /scratch/written.txt && "
                'test "$(cat /scratch/written.txt)" = written-during-run && '
                "printf 'rw-bind-ok\\n' > /etc/bind-mount-rw.txt",
                mounts=[BindMount("/scratch", source=str(scratch), rw=True)],
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-bind-mount-rw"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )

        marker = _docker_run(built.tag, "cat", "/etc/bind-mount-rw.txt", timeout=30)
        assert marker.returncode == 0, marker.stderr.decode()
        assert marker.stdout.decode().strip() == "rw-bind-ok"

        baked = _docker_run(built.tag, "sh", "-c", "test ! -e /scratch", timeout=30)
        assert baked.returncode == 0, baked.stderr.decode()
        assert not (scratch / "written.txt").exists()
        assert (scratch / "seed.txt").read_text(encoding="utf-8") == "seed\n"

    def test_secret_mount_is_available_to_the_run_and_absent_from_the_image(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, SecretMount

        context = tmp_path / "context"
        context.mkdir()
        secret_file = tmp_path / "build_token.txt"
        secret_file.write_text("containerspec-e2e-secret")
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .run_commands(
                'test "$(cat /run/secrets/build_token)" = "containerspec-e2e-secret"',
                mounts=[SecretMount("build_token", required=True)],
            )
            .entrypoint([])
        )
        dockerfile_path = tmp_path / "Dockerfile"
        dockerfile_path.write_text(spec.to_dockerfile(syntax=_pin_e2e_syntax()))
        tag = docker_tag_factory("containerspec-test-secret-mount")
        cmd = ["docker", "buildx", "build"]
        builder = os.environ.get("BUILDX_BUILDER")
        if builder:
            cmd.extend(["--builder", builder])
        cmd.extend(
            [
                "--output",
                "type=docker",
                "--tag",
                tag,
                "--secret",
                f"id=build_token,src={secret_file}",
                "-f",
                str(dockerfile_path),
                str(context),
            ]
        )

        build = subprocess.run(cmd, capture_output=True, timeout=300, check=False)  # noqa: S603
        assert build.returncode == 0, build.stderr.decode(errors="replace")

        leaked = _docker_run(tag, "sh", "-c", "test ! -e /run/secrets/build_token")
        assert leaked.returncode == 0, leaked.stderr.decode()


class TestStagedCopies:
    """Staged copies: literal glob filenames, dockerignore, and multi-source chown."""

    # Live filenames carrying Docker glob metacharacters, each with its own
    # payload so a mis-copied file cannot pass on content alone.
    _LITERAL_GLOB_FILES: ClassVar[Mapping[str, bytes]] = {
        "artifact[1].whl": b"literal-bracket\n",
        "wheel*.whl": b"literal-star\n",
        "package?.whl": b"literal-question-mark\n",
        "weird[*]?.txt": b"literal-mixed\n",
    }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_staged_literal_glob_filename_is_copied_verbatim(
        self,
        tmp_path: Path,
        backend_name: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        """Real files named with glob syntax must arrive under those exact names.

        Staging gives every ``copy()`` source its own ``ctx_<hash>/`` directory,
        so no decoy can sit beside a source inside the build context and a glob
        that over-matches has nothing else to select. The load-bearing
        assertions are therefore that the image holds exactly these literal
        files, under their literal names, with their exact bytes: an
        unresolvable escape fails the BuildKit build outright, while the
        exact-content assertion catches any classic-builder mismatch. Both
        builders accept the emitted spelling.
        """
        from containerspec import BuildError, ImageSpec

        sources = []
        for filename, content in self._LITERAL_GLOB_FILES.items():
            source = tmp_path / filename
            source.write_bytes(content)
            sources.append(str(source))
        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(sources, "/app/")
            .entrypoint([])
        )
        saved_path: str | None = None
        try:
            try:
                built = await spec.build(
                    docker_tag_factory("containerspec-test-literal-glob"),
                    backend=_make_backend(backend_name),
                    syntax=_e2e_syntax_for_backend(backend_name),
                )
            except BuildError as exc:
                saved_path = exc.dockerfile_path
                raise
            tag = built.tag

            listing = _docker_run(tag, "ls", "-A", "/app", timeout=30)
            assert listing.returncode == 0, listing.stderr.decode()
            assert sorted(listing.stdout.decode().splitlines()) == sorted(self._LITERAL_GLOB_FILES)

            for filename, content in self._LITERAL_GLOB_FILES.items():
                result = _docker_run(tag, "cat", f"/app/{filename}", timeout=30)
                assert result.returncode == 0, f"{filename}: {result.stderr.decode()}"
                assert result.stdout == content, filename
        finally:
            _unlink_if_present(saved_path)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("backend_name", ["buildkit", "docker"])
    async def test_staged_multisource_ignore_symlinks_and_chown(
        self,
        tmp_path: Path,
        backend_name: str,
        docker_tag_factory: Callable[[str], str],
    ) -> None:
        from containerspec import ImageSpec

        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "keep.txt").write_text("keep\n")
        pycache_dir = src_dir / "__pycache__"
        pycache_dir.mkdir()
        (pycache_dir / "skip.pyc").write_bytes(b"pyc")
        sub_dir = src_dir / "sub"
        sub_dir.mkdir()
        (sub_dir / "a.py").write_text("a = 1\n")
        deep_dir = sub_dir / "deep"
        deep_dir.mkdir()
        (deep_dir / "b.py").write_text("b = 2\n")
        build_dir = src_dir / "build"
        build_dir.mkdir()
        (build_dir / "artifact.o").write_bytes(b"obj")
        scripts_dir = src_dir / "scripts"
        scripts_dir.mkdir()
        (scripts_dir / "build").write_text("run-build\n")
        (src_dir / "link.txt").symlink_to("keep.txt")

        extra = tmp_path / "extra.txt"
        extra.write_text("extra\n")
        extra2 = tmp_path / "extra2.txt"
        extra2.write_text("extra2\n")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"), distro="alpine")
            .user(uid=1000, gid=1000, name="app")
            .copy(
                str(src_dir),
                "/app",
                chown="1000:1000",
                ignore=("__pycache__", "sub/*.py", "build/"),
            )
            .copy([str(extra), str(extra2)], "/extra/", chown="1000:1000")
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory(f"containerspec-test-staged-copy-{backend_name}"),
            backend=_make_backend(backend_name),
            syntax=_e2e_syntax_for_backend(backend_name),
        )
        check_script = (
            'echo "keep_exists=$(test -f /app/keep.txt && echo yes || echo no)"\n'
            'echo "keep_owner=$(stat -c %u:%g /app/keep.txt)"\n'
            'echo "pycache_exists=$(test -e /app/__pycache__ && echo yes || echo no)"\n'
            'echo "sub_a_exists=$(test -e /app/sub/a.py && echo yes || echo no)"\n'
            'echo "sub_deep_b_exists=$(test -f /app/sub/deep/b.py && echo yes || echo no)"\n'
            'echo "build_dir_exists=$(test -e /app/build && echo yes || echo no)"\n'
            'echo "scripts_build_exists=$(test -f /app/scripts/build && echo yes || echo no)"\n'
            'echo "scripts_build_content=$(cat /app/scripts/build)"\n'
            'echo "link_is_symlink=$(test -L /app/link.txt && echo yes || echo no)"\n'
            'echo "link_target=$(readlink /app/link.txt)"\n'
            'echo "extra_exists=$(test -f /extra/extra.txt && echo yes || echo no)"\n'
            'echo "extra_owner=$(stat -c %u:%g /extra/extra.txt)"\n'
            'echo "extra2_exists=$(test -f /extra/extra2.txt && echo yes || echo no)"\n'
            'echo "extra2_owner=$(stat -c %u:%g /extra/extra2.txt)"\n'
        )
        result = _docker_run(built.tag, "sh", "-c", check_script, timeout=30)
        assert result.returncode == 0, result.stderr.decode()
        checks = dict(
            line.split("=", 1) for line in result.stdout.decode().splitlines() if "=" in line
        )
        assert checks["keep_exists"] == "yes"
        assert checks["keep_owner"] == "1000:1000"
        assert checks["pycache_exists"] == "no"
        assert checks["sub_a_exists"] == "no"
        assert checks["sub_deep_b_exists"] == "yes"
        assert checks["build_dir_exists"] == "no"
        assert checks["scripts_build_exists"] == "yes"
        assert checks["scripts_build_content"] == "run-build"
        assert checks["link_is_symlink"] == "yes"
        assert checks["link_target"] == "keep.txt"
        assert checks["extra_exists"] == "yes"
        assert checks["extra_owner"] == "1000:1000"
        assert checks["extra2_exists"] == "yes"
        assert checks["extra2_owner"] == "1000:1000"

    @pytest.mark.asyncio
    async def test_dockerignore_negation_with_synthesized_ancestors_and_pruned_symlink(
        self, tmp_path: Path, docker_tag_factory: Callable[[str], str]
    ) -> None:
        from containerspec import ImageSpec, load_dockerignore

        project = tmp_path / "project"
        (project / "app").mkdir(parents=True)
        (project / "web" / "public" / "brand").mkdir(parents=True)
        (project / "secrets").mkdir(parents=True)
        (project / ".dockerignore").write_text(
            "*\n!app/\n**/*.png\n!web/public/brand/*.png\n",
            encoding="utf-8",
        )
        (project / "app" / "main.py").write_text("print('ok')\n", encoding="utf-8")
        (project / "app" / "icon.png").write_bytes(b"app-png")
        (project / "web" / "public" / "brand" / "logo.png").write_bytes(b"brand-png")
        (project / "web" / "public" / "hero.png").write_bytes(b"hero-png")
        (project / "README.md").write_text("docs\n", encoding="utf-8")
        (project / "secrets" / "leak").symlink_to("/etc/passwd")

        spec = (
            ImageSpec.from_registry(_pin_e2e_image("alpine:3.20"))
            .copy(
                str(project),
                "/app",
                ignore=load_dockerignore(project / ".dockerignore"),
            )
            .entrypoint([])
        )
        built = await spec.build(
            docker_tag_factory("containerspec-test-dockerignore-negation"),
            backend=_default_buildkit_backend(),
            syntax=_pin_e2e_syntax(),
        )
        check = _docker_run(
            built.tag,
            "sh",
            "-c",
            " && ".join(
                [
                    "test -f /app/app/main.py",
                    "test -f /app/web/public/brand/logo.png",
                    "test ! -e /app/app/icon.png",
                    "test ! -e /app/web/public/hero.png",
                    "test ! -e /app/README.md",
                    "test ! -e /app/secrets",
                    "cat /app/web/public/brand/logo.png",
                ]
            ),
            timeout=30,
        )
        assert check.returncode == 0, check.stderr.decode()
        assert check.stdout == b"brand-png"
