"""Unit tests for artifact hashing, tree removal, context layout planning, and staging leases."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import shutil
import stat
import threading
from itertools import chain, product
from pathlib import Path, PurePosixPath

import pytest

from containerspec import _staging
from containerspec._staging import (
    FALLBACK_IGNORE_CONFLICT,
    FALLBACK_MISSING_CONTEXT_DIR,
    FALLBACK_PATH_CONFLICT,
    FALLBACK_ROOT_EXCLUSIVITY,
    ContextFallbackReason,
    ContextLayout,
    ContextSource,
    PreservedAncestor,
    file_sha256,
    iter_tree_entries,
    plan_context_layout,
    preserved_ancestors,
    remove_tree,
    validate_and_hash_artifact,
)
from containerspec.validation import SpecValidationError
from tests.conftest import FakeClock, log_records


def _layout_source(
    root: Path,
    relative: str = "",
    *,
    parents: bool = False,
    ignore: tuple[str, ...] = (),
    has_context_root: bool = True,
) -> ContextSource:
    """Build one layout input the way build staging does, from a real tree on disk."""
    host = root if not relative else root / relative
    st = os.lstat(host)
    is_dir = stat.S_ISDIR(st.st_mode)
    return ContextSource(
        real_path=os.path.realpath(host),
        context_root=os.path.realpath(root) if has_context_root else None,
        relative_path=relative if has_context_root else "",
        is_dir=is_dir,
        entries=tuple(iter_tree_entries(host, ignore)) if is_dir else (),
        ancestors=preserved_ancestors(host, relative) if parents else (),
    )


def _reasons(layout: ContextLayout) -> list[ContextFallbackReason | None]:
    return [placement.fallback_reason for placement in layout.placements]


def _pairwise_subpath(ancestor: str, descendant: str) -> str | None:
    if not ancestor:
        return descendant or None
    if descendant.startswith(f"{ancestor}/"):
        return descendant[len(ancestor) + 1 :]
    return None


def _pairwise_covers(
    ancestor: ContextSource,
    ancestor_selection: frozenset[str],
    descendant: ContextSource,
    descendant_selection: frozenset[str],
) -> bool:
    if not ancestor.is_dir:
        return False
    subpath = _pairwise_subpath(ancestor.relative_path, descendant.relative_path)
    if subpath is None or subpath not in ancestor_selection:
        return False
    if not descendant.is_dir:
        return True
    prefix = f"{subpath}/"
    subtree = frozenset(
        relative[len(prefix) :] for relative in ancestor_selection if relative.startswith(prefix)
    )
    return subtree == descendant_selection


def _pairwise_conflict(
    left: ContextSource,
    left_selection: frozenset[str],
    right: ContextSource,
    right_selection: frozenset[str],
) -> ContextFallbackReason | None:
    """Classify one pair directly from the layout contract."""
    if left.relative_path == right.relative_path:
        if left.context_root != right.context_root or left.is_dir != right.is_dir:
            return FALLBACK_PATH_CONFLICT
        return None if left_selection == right_selection else FALLBACK_IGNORE_CONFLICT

    if _pairwise_subpath(left.relative_path, right.relative_path) is not None:
        ancestor, ancestor_selection = left, left_selection
        descendant, descendant_selection = right, right_selection
    elif _pairwise_subpath(right.relative_path, left.relative_path) is not None:
        ancestor, ancestor_selection = right, right_selection
        descendant, descendant_selection = left, left_selection
    else:
        left_folded = PurePosixPath(left.relative_path.casefold())
        right_folded = PurePosixPath(right.relative_path.casefold())
        case_fold_collision = left.relative_path != right.relative_path and (
            left_folded.is_relative_to(right_folded) or right_folded.is_relative_to(left_folded)
        )
        left_modes = {item.relative_path.casefold(): item.mode for item in left.ancestors}
        ancestor_mode_conflict = any(
            item.relative_path.casefold() in left_modes
            and left_modes[item.relative_path.casefold()] != item.mode
            for item in right.ancestors
        )
        return FALLBACK_PATH_CONFLICT if case_fold_collision or ancestor_mode_conflict else None

    if ancestor.context_root != descendant.context_root or not ancestor.is_dir:
        return FALLBACK_PATH_CONFLICT
    if _pairwise_covers(ancestor, ancestor_selection, descendant, descendant_selection):
        return None
    return FALLBACK_IGNORE_CONFLICT


def _pairwise_conflicts(
    sources: list[ContextSource],
) -> list[tuple[str | None, ContextFallbackReason | None]]:
    """Compute destinations and first-conflict reasons with an all-pairs scan."""
    selections = tuple(
        frozenset(relative for relative, _path, _stat in source.entries) for source in sources
    )
    destinations: list[str | None] = [
        source.relative_path if source.context_root is not None else None for source in sources
    ]
    reasons: list[ContextFallbackReason | None] = [
        None if source.context_root is not None else FALLBACK_MISSING_CONTEXT_DIR
        for source in sources
    ]
    relative = [index for index, destination in enumerate(destinations) if destination is not None]
    for position, left in enumerate(relative):
        for right in relative[position + 1 :]:
            reason = _pairwise_conflict(
                sources[left], selections[left], sources[right], selections[right]
            )
            if reason is None:
                continue
            for index in (left, right):
                if reasons[index] is None:
                    destinations[index] = None
                    reasons[index] = reason
    if any(reason is not None for reason in reasons):
        for index, source in enumerate(sources):
            if reasons[index] is None and source.relative_path == "":
                destinations[index] = None
                reasons[index] = FALLBACK_ROOT_EXCLUSIVITY
    return list(zip(destinations, reasons, strict=True))


class TestValidateAndHashArtifact:
    def test_returns_size_and_sha256_for_regular_file(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        payload = b"staged-rootfs-bytes"
        artifact.write_bytes(payload)
        size, digest = validate_and_hash_artifact(artifact)
        assert size == len(payload)
        assert digest == hashlib.sha256(payload).hexdigest()

    def test_missing_artifact_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            validate_and_hash_artifact(tmp_path / "missing.ext4")

    def test_empty_artifact_raises_value_error(self, tmp_path: Path) -> None:
        """Integrity failures stay plain ``ValueError``s, not caller validation."""
        artifact = tmp_path / "rootfs.ext4"
        artifact.write_bytes(b"")
        with pytest.raises(ValueError, match="empty") as exc_info:
            validate_and_hash_artifact(artifact)

        assert not isinstance(exc_info.value, SpecValidationError)

    def test_directory_artifact_raises_value_error(self, tmp_path: Path) -> None:
        artifact = tmp_path / "rootfs.ext4"
        artifact.mkdir()
        with pytest.raises(ValueError, match="not a regular file"):
            validate_and_hash_artifact(artifact)

    def test_symlink_artifact_raises_value_error(self, tmp_path: Path) -> None:
        linked = tmp_path / "real.ext4"
        linked.write_bytes(b"payload")
        link = tmp_path / "rootfs.ext4"
        link.symlink_to(linked)
        with pytest.raises(ValueError, match="not a regular file"):
            validate_and_hash_artifact(link)


class TestFileSha256:
    def test_streams_large_file_across_multiple_chunks(self, tmp_path: Path) -> None:
        artifact = tmp_path / "large.bin"
        payload = bytes(range(256)) * 1024  # 256 KiB (> 64 KiB chunk size)
        artifact.write_bytes(payload)
        assert file_sha256(artifact) == hashlib.sha256(payload).hexdigest()


class TestPlanContextLayout:
    """Repository-relative placement, fallback reasons, and subtree coverage."""

    @pytest.mark.parametrize(
        ("order", "expected"),
        [
            ((0, 1, 2), ("ignore_conflict", "ignore_conflict", "path_conflict")),
            ((0, 2, 1), ("path_conflict", "path_conflict", "ignore_conflict")),
        ],
        ids=["selection-mismatch-first", "root-mismatch-first"],
    )
    def test_first_conflicting_pair_decides_each_source_reason(
        self, tmp_path: Path, order: tuple[int, int, int], expected: tuple[str, ...]
    ) -> None:
        """A source keeps the reason of its earliest conflicting pair, not a later one."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root in (first, second):
            (root / "web").mkdir(parents=True)
            (root / "web" / "index.html").write_text(f"{root.name}\n", encoding="utf-8")
        sources = [
            _layout_source(first, "web"),
            _layout_source(first, "web", ignore=("index.html",)),
            _layout_source(second, "web"),
        ]

        layout = plan_context_layout([sources[index] for index in order], embed_dockerfile=False)

        assert tuple(_reasons(layout)) == expected
        assert layout.fallback_source_count == 3

    def test_ancestor_directory_covers_a_selected_descendant_without_rewriting(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "repo"
        (root / "web" / "sub").mkdir(parents=True)
        (root / "web" / "index.html").write_text("<h1>web</h1>\n", encoding="utf-8")
        (root / "web" / "sub" / "app.js").write_text("run()\n", encoding="utf-8")

        layout = plan_context_layout(
            [_layout_source(root, "web/sub/app.js"), _layout_source(root, "web")],
            embed_dockerfile=False,
        )

        assert [
            (placement.destination, placement.writes_content, placement.fallback_reason)
            for placement in layout.placements
        ] == [("web/sub/app.js", False, None), ("web", True, None)]

    def test_ancestor_that_ignores_a_descendant_falls_back_for_both(self, tmp_path: Path) -> None:
        root = tmp_path / "repo"
        (root / "web" / "sub").mkdir(parents=True)
        (root / "web" / "index.html").write_text("<h1>web</h1>\n", encoding="utf-8")
        (root / "web" / "sub" / "app.js").write_text("run()\n", encoding="utf-8")

        layout = plan_context_layout(
            [
                _layout_source(root, "web", ignore=("sub",)),
                _layout_source(root, "web/sub/app.js"),
            ],
            embed_dockerfile=False,
        )

        assert _reasons(layout) == [FALLBACK_IGNORE_CONFLICT, FALLBACK_IGNORE_CONFLICT]

    def test_identical_file_sources_with_empty_selections_share_their_path(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "repo"
        (root / "data").mkdir(parents=True)
        (root / "data" / "a.txt").write_text("same\n", encoding="utf-8")

        layout = plan_context_layout(
            [_layout_source(root, "data/a.txt"), _layout_source(root, "data/a.txt")],
            embed_dockerfile=False,
        )

        assert [placement.destination for placement in layout.placements] == [
            "data/a.txt",
            "data/a.txt",
        ]
        assert [placement.writes_content for placement in layout.placements] == [True, False]

    def test_case_folded_unicode_paths_fall_back_as_one_destination(self, tmp_path: Path) -> None:
        """``"ß"`` and ``"SS"`` share one case-folded destination but stay distinct paths."""
        eszett_root = tmp_path / "eszett"
        sharp_s_root = tmp_path / "sharp-s"
        (eszett_root / "ß").mkdir(parents=True)
        (eszett_root / "ß" / "data.txt").write_text("eszett\n", encoding="utf-8")
        (sharp_s_root / "SS").mkdir(parents=True)
        (sharp_s_root / "SS" / "file.txt").write_text("sharp-s\n", encoding="utf-8")

        layout = plan_context_layout(
            [_layout_source(eszett_root, "ß"), _layout_source(sharp_s_root, "SS/file.txt")],
            embed_dockerfile=False,
        )

        assert _reasons(layout) == [FALLBACK_PATH_CONFLICT, FALLBACK_PATH_CONFLICT]

    def test_agreeing_preserved_ancestor_modes_keep_both_paths(self, tmp_path: Path) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, package in ((first, "one"), (second, "two")):
            (root / "packages" / package).mkdir(parents=True)
            (root / "packages").chmod(0o755)
            (root / "packages" / package / "pyproject.toml").write_text(
                f"{package}\n", encoding="utf-8"
            )

        layout = plan_context_layout(
            [
                _layout_source(first, "packages/one/pyproject.toml", parents=True),
                _layout_source(second, "packages/two/pyproject.toml", parents=True),
            ],
            embed_dockerfile=False,
        )

        assert [placement.destination for placement in layout.placements] == [
            "packages/one/pyproject.toml",
            "packages/two/pyproject.toml",
        ]
        assert _reasons(layout) == [None, None]

    def test_disagreeing_preserved_ancestor_modes_fall_back_for_both(self, tmp_path: Path) -> None:
        first = tmp_path / "first"
        second = tmp_path / "second"
        for root, package, mode in ((first, "one", 0o701), (second, "two", 0o755)):
            (root / "packages" / package).mkdir(parents=True)
            (root / "packages").chmod(mode)
            (root / "packages" / package / "pyproject.toml").write_text(
                f"{package}\n", encoding="utf-8"
            )

        layout = plan_context_layout(
            [
                _layout_source(first, "packages/one/pyproject.toml", parents=True),
                _layout_source(second, "packages/two/pyproject.toml", parents=True),
            ],
            embed_dockerfile=False,
        )

        assert _reasons(layout) == [FALLBACK_PATH_CONFLICT, FALLBACK_PATH_CONFLICT]

    def test_ancestors_separate_sources_that_share_a_destination(self, tmp_path: Path) -> None:
        """A flat copy of a file is unaffected by a sibling parents copy's ancestor modes."""
        first = tmp_path / "first"
        second = tmp_path / "second"
        (first / "packages" / "a").mkdir(parents=True)
        (first / "packages").chmod(0o701)
        (first / "packages" / "a" / "tool.toml").write_text("tool\n", encoding="utf-8")
        (second / "packages" / "b").mkdir(parents=True)
        (second / "packages").chmod(0o755)
        (second / "packages" / "b" / "other.toml").write_text("other\n", encoding="utf-8")

        layout = plan_context_layout(
            [
                _layout_source(first, "packages/a/tool.toml", parents=True),
                _layout_source(first, "packages/a/tool.toml"),
                _layout_source(second, "packages/b/other.toml", parents=True),
            ],
            embed_dockerfile=False,
        )

        assert _reasons(layout) == [FALLBACK_PATH_CONFLICT, None, FALLBACK_PATH_CONFLICT]

    def test_context_root_falls_back_when_a_sibling_has_no_context_root(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "repo"
        (root / "web").mkdir(parents=True)
        (root / "web" / "index.html").write_text("<h1>web</h1>\n", encoding="utf-8")

        layout = plan_context_layout(
            [_layout_source(root), _layout_source(root, "web", has_context_root=False)],
            embed_dockerfile=False,
        )

        assert _reasons(layout) == [FALLBACK_ROOT_EXCLUSIVITY, FALLBACK_MISSING_CONTEXT_DIR]

    def test_layout_matches_pairwise_conflict_precedence(self, tmp_path: Path) -> None:
        """Small permuted layouts keep the pairwise algorithm's destinations and reasons."""
        first_root = tmp_path / "first"
        second_root = tmp_path / "second"
        entry_stat = os.lstat(tmp_path)

        def source(
            relative: str,
            *,
            root: Path = first_root,
            is_dir: bool = False,
            selection: tuple[str, ...] = (),
            ancestors: tuple[PreservedAncestor, ...] = (),
            has_context_root: bool = True,
        ) -> ContextSource:
            host = root / relative
            return ContextSource(
                real_path=os.path.realpath(host),
                context_root=os.path.realpath(root) if has_context_root else None,
                relative_path=relative if has_context_root else "",
                is_dir=is_dir,
                entries=(
                    tuple((entry, Path(entry), entry_stat) for entry in selection) if is_dir else ()
                ),
                ancestors=ancestors,
            )

        ancestor = PreservedAncestor
        templates = [
            source("", is_dir=True, selection=("web", "web/index.html")),
            source("web", is_dir=True, selection=("index.html", "sub", "sub/app.js")),
            source("web", is_dir=True, selection=("index.html",)),
            source("web", root=second_root, is_dir=True, selection=("index.html",)),
            source("web/sub", is_dir=True, selection=("app.js",)),
            source("web/sub/app.js"),
            source("WEB"),
            source("ß", is_dir=True, selection=("data.txt",)),
            source("SS/file.txt"),
            source(
                "packages/a/pyproject.toml",
                ancestors=(ancestor("packages", 0o701), ancestor("packages/a", 0o755)),
            ),
            source(
                "packages/b/pyproject.toml",
                root=second_root,
                ancestors=(ancestor("packages", 0o755), ancestor("packages/b", 0o755)),
            ),
            source(
                "packages/c/pyproject.toml",
                ancestors=(ancestor("packages", 0o700), ancestor("packages/c", 0o755)),
            ),
            source("web", has_context_root=False),
        ]

        four_source_mode_sequences = [
            (9, 10, 11, 10),
            (10, 11, 9, 11),
            (11, 10, 9, 10),
        ]
        for indices in chain(product(range(len(templates)), repeat=3), four_source_mode_sequences):
            sources = [templates[index] for index in indices]

            layout = plan_context_layout(sources, embed_dockerfile=False)
            actual = [
                (placement.destination, placement.fallback_reason)
                for placement in layout.placements
            ]
            expected = _pairwise_conflicts(sources)

            assert actual == expected, f"source template indices: {indices}"

    def test_large_monorepo_layout_keeps_every_preserved_path(self, tmp_path: Path) -> None:
        """Hundreds of parents-preserving sources sharing one directory stay relative."""
        root = tmp_path / "repo"
        count = 1000
        for number in range(count):
            package = root / "packages" / f"pkg{number:04d}"
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text(f"name = 'pkg{number:04d}'\n", encoding="utf-8")
        (root / "packages").chmod(0o755)
        sources = [
            _layout_source(root, f"packages/pkg{number:04d}/pyproject.toml", parents=True)
            for number in range(count)
        ]
        # Repeated references to already-offered sources must not pair with themselves.
        sources.extend(sources[:8])

        layout = plan_context_layout(sources, embed_dockerfile=False)

        assert layout.fallback_source_count == 0
        assert layout.relative_source_count == len(sources)
        assert [placement.destination for placement in layout.placements] == [
            source.relative_path for source in sources
        ]


class TestRemoveTreeAndContextLease:
    @pytest.mark.asyncio
    async def test_unavailable_lease_runs_the_worker_without_releasing_the_lease(self) -> None:
        """A lease that declines acquisition must not be released by the worker."""

        class UnavailableLease:
            acquired = False
            released = False

            def acquire(self) -> bool:
                self.acquired = True
                return False

            def release(self) -> None:
                self.released = True

        lease = UnavailableLease()

        result = await _staging.run_with_lease(lease, lambda: "done")

        assert result == "done"
        assert lease.acquired is True
        assert lease.released is False

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_remove_tree_repairs_nested_000_and_111_directories(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Nested 0o000 and 0o111 directories containing read-only files are fully removed."""
        root = tmp_path / "locked_tree"
        exec_only = root / "exec_only"
        no_access = exec_only / "no_access"
        no_access.mkdir(parents=True)
        secret = no_access / "file.txt"
        secret.write_text("locked\n")

        os.chmod(secret, 0o444)
        os.chmod(no_access, 0o000)
        os.chmod(exec_only, 0o111)  # noqa: S103  # test fixture for execute-only directory
        os.chmod(root, 0o555)  # noqa: S103  # test fixture for read-only directory

        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                remove_tree(str(root))
            assert not root.exists()
            assert not log_records(caplog, "containerspec.context.cleanup_failed")
        finally:
            if root.exists():
                for d in (root, exec_only, no_access):
                    if d.exists():
                        os.chmod(d, 0o700)
                shutil.rmtree(root, ignore_errors=True)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
    def test_remove_tree_never_chmods_external_symlink_targets(self, tmp_path: Path) -> None:
        """Top-down repair must skip symlinks so external targets keep their mode bits."""
        external_dir = tmp_path / "external_dir"
        external_dir.mkdir()
        external_file = tmp_path / "external_file.txt"
        external_file.write_text("keep\n")
        os.chmod(external_file, 0o640)
        os.chmod(external_dir, 0o500)

        root = tmp_path / "staged"
        locked = root / "locked"
        locked.mkdir(parents=True)
        (locked / "payload.txt").write_text("x\n")
        (root / "dir_link").symlink_to(external_dir)
        (root / "file_link").symlink_to(external_file)
        os.chmod(locked, 0o000)

        try:
            remove_tree(str(root))
            assert not root.exists()
            assert stat.S_IMODE(external_file.stat().st_mode) == 0o640
            assert stat.S_IMODE(external_dir.stat().st_mode) == 0o500
        finally:
            os.chmod(external_dir, 0o700)
            if locked.exists():
                os.chmod(locked, 0o700)

    @pytest.mark.asyncio
    async def test_remove_tree_async_finishes_cleanup_despite_repeat_cancellation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Repeated cancellations cannot abandon an in-flight async tree removal."""
        target = tmp_path / "staged"
        target.mkdir()
        (target / "a.txt").write_text("a\n")

        started = threading.Event()
        allow_finish = threading.Event()
        real_remove = _staging.remove_tree

        def slow_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            started.set()
            assert allow_finish.wait(timeout=5)
            real_remove(path, event_prefix=event_prefix)

        monkeypatch.setattr(_staging, "remove_tree", slow_remove)
        task = asyncio.create_task(_staging.remove_tree_async(str(target)))
        assert await asyncio.to_thread(started.wait, 5)

        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        assert not task.done()

        allow_finish.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert not target.exists()

    @pytest.mark.asyncio
    async def test_context_lease_defers_cleanup_until_abandoned_worker_exits(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancelling while a leased worker runs cancels immediately and cleans up on worker exit."""
        staged = tmp_path / "ctx"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        worker_entered = threading.Event()
        worker_release = threading.Event()
        cleanup_done = threading.Event()
        worker_saw_file: list[bool] = []
        real_remove = _staging.remove_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                cleanup_done.set()

        monkeypatch.setattr(_staging, "remove_tree", tracked_remove)

        def blocking_export() -> str:
            worker_entered.set()
            assert worker_release.wait(timeout=5)
            worker_saw_file.append((staged / "app.py").is_file())
            return "done"

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), blocking_export, operation="docker_build"
                )

        task = asyncio.create_task(run_export())
        assert await asyncio.to_thread(worker_entered.wait, 5)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # Caller releases immediately; removal is deferred to the active worker.
        assert handoff.release() is None
        assert staged.exists()

        worker_release.set()
        assert await asyncio.to_thread(cleanup_done.wait, 5)

        assert worker_saw_file == [True]
        assert not staged.exists()

    @pytest.mark.asyncio
    async def test_remove_tree_async_timeout_logs_cleanup_slow_and_finishes_in_background(
        self,
        tmp_path: Path,
        fake_clock: FakeClock,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """A stalled removal bounds caller wait, logs cleanup_slow, and completes in background."""
        target = tmp_path / "slow-tree"
        target.mkdir()
        (target / "a.txt").write_text("a\n")

        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        allow_finish = threading.Event()
        finished = asyncio.Event()
        real_remove = _staging.remove_tree

        def slow_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            loop.call_soon_threadsafe(started.set)
            assert allow_finish.wait(timeout=5)
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                loop.call_soon_threadsafe(finished.set)

        monkeypatch.setattr(_staging, "remove_tree", slow_remove)

        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(_staging.remove_tree_async(str(target)))
                await asyncio.wait_for(started.wait(), timeout=5)
                fake_clock.advance(_staging.TREE_CLEANUP_TIMEOUT_SECONDS)
                await asyncio.wait_for(task, timeout=5)

            (slow_log,) = log_records(caplog, "containerspec.context.cleanup_slow")
            assert getattr(slow_log, "path", None) == str(target)
            assert (
                getattr(slow_log, "elapsed_seconds", None) == _staging.TREE_CLEANUP_TIMEOUT_SECONDS
            )
            assert target.exists()
        finally:
            allow_finish.set()

        await asyncio.wait_for(finished.wait(), timeout=5)
        assert not target.exists()

    @pytest.mark.asyncio
    async def test_abandoned_worker_failure_logs_warning_and_cleans_up_context(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """An abandoned leased worker that raises logs a warning and still removes the context."""
        staged = tmp_path / "ctx-fail"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        loop = asyncio.get_running_loop()
        worker_entered = asyncio.Event()
        worker_release = threading.Event()
        cleanup_done = asyncio.Event()
        failure_logged = asyncio.Event()
        real_remove = _staging.remove_tree

        def tracked_remove(path: str, *, event_prefix: str = "containerspec.context") -> None:
            try:
                real_remove(path, event_prefix=event_prefix)
            finally:
                loop.call_soon_threadsafe(cleanup_done.set)

        class _FailureObserver(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                if record.msg == "containerspec.build.abandoned_worker_failed":
                    loop.call_soon_threadsafe(failure_logged.set)

        monkeypatch.setattr(_staging, "remove_tree", tracked_remove)

        def failing_export() -> str:
            loop.call_soon_threadsafe(worker_entered.set)
            assert worker_release.wait(timeout=5)
            raise RuntimeError("daemon stream broke")

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), failing_export, operation="docker_build"
                )

        observer = _FailureObserver()
        cs_logger = logging.getLogger("containerspec")
        cs_logger.addHandler(observer)
        try:
            with caplog.at_level(logging.WARNING, logger="containerspec"):
                task = asyncio.create_task(run_export())
                await asyncio.wait_for(worker_entered.wait(), timeout=5)

                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=5)

                assert handoff.release() is None

                worker_release.set()
                await asyncio.wait_for(cleanup_done.wait(), timeout=5)
                await asyncio.wait_for(failure_logged.wait(), timeout=5)
        finally:
            worker_release.set()
            cs_logger.removeHandler(observer)

        assert not staged.exists()
        (failure,) = log_records(caplog, "containerspec.build.abandoned_worker_failed")
        assert getattr(failure, "operation", None) == "docker_build"
        assert getattr(failure, "context_path", None) == str(staged)
        assert "daemon stream broke" in getattr(failure, "error", "")

    @pytest.mark.asyncio
    async def test_task_creation_failure_releases_context_lease(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If scheduling the worker task fails, the borrow lease is released immediately."""
        staged = tmp_path / "ctx-create-fail"
        staged.mkdir()

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        def failing_create_task(coro: object, *args: object, **kwargs: object) -> object:
            close = getattr(coro, "close", None)
            if callable(close):
                close()
            raise RuntimeError("event loop refusing new tasks")

        monkeypatch.setattr(asyncio, "create_task", failing_create_task)

        with (
            _staging.bind_staging_handoff(handoff),
            pytest.raises(RuntimeError, match="event loop refusing new tasks"),
        ):
            await _staging.run_with_context_lease(
                str(staged), lambda: "never", operation="docker_build"
            )

        # Borrow count returned to zero, so caller release reclaims ownership.
        assert handoff.release() == str(staged)

    @pytest.mark.asyncio
    async def test_context_lease_queued_worker_aborts_before_running_func(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Cancellation before a queued leased worker starts skips func and unborrows."""
        staged = tmp_path / "ctx-queued"
        staged.mkdir()
        (staged / "app.py").write_text("print(1)\n")

        handoff = _staging.StagingHandoff()
        handoff.stage(lambda: (str(staged), "FROM scratch\n"))

        real_to_thread = asyncio.to_thread
        queued = asyncio.Event()
        release_queue = asyncio.Event()
        worker_finished = asyncio.Event()
        func_called = False

        async def gated_to_thread(fn: object, *args: object, **kwargs: object) -> object:
            queued.set()
            await asyncio.wait_for(release_queue.wait(), timeout=5)
            try:
                return await real_to_thread(fn, *args, **kwargs)  # type: ignore[arg-type]
            finally:
                worker_finished.set()

        def should_not_run() -> str:
            nonlocal func_called
            func_called = True
            return "ran"

        monkeypatch.setattr(_staging.asyncio, "to_thread", gated_to_thread)

        async def run_export() -> str:
            with _staging.bind_staging_handoff(handoff):
                return await _staging.run_with_context_lease(
                    str(staged), should_not_run, operation="docker_build"
                )

        task = asyncio.create_task(run_export())
        await asyncio.wait_for(queued.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=5)

        assert handoff.release() is None
        assert staged.exists()

        release_queue.set()
        await asyncio.wait_for(worker_finished.wait(), timeout=5)

        assert func_called is False
        assert not staged.exists()
