from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

import pytest

from containerspec import (
    BindMount,
    CacheMount,
    ImageSpec,
    SecretMount,
    SpecValidationError,
    StageSpec,
)
from containerspec.distros import DistroName, build_group_exists_check, build_user_exists_check
from containerspec.layers import (
    AptInstall,
    Chown,
    Copy,
    CopyFromStage,
    Healthcheck,
    RunCommands,
    User,
)
from tests.conftest import (
    _sha256_digest,
)
from tests.conftest import (
    exec_run_argv as _exec_run_argv,
)
from tests.conftest import (
    single_run as _single_run,
)
from tests.conftest import (
    single_run_line as _single_run_line,
)

_PINNED_UV_COPY_IMAGE = f"ghcr.io/astral-sh/uv:0.13.7@{_sha256_digest('ab')}"


# Per-manager cache targets plus the commands a single atomic RUN must carry.
class _NativeManagerCase(NamedTuple):
    manager: str
    cache_targets: tuple[str, ...]
    install_command: str
    update_command: str
    prelude: str
    cleanup: str
    install_with_cache: str | None = None
    update_with_cache: str | None = None


_NATIVE_PACKAGE_MANAGERS = [
    _NativeManagerCase(
        manager="apt",
        cache_targets=("/var/cache/apt", "/var/lib/apt"),
        install_command=(
            "export DEBIAN_FRONTEND=noninteractive && apt-get update && "
            'apt-get install -y --no-install-recommends "$@"'
        ),
        update_command=(
            "export DEBIAN_FRONTEND=noninteractive && apt-get update && "
            "apt-get upgrade -y --no-install-recommends"
        ),
        prelude="rm -f /etc/apt/apt.conf.d/docker-clean",
        cleanup="apt-get clean && rm -rf /var/lib/apt/lists/*",
    ),
    _NativeManagerCase(
        manager="dnf",
        cache_targets=("/var/cache/dnf",),
        install_command='dnf install -y "$@"',
        update_command="dnf upgrade -y",
        prelude="",
        cleanup="dnf clean all",
        install_with_cache='dnf install -y --setopt=keepcache=True "$@"',
        update_with_cache="dnf upgrade -y --setopt=keepcache=True",
    ),
    _NativeManagerCase(
        manager="pacman",
        cache_targets=("/var/cache/pacman/pkg",),
        install_command='pacman -Syu --needed --noconfirm "$@"',
        update_command="pacman -Syu --noconfirm",
        prelude="rm -f /usr/share/libalpm/hooks/package-cleanup.hook",
        cleanup="pacman -Scc --noconfirm",
    ),
    _NativeManagerCase(
        manager="zypper",
        cache_targets=("/var/cache/zypp",),
        install_command='zypper --non-interactive install --no-recommends "$@"',
        update_command="zypper --non-interactive update",
        prelude="zypper --non-interactive modifyrepo --all --keep-packages",
        cleanup="zypper clean -a",
    ),
]


class TestDockerfile:
    def test_rootless_apt_dockerfile(self) -> None:
        spec = (
            ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", pin_digest=False)
            .add_python("3.12")
            .apt_install("git", "build-essential")
            .uv_pip_install("vllm", "flashinfer==0.2.0")
            .pip_install("huggingface_hub[hf_transfer]")
            .env({"HF_HOME": "/home/warden/.cache/huggingface", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
            .workdir("/app")
            .user(uid=1000, gid=1000, name="warden")
            .chown("/home/warden/.cache/huggingface")
            .entrypoint([])
        )
        actual = spec.to_dockerfile()
        expected = (Path(__file__).parent / "golden" / "rootless_apt_dockerfile.txt").read_text()
        assert actual == expected, f"Expected:\n{expected}\nActual:\n{actual}"

    def test_rootless_apk_dockerfile(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("openrc", "util-linux")
            .run_commands("ln -s agetty /etc/init.d/agetty.ttyS0")
            .env({"TERM": "linux"})
            .user(uid=1000, gid=1000, name="warden")
            .entrypoint([])
        )
        actual = spec.to_dockerfile()
        expected = (Path(__file__).parent / "golden" / "rootless_apk_dockerfile.txt").read_text()
        assert actual == expected, f"Expected:\n{expected}\nActual:\n{actual}"

    def test_root_dockerfile(self) -> None:
        spec = (
            ImageSpec.from_registry("nvidia/cuda:13.3.0-devel-ubuntu24.04", pin_digest=False)
            .add_python("3.12")
            .uv_pip_install("vllm")
            .env({"HF_HOME": "/root/.cache/huggingface"})
            .entrypoint([])
        )
        actual = spec.to_dockerfile()
        expected = (Path(__file__).parent / "golden" / "root_dockerfile.txt").read_text()
        assert actual == expected, f"Expected:\n{expected}\nActual:\n{actual}"

    def test_add_python_lines(self) -> None:
        from containerspec.renderers import UV_IMAGE

        spec = ImageSpec.from_registry("base", pin_digest=False).add_python("3.12")
        df = spec.to_dockerfile()
        assert f"COPY --from={UV_IMAGE} /uv /uvx /bin/" in df
        assert "ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python" in df
        assert "uv python install 3.12" in df
        assert "uv venv --python 3.12 /opt/venv" in df
        assert "ENV PATH=/opt/venv/bin:$PATH" in df

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_add_python_rejects_busybox_base(self, buildkit: bool) -> None:
        spec = ImageSpec.from_registry("busybox:1.36", pin_digest=False).add_python("3.12")
        with pytest.raises(ValueError, match="not supported on BusyBox"):
            spec.to_dockerfile(buildkit=buildkit)

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_add_python_rejects_explicit_busybox_distro(self, buildkit: bool) -> None:
        spec = ImageSpec.from_registry(
            "custom/rootfs:1.0", pin_digest=False, distro="busybox"
        ).add_python("3.12")
        with pytest.raises(ValueError, match="not supported on BusyBox"):
            spec.to_dockerfile(buildkit=buildkit)

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_add_python_rejects_busybox_inherited_from_stage(self, buildkit: bool) -> None:
        base = ImageSpec.from_registry("busybox:1.36", pin_digest=False).with_stage("base")
        spec = ImageSpec.from_stage(base).add_python("3.12")

        with pytest.raises(ValueError, match="not supported on BusyBox"):
            spec.to_dockerfile(buildkit=buildkit)

    def test_busybox_user_creation_still_renders(self) -> None:
        spec = ImageSpec.from_registry("busybox:1.36", pin_digest=False, distro="busybox").user(
            uid=1000, gid=1000, name="app"
        )
        df = spec.to_dockerfile()
        assert "addgroup -g 1000 app" in df
        assert "adduser -u 1000 -G app -D -h /home/app app" in df
        assert "groupadd" not in df

    def test_no_python_when_not_added(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        df = spec.to_dockerfile()
        assert "uv venv" not in df
        assert "PATH=/opt/venv" not in df

    def test_workdir(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).workdir("/app")
        df = spec.to_dockerfile()
        assert "WORKDIR /app" in df

    def test_entrypoint_clear(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).entrypoint([])
        df = spec.to_dockerfile()
        assert "ENTRYPOINT []" in df

    def test_entrypoint_none_omits(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).entrypoint(None)
        df = spec.to_dockerfile()
        assert "ENTRYPOINT" not in df

    def test_expose(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).expose(8000, 8080)
        df = spec.to_dockerfile()
        assert "EXPOSE 8000 8080" in df

    def test_cmd(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).cmd(["vllm", "serve", "model"])
        df = spec.to_dockerfile()
        assert 'CMD ["vllm", "serve", "model"]' in df

    def test_volume(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).volume("/data")
        df = spec.to_dockerfile()
        assert 'VOLUME ["/data"]' in df

    def test_copy(self, tmp_path) -> None:
        src = tmp_path / "init.sh"
        src.write_text("#!/bin/bash\necho hello")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/app/init.sh")
        df = spec.to_dockerfile()
        assert f"COPY {src} /app/init.sh" in df

    @pytest.mark.parametrize(
        ("filename", "escaped"),
        [
            pytest.param("artifact[1].whl", "artifact[[]1].whl", id="bracket"),
            pytest.param("wheel*.whl", "wheel[\\\\*].whl", id="star"),
            pytest.param("package?.whl", "package[\\\\?].whl", id="question-mark"),
            pytest.param("weird[*]?.txt", "weird[[][\\\\*]][\\\\?].txt", id="mixed-metacharacters"),
        ],
    )
    def test_copy_escapes_glob_characters_in_a_literal_source_name(
        self, tmp_path, filename: str, escaped: str
    ) -> None:
        """A real filename is literal, even when it contains Docker glob syntax."""
        src = tmp_path / filename
        src.write_bytes(b"wheel")
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(str(src), "/app/")

        df = spec.to_dockerfile()

        assert f"COPY {tmp_path}/{escaped} /app/" in df
        assert f"COPY {src} /app/" not in df
        # The provenance comment still records the source the caller wrote.
        assert f'# copy("{src}", "/app/")' in df

    def test_copy_keeps_explicit_hash_glob_patterns_unescaped(self) -> None:
        """An explicit ``content_hash=`` source is a pattern, so glob syntax survives."""
        for src in ("dist/*.whl", "pkg[12].whl", "src/app?.py"):
            spec = ImageSpec.from_registry("base", pin_digest=False).copy(
                src, "/app/", content_hash="sha256:abc"
            )
            assert f"COPY {src} /app/" in spec.to_dockerfile()

    def test_copy_renders_canonical_chmod_after_chown(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "init.sh",
            "/app/init.sh",
            content_hash="sha256:abc",
            chown="1000:1000",
            chmod="755",
        )

        df = spec.to_dockerfile()

        assert "COPY --chown=1000:1000 --chmod=0755 init.sh /app/init.sh" in df
        assert '# copy("init.sh", "/app/init.sh", chown="1000:1000", chmod="0755")' in df

    def test_copy_chmod_renders_without_chown(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "run.sh", "/usr/local/bin/run.sh", content_hash="sha256:abc", chmod="0700"
        )

        assert "COPY --chmod=0700 run.sh /usr/local/bin/run.sh" in spec.to_dockerfile()

    def test_copy_parents_renders_the_flag_before_ownership_flags(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            ("packages/a/pyproject.toml", "packages/b/pyproject.toml"),
            "/app/",
            content_hash="sha256:abc",
            chown="1000:1000",
            chmod="755",
            parents=True,
        )

        df = spec.to_dockerfile()

        assert (
            "COPY --parents --chown=1000:1000 --chmod=0755 "
            "packages/a/pyproject.toml packages/b/pyproject.toml /app/"
        ) in df
        assert (
            '# copy(["packages/a/pyproject.toml", "packages/b/pyproject.toml"], "/app/", '
            'parents=True, chown="1000:1000", chmod="0755")'
        ) in df

    def test_copy_without_parents_keeps_its_plain_directive_and_comment(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "app.py", "/app/app.py", content_hash="sha256:abc"
        )

        df = spec.to_dockerfile()

        assert "COPY app.py /app/app.py" in df
        assert '# copy("app.py", "/app/app.py")' in df
        assert "--parents" not in df
        assert "parents=True" not in df

    def test_copy_parents_escapes_glob_characters_in_a_literal_source_name(
        self, tmp_path: Path
    ) -> None:
        """A staged literal filename is still literal under ``--parents``."""
        repo = tmp_path / "repo"
        package = repo / "packages" / "a"
        package.mkdir(parents=True)
        (package / "artifact[1].whl").write_bytes(b"wheel")
        spec = ImageSpec.from_registry("base", pin_digest=False, context_dir=repo).copy(
            "packages/a/artifact[1].whl", "/app/", parents=True
        )

        df = spec.to_dockerfile()

        assert "COPY --parents packages/a/artifact[[]1].whl /app/" in df

    def test_copy_parents_keeps_an_explicit_hash_pattern_unescaped(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "packages/*/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        assert "COPY --parents packages/*/pyproject.toml /app/" in spec.to_dockerfile()

    def test_copy_parents_renders_expanded_glob_sources_as_literals(self, tmp_path: Path) -> None:
        """Expansion is invisible: the directive lists the sorted literal matches."""
        repo = tmp_path / "repo"
        for name in ("a", "b"):
            package = repo / "packages" / name
            package.mkdir(parents=True)
            (package / "pyproject.toml").write_text(f"name = '{name}'\n")
        base = ImageSpec.from_registry("base", pin_digest=False, context_dir=repo)

        expanded = base.copy("packages/*/pyproject.toml", "/app/", parents=True)
        enumerated = base.copy(
            ("packages/a/pyproject.toml", "packages/b/pyproject.toml"), "/app/", parents=True
        )

        df = expanded.to_dockerfile()
        assert "COPY --parents packages/a/pyproject.toml packages/b/pyproject.toml /app/" in df
        assert (
            '# copy(["packages/a/pyproject.toml", "packages/b/pyproject.toml"], "/app/", '
            "parents=True)"
        ) in df
        assert df == enumerated.to_dockerfile()

    def test_copy_parents_escapes_glob_characters_of_an_expanded_match(
        self, tmp_path: Path
    ) -> None:
        """A matched file literally named with glob characters is still escaped."""
        repo = tmp_path / "repo"
        package = repo / "packages" / "a"
        package.mkdir(parents=True)
        (package / "artifact[1].whl").write_bytes(b"wheel")
        spec = ImageSpec.from_registry("base", pin_digest=False, context_dir=repo).copy(
            "packages/*/artifact*.whl", "/app/", parents=True
        )

        assert "COPY --parents packages/a/artifact[[]1].whl /app/" in spec.to_dockerfile()

    def test_copy_parents_requires_buildkit(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        with pytest.raises(ValueError, match="COPY --parents requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    def test_copy_with_context_dir_renders_the_same_relative_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An explicit root replaces a manual ``chdir`` without changing the Dockerfile."""
        repo = tmp_path / "repo"
        (repo / "web").mkdir(parents=True)
        (repo / "web" / "index.html").write_text("<h1>hi</h1>\n")
        monkeypatch.chdir(repo)
        chdir_copy = ImageSpec.from_registry("base", pin_digest=False).copy("web", "/srv/web")
        monkeypatch.chdir(tmp_path)

        rooted_copy = ImageSpec.from_registry("base", pin_digest=False, context_dir=repo).copy(
            "web", "/srv/web"
        )

        copy_lines = [line for line in chdir_copy.to_dockerfile().splitlines() if "COPY" in line]
        assert copy_lines == [
            line for line in rooted_copy.to_dockerfile().splitlines() if "COPY" in line
        ]
        assert copy_lines == ["COPY web /srv/web"]
        assert str(repo) not in rooted_copy.to_dockerfile()

    def test_copy_chmod_requires_buildkit(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "run.sh", "/usr/local/bin/run.sh", content_hash="sha256:abc", chmod="555"
        )

        with pytest.raises(ValueError, match="COPY chmod='0555' requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    def test_copy_from_stage(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).workdir("/app")
        stage = builder.with_stage("builder")
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .copy_from_stage(stage, "/app/dist", "/usr/share/nginx/html")
            .expose(80)
        )
        df = runtime.to_dockerfile()
        assert "COPY --from=builder /app/dist /usr/share/nginx/html" in df
        assert "FROM node:22 AS builder" in df
        assert "FROM nginx:alpine" in df

    def test_copy_from_stage_renders_chmod(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage, "/app/run.sh", "/usr/local/bin/run.sh", chown="root:root", chmod="755"
        )

        assert (
            "COPY --from=builder --chown=root:root --chmod=0755 /app/run.sh /usr/local/bin/run.sh"
        ) in runtime.to_dockerfile()

    def test_copy_from_image_renders_chmod(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/tool", "/usr/local/bin/tool", chmod="4755"
        )

        assert (
            "COPY --from=ghcr.io/acme/tools:1.2 --chmod=4755 /tool /usr/local/bin/tool"
        ) in spec.to_dockerfile()

    def test_copy_from_image_chmod_requires_buildkit(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/tool", "/usr/local/bin/tool", chmod="755"
        )

        with pytest.raises(ValueError, match="COPY chmod='0755' requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_copy_from_stage_renders_expandable_sources_verbatim(self, buildkit: bool) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage, "/app/$APP/dist", "/srv/", expand=True
        )

        dockerfile = runtime.to_dockerfile(buildkit=buildkit)

        assert '# copy_from_stage("builder", "/app/$APP/dist", "/srv/", expand=True)' in dockerfile
        assert "COPY --from=builder /app/$APP/dist /srv/" in dockerfile

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_copy_from_image_renders_expandable_sources_verbatim(self, buildkit: bool) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/bin/${SERVICE}", "/opt/", expand=True
        )

        dockerfile = spec.to_dockerfile(buildkit=buildkit)

        assert (
            '# copy_from_image("ghcr.io/acme/tools:1.2", "/bin/${SERVICE}", "/opt/", expand=True)'
            in dockerfile
        )
        assert "COPY --from=ghcr.io/acme/tools:1.2 /bin/${SERVICE} /opt/" in dockerfile

    def test_expanded_copy_survives_comments_false(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/bin/${SERVICE}", "/opt/", expand=True
        )

        dockerfile = spec.to_dockerfile(comments=False)

        assert "COPY --from=ghcr.io/acme/tools:1.2 /bin/${SERVICE} /opt/" in dockerfile
        assert "copy_from_image(" not in dockerfile

    def test_copy_comment_omits_expand_when_not_opted_in(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage, "/app/dist", "/srv/"
        )

        dockerfile = runtime.to_dockerfile()

        assert '# copy_from_stage("builder", "/app/dist", "/srv/")' in dockerfile
        assert "expand=True" not in dockerfile

    def test_copy_from_image_comment_omits_expand_when_not_opted_in(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy_from_image(
            "ghcr.io/acme/tools:1.2", "/bin/tool", "/opt/"
        )

        dockerfile = spec.to_dockerfile()

        assert '# copy_from_image("ghcr.io/acme/tools:1.2", "/bin/tool", "/opt/")' in dockerfile
        assert "expand=True" not in dockerfile

    def test_multi_source_expand_comment_orders_options(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        runtime = ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
            stage,
            ["/a/$APP", "/b/${LIB}/"],
            "/srv/",
            chown="0:0",
            chmod="755",
            expand=True,
        )

        dockerfile = runtime.to_dockerfile()

        assert (
            '# copy_from_stage("builder", ["/a/$APP", "/b/${LIB}/"], "/srv/", '
            'chown="0:0", chmod="0755", expand=True)'
        ) in dockerfile
        assert "COPY --from=builder --chown=0:0 --chmod=0755 /a/$APP /b/${LIB}/ /srv/" in dockerfile

    def test_cmd_none_renders_comment_only(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).cmd(None)
        df = spec.to_dockerfile()
        assert "# cmd(None)" in df
        assert "CMD " not in df

    def test_chown_explicit_uid_gid(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).chown("/data", uid=1000, gid=1000)
        df = spec.to_dockerfile()
        assert "chown -R 1000:1000 /data" in df

    def test_chown_only_uid_raises(self) -> None:
        with pytest.raises(ValueError, match="uid and gid must both be specified"):
            ImageSpec.from_registry("base", pin_digest=False).chown("/data", uid=1000)

    def test_chown_no_user_layer_raises(self) -> None:
        with pytest.raises(ValueError, match=r"no preceding \.user\(\) or \.switch_user\(\) layer"):
            ImageSpec.from_registry("base", pin_digest=False).chown("/data")

    def test_chown_without_user_still_fails_at_render_time_for_a_direct_layer(self) -> None:
        spec = ImageSpec(base="base", pin_digest=False, layers=(Chown("/data"),))

        with pytest.raises(ValueError, match=r"no preceding \.user\(\) or \.switch_user\(\) layer"):
            spec.to_dockerfile()

    def test_chown_after_deferred_user_creation_fails_at_render_time(self) -> None:
        """A directly built Chown layer hits the same deferred-user check at render."""
        spec = ImageSpec(
            base="base",
            pin_digest=False,
            layers=(User(uid=1000, gid=1000, name="warden", switch=False), Chown("/data")),
        )

        with pytest.raises(ValueError, match=r"root is still active.*switch=False"):
            spec.to_dockerfile()

    def test_user_name_rejects_shell_metacharacters(self) -> None:
        """A user name with shell metacharacters must not reach a RUN command."""
        with pytest.raises(ValueError, match="Invalid user name"):
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid=1000, gid=1000, name="app; touch /pwned"
            )

    def test_add_python_version_rejects_shell_metacharacters(self) -> None:
        """An add_python version with shell metacharacters must not reach a RUN command."""
        with pytest.raises(ValueError, match="Invalid add_python version"):
            ImageSpec.from_registry("base", pin_digest=False).add_python("3.12; touch /pwned")

    def test_chown_path_rejects_shell_metacharacters(self) -> None:
        """A chown path with shell metacharacters must not reach a RUN command."""
        with pytest.raises(ValueError, match="Invalid chown path"):
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid=1000, gid=1000, name="app"
            ).chown("/data; touch /pwned")

    def test_workdir_rejects_shell_metacharacters(self) -> None:
        """A workdir path with shell metacharacters must not reach the Dockerfile."""
        with pytest.raises(ValueError, match="Invalid workdir path"):
            ImageSpec.from_registry("base", pin_digest=False).workdir("/app\nUSER root")

    def test_nvm_version_rejects_shell_metacharacters(self) -> None:
        """An nvm version with shell metacharacters must not reach a RUN command."""
        with pytest.raises(ValueError, match="Invalid nvm version"):
            ImageSpec.from_registry("base", pin_digest=False).nvm_install("20; touch /pwned")

    def test_copy_dest_rejects_newline_injection(self) -> None:
        """A copy dest with a newline must not inject a Dockerfile directive."""
        with pytest.raises(ValueError, match="Invalid copy dest"):
            Copy(src="app.py", dest="/app\nUSER root", content_hash="sha256:abc")

    def test_copy_from_stage_rejects_newline_injection(self) -> None:
        """copy_from_stage src/dest must be guarded like copy (same directive sink)."""
        with pytest.raises(ValueError, match="Invalid copy_from_stage dest"):
            CopyFromStage(stage_name="builder", src="/dist", dest="/out\nUSER root")

    def test_env_rejects_newline_injection(self) -> None:
        """An env value with a newline must not inject a Dockerfile directive."""
        with pytest.raises(ValueError, match="control characters"):
            ImageSpec.from_registry("base", pin_digest=False).env({"A": "x\nUSER root"})

    @pytest.mark.parametrize(
        "separator",
        ["\x85", "\x9b", "\u2028", "\u2029"],
        ids=["c1-nel", "c1-csi", "unicode-line-sep", "unicode-para-sep"],
    )
    def test_directive_values_reject_c1_controls_and_unicode_line_separators(
        self, separator: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for build in (
            lambda: base.env({"A": f"x{separator}USER root"}),
            lambda: base.arg("A", f"x{separator}USER root"),
            lambda: base.run_commands(f"echo ok{separator}USER root"),
            lambda: base.healthcheck(f"true{separator}USER root"),
        ):
            with pytest.raises(ValueError, match="control characters and Unicode line separators"):
                build()

    def test_workdir_trailing_newline_rejected(self) -> None:
        """A trailing newline must be rejected (anchor uses fullmatch, not $)."""
        with pytest.raises(ValueError, match="Invalid workdir path"):
            ImageSpec.from_registry("base", pin_digest=False).workdir("/app\n")

    def test_copy_current_dir_and_globs_and_dotfiles_render(self) -> None:
        """Canonical COPY idioms — '.', globs, dotfiles, relative — must render."""
        for src in (".", "src/*.py", ".env", "../shared"):
            spec = ImageSpec.from_registry("base", pin_digest=False).copy(
                src, "/app", content_hash="sha256:abc"
            )
            assert f"COPY {src} /app" in spec.to_dockerfile()

    def test_chown_path_rejects_glob(self) -> None:
        """chown renders shell-form, so a glob would expand — reject it."""
        with pytest.raises(ValueError, match="Invalid chown path"):
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid=1000, gid=1000, name="app"
            ).chown("/data/*")

    def test_chown_path_rejects_tilde(self) -> None:
        """chown renders shell-form, so a tilde would expand — reject it."""
        with pytest.raises(ValueError, match="Invalid chown path"):
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid=1000, gid=1000, name="app"
            ).chown("~other/data")

    def test_workdir_rejects_glob(self) -> None:
        with pytest.raises(ValueError, match="Invalid workdir path"):
            ImageSpec.from_registry("base", pin_digest=False).workdir("/app/*")

    def test_copy_glob_still_renders(self) -> None:
        """COPY globbing stays permitted — only the shell-form sinks reject globs."""
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            "src/*.py", "/app", content_hash="sha256:abc"
        )
        assert "COPY src/*.py /app" in spec.to_dockerfile()

    def test_env_value_rejects_tab(self) -> None:
        """A tab in an env value can inject a second ENV assignment — reject it."""
        with pytest.raises(ValueError, match="control characters"):
            ImageSpec.from_registry("base", pin_digest=False).env({"A": "x\tPATH=/evil"})

    def test_env_value_rejects_trailing_backslash(self) -> None:
        """A trailing backslash (even with trailing spaces) is a line continuation."""
        for bad in ("x\\", "x\\   "):
            with pytest.raises(ValueError, match="trailing backslash"):
                ImageSpec.from_registry("base", pin_digest=False).env({"A": bad})

    def test_fs_path_allows_plus(self) -> None:
        """'+' is shell-inert, so chown/workdir paths like /opt/c++ must render."""
        df = ImageSpec.from_registry("base", pin_digest=False).workdir("/opt/c++").to_dockerfile()
        assert "WORKDIR /opt/c++" in df

    def test_env_interior_backslash_is_quoted(self) -> None:
        """A backslash in an env value must be escaped (quoted branch), not raw."""
        df = ImageSpec.from_registry("base", pin_digest=False).env({"A": "a\\b"}).to_dockerfile()
        assert 'ENV A="a\\\\b"' in df

    def test_env_key_allows_leading_underscore(self) -> None:
        """Common Unix env vars start with an underscore — must not be rejected."""
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"_JAVA_OPTIONS": "-Xmx1g"})
            .to_dockerfile()
        )
        assert "ENV _JAVA_OPTIONS=-Xmx1g" in df

    def test_version_aliases_render(self) -> None:
        """Real nvm/uv version selectors (lts/<name>, pypy@X) must not be rejected."""
        assert "nvm install lts/hydrogen" in (
            ImageSpec.from_registry("base", pin_digest=False)
            .nvm_install("lts/hydrogen")
            .to_dockerfile()
        )
        assert "uv python install pypy@3.10" in (
            ImageSpec.from_registry("base", pin_digest=False)
            .add_python("pypy@3.10")
            .to_dockerfile()
        )

    def test_ordinary_paths_and_names_still_render(self) -> None:
        """Legitimate names and paths must not be rejected by the validation."""
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .add_python("3.12")
            .workdir("/app")
            .user(uid=1000, gid=1000, name="warden")
            .chown("/home/warden/.cache")
        )
        df = spec.to_dockerfile()
        assert "chown -R 1000:1000 /home/warden/.cache" in df
        assert "WORKDIR /app" in df

    def test_base_image_ref_rejects_newline_injection(self) -> None:
        """A FROM image ref with a newline must not inject a directive."""
        with pytest.raises(ValueError, match="Invalid base image"):
            ImageSpec.from_registry("base\nUSER root", pin_digest=False)

    @pytest.mark.parametrize(
        "ref",
        [
            pytest.param("python:3.12-slim@sha256:no", id="wrong-length"),
            pytest.param("python:3.12-slim@sha256:" + "A" * 64, id="uppercase-hex"),
        ],
    )
    def test_base_image_ref_rejects_malformed_digest_payload(self, ref: str) -> None:
        """A digest-pinned base must carry a valid registered-algorithm payload."""
        with pytest.raises(ValueError, match="Invalid base image digest"):
            ImageSpec.from_registry(ref, pin_digest=False)

    def test_stage_name_rejects_newline_injection(self) -> None:
        """A stage name reaches FROM ... AS and COPY --from — must be guarded."""
        builder = ImageSpec.from_registry("node:22", pin_digest=False)
        with pytest.raises(ValueError, match="Invalid stage name"):
            builder.with_stage("builder\nUSER root")

    def test_stage_base_image_rejects_newline_injection(self) -> None:
        """The stage's own FROM ref must be guarded like the main one."""
        with pytest.raises(ValueError, match="Invalid base image"):
            ImageSpec.from_registry("node:22\nUSER root", pin_digest=False)

    def test_env_key_rejects_injection(self) -> None:
        """An env key with whitespace/newline must not reach the ENV directive."""
        for key in ("A B", "A\nUSER root", "A=x"):
            with pytest.raises(ValueError, match="Invalid env key"):
                ImageSpec.from_registry("base", pin_digest=False).env({key: "x"})

    def test_copy_src_rejects_newline_injection(self) -> None:
        """copy src is a directive sink like dest — must be guarded."""
        with pytest.raises(ValueError, match="Invalid copy src"):
            ImageSpec.from_registry("base", pin_digest=False).copy(
                "app.py\nUSER root", "/app", content_hash="sha256:abc"
            )

    def test_copy_from_stage_src_rejects_newline_injection(self) -> None:
        """copy_from_stage src must be guarded like dest (same directive sink)."""
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        with pytest.raises(ValueError, match="Invalid copy_from_stage src"):
            ImageSpec.from_registry("base", pin_digest=False).copy_from_stage(
                builder, "/dist\nUSER root", "/out"
            )

    def test_validated_fields_reject_empty_string(self) -> None:
        """Every validator rejects the empty string, not just bad characters."""
        with pytest.raises(ValueError, match="non-empty base image reference"):
            ImageSpec.from_registry("", pin_digest=False)
        base = ImageSpec.from_registry("base", pin_digest=False)
        for build in (
            lambda: base.workdir(""),
            lambda: base.user(uid=1000, gid=1000, name=""),
            lambda: base.env({"": "x"}),
            lambda: base.add_python(""),
            lambda: base.copy("", "/app", content_hash="sha256:abc"),
        ):
            with pytest.raises(ValueError, match="cannot be empty"):
                build()

    def test_chown_uid_gid_reject_non_int(self) -> None:
        """A string uid/gid would be interpolated into a shell-form RUN — reject."""
        with pytest.raises(ValueError, match="must be an int"):
            ImageSpec.from_registry("base", pin_digest=False).chown(
                "/data",
                uid="0; touch /pwned",  # type: ignore[arg-type]
                gid=0,
            )

    def test_user_uid_gid_reject_non_int(self) -> None:
        """A string uid flows into RUN useradd, USER, and cache mounts — reject."""
        with pytest.raises(ValueError, match="must be an int"):
            ImageSpec.from_registry("base", pin_digest=False).user(
                uid="1000 && touch /pwned #",  # type: ignore[arg-type]
                gid=1000,
                name="app",
            )

    def test_expose_rejects_non_int_port(self) -> None:
        """A string port would inject a directive after EXPOSE — reject."""
        with pytest.raises(ValueError, match="must be an int"):
            ImageSpec.from_registry("base", pin_digest=False).expose(
                "8080\nUSER root"  # type: ignore[arg-type]
            )

    def test_expose_rejects_bool_port(self) -> None:
        """bool is an int subclass; EXPOSE True is nonsense — reject."""
        with pytest.raises(ValueError, match="must be an int"):
            ImageSpec.from_registry("base", pin_digest=False).expose(
                True  # type: ignore[arg-type]
            )

    def test_entrypoint_comment_escapes_newline(self) -> None:
        """A newline in an exec-form command must not escape the echo comment."""
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .entrypoint(["sh", "-c", "x\nRUN touch /pwned #"])
            .to_dockerfile()
        )
        assert "\nRUN" not in df

    def test_cmd_comment_escapes_newline(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .cmd(["x\nUSER root #"])
            .to_dockerfile()
        )
        assert "\nUSER" not in df

    def test_volume_comment_escapes_newline(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .volume("/data\nRUN touch /pwned #")
            .to_dockerfile()
        )
        assert "\nRUN" not in df

    def test_aur_install_renders_exec_form(self) -> None:
        """aur_install joins packages into one exec-form yay call, sorted."""
        df = (
            ImageSpec.from_registry("archlinux", pin_digest=False)
            .aur_install("foo", "bar")
            .to_dockerfile()
        )
        assert '["yay", "-S", "--noconfirm", "bar", "foo"]' in df

    def test_aur_install_rejects_shell_metacharacters(self) -> None:
        """AUR packages hit validate_package like every other *_install."""
        with pytest.raises(ValueError, match="Invalid package name"):
            ImageSpec.from_registry("archlinux", pin_digest=False).aur_install("foo; touch /pwned")

    def test_package_trailing_newline_rejected(self) -> None:
        """validate_package uses fullmatch — 'pkg\\n' must not slip through."""
        with pytest.raises(ValueError, match="Invalid package name"):
            ImageSpec.from_registry("base", pin_digest=False).apt_install("git\n")

    def test_brew_install(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq")
        df = spec.to_dockerfile()
        assert '["brew", "install", "jq"]' in df

    def test_nvm_install(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).nvm_install("20")
        df = spec.to_dockerfile()
        assert "nvm install 20" in df
        assert "nvm-sh/nvm" in df
        assert "command -v node" in df
        assert "which node" not in df
        assert '\\"$NODE_DIR/node\\"' in df

    def test_npm_install(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).npm_install("typescript")
        df = spec.to_dockerfile()
        assert '["npm", "install", "-g", "typescript"]' in df

    def test_env_value_with_spaces_quoted(self) -> None:
        """ENV values containing spaces are quoted to prevent corruption."""
        spec = ImageSpec.from_registry("base", pin_digest=False).env(
            {"FOO": "hello world", "BAR": "simple"}
        )
        df = spec.to_dockerfile()
        assert 'ENV FOO="hello world"' in df
        assert "ENV BAR=simple" in df

    def test_env_value_with_quote_escaped(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).env({"FOO": 'say "hi"'})
        df = spec.to_dockerfile()
        assert 'ENV FOO="say \\"hi\\""' in df

    def test_apt_install_scopes_debian_frontend_inside_the_run(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).apt_install("git")
        df = spec.to_dockerfile()
        assert "ENV DEBIAN_FRONTEND" not in df
        assert "DEBIAN_FRONTEND=noninteractive" in _single_run(df)[2]

    def test_run_commands_chained_single_run(self) -> None:
        """Multiple run_commands produce a single RUN with && chaining."""
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "echo a", "echo b", "echo c"
        )
        df = spec.to_dockerfile()
        assert "RUN echo a && echo b && echo c" in df
        run_lines = [line for line in df.split("\n") if line.startswith("RUN ")]
        assert len(run_lines) == 1

    @pytest.mark.parametrize(
        ("bad_cmd", "match"),
        [
            ("echo hi\nUSER root", "control characters"),
            ("echo hi\n", "control characters"),
            ("echo hi \\", "trailing backslash"),
            ("echo hi \\   ", "trailing backslash"),
        ],
        ids=["embedded-newline", "trailing-newline", "trailing-backslash", "backslash-spaces"],
    )
    def test_run_commands_rejects_directive_injection_and_line_continuation(
        self, bad_cmd: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ImageSpec.from_registry("base", pin_digest=False).run_commands(bad_cmd)

    def test_run_commands_validates_every_chained_command(self) -> None:
        with pytest.raises(ValueError, match="run_commands command 1"):
            ImageSpec.from_registry("base", pin_digest=False).run_commands(
                "echo ok", "echo bad\nUSER root"
            )

    def test_run_commands_quoted_backslash_renders_with_json_escaped_comment(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands('echo "a\\\\"')
        df = spec.to_dockerfile()
        assert '# run_commands("echo \\"a\\\\\\\\\\"")\n' in df
        assert 'RUN echo "a\\\\"\n' in df

    def test_run_commands_renders_mounts_in_caller_order_before_the_chained_commands(
        self,
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "pip install .",
            "pip check",
            mounts=[
                CacheMount("/var/cache/app", id="team/app", mode="0770"),
                SecretMount("build_token", target="/run/secrets/token", required=True),
            ],
        )

        df = spec.to_dockerfile()

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,id=team/app,mode=0770 "
            "--mount=type=secret,id=build_token,target=/run/secrets/token,required=true "
            "pip install . && pip check"
        ) in df
        assert (
            '# run_commands("pip install .", "pip check") mounts=['
            'CacheMount(target="/var/cache/app", sharing="locked", id="team/app", '
            'mode="0770"), SecretMount(id="build_token", '
            'target="/run/secrets/token", required=True)]'
        ) in df

    def test_run_commands_omits_cache_mounts_from_portable_output(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "echo hi", mounts=[CacheMount("/var/cache/app")]
        )

        df = spec.to_dockerfile(buildkit=False)

        assert "RUN echo hi" in df
        assert "--mount" not in df

    def test_run_commands_secret_mount_requires_buildkit(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "echo hi", mounts=[SecretMount("build_token")]
        )

        with pytest.raises(ValueError, match=r"SecretMount.*requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    def test_pip_install_renders_exec_form(self) -> None:
        """pip_install emits exec-form RUN with a JSON array (no shell)."""
        spec = ImageSpec.from_registry("base", pin_digest=False).pip_install("httpx")
        df = spec.to_dockerfile()
        assert '["pip", "install", "httpx"]' in df
        # No shell-form "pip install httpx" (space-separated) anywhere.
        assert "pip install httpx" not in df

    def test_pip_install_version_specifier_in_exec_form(self) -> None:
        """A PEP 508 specifier is carried verbatim inside the exec JSON array."""
        spec = ImageSpec.from_registry("base", pin_digest=False).pip_install("httpx>=0.27.0")
        df = spec.to_dockerfile()
        assert '["pip", "install", "httpx>=0.27.0"]' in df

    def test_uv_pip_install_sets_env_then_exec(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")
        df = spec.to_dockerfile()
        assert "ENV UV_LINK_MODE=copy" in df
        assert '["uv", "pip", "install", "vllm"]' in df
        assert "UV_LINK_MODE=copy uv pip install" not in df

    def test_pnpm_install_splits_pnpm_bootstrap_and_add(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).pnpm_install("react")
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]'
        ) in df_bk
        assert (
            '["pnpm", "add", "-g", "--store-dir", "/root/.local/share/pnpm/store", '
            '"--config.enable-global-virtual-store=false", "react"]' in df_bk
        )
        assert "--config.global-bin-dir" not in df_bk
        assert 'RUN ["pnpm", "add", "-g", "react"]' in df_plain
        assert "--store-dir" not in df_plain
        assert "--config.enable-global-virtual-store" not in df_plain

    def test_pnpm_install_pins_the_bootstrap_version_in_both_modes(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).pnpm_install(
            "react", pnpm_version="9.12.3"
        )
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]'
        ) in df_bk
        assert 'RUN ["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm@9.12.3"]' in df_plain
        assert '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]' not in df_bk
        assert "--config.global-bin-dir=/opt/pnpm/bin" in df_bk
        assert "--config.global-bin-dir=/opt/pnpm/bin" in df_plain
        assert (
            '"pnpm", "add", "-g", "--config.global-bin-dir=/opt/pnpm/bin", '
            '"--store-dir", "/root/.local/share/pnpm/store", '
            '"--config.enable-global-virtual-store=false", "react"' in df_bk
        )
        assert (
            'RUN ["pnpm", "add", "-g", "--config.global-bin-dir=/opt/pnpm/bin", "react"]'
            in df_plain
        )
        assert "--store-dir" not in df_plain
        assert "--config.enable-global-virtual-store" not in df_plain

    def test_brew_install_setup_shell_then_exec_packages(self) -> None:
        """brew keeps its setup script in shell form; packages use exec form."""
        spec = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq", "yq")
        df = spec.to_dockerfile()
        # Setup script remains shell-form (library code, no user input).
        assert "command -v brew" in df
        # Packages are installed via exec form, after ENV PATH.
        assert "ENV PATH=/home/linuxbrew/.linuxbrew/bin:$PATH" in df
        assert '["brew", "install", "jq", "yq"]' in df
        # No shell-form "brew install jq yq" with the user packages.
        assert "brew install jq yq" not in df

    def test_apk_install_fills_the_buildkit_cache_mount(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).apk_install("git", "curl")
        df = spec.to_dockerfile()
        assert (
            "RUN --mount=type=cache,target=/var/cache/apk,sharing=locked "
            '["apk", "add", "--cache-dir", "/var/cache/apk", "--update-cache", "curl", "git"]'
        ) in df
        assert '["apk", "add", "--no-cache"' not in df

    def test_apk_install_portable_output_stays_uncached(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).apk_install("git", "curl")
        df = spec.to_dockerfile(buildkit=False)
        assert 'RUN ["apk", "add", "--no-cache", "curl", "git"]' in df
        assert "--cache-dir" not in df
        assert "--mount=type=cache" not in df

    def test_gem_install_renders_sorted_exec_form(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).gem_install("rubocop", "bundler")
        df = spec.to_dockerfile()
        assert 'RUN ["gem", "install", "bundler", "rubocop"]' in df
        assert "gem install " not in df

    def test_go_install_renders_sorted_exec_form_and_cache_mount(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).go_install(
            "golang.org/x/tools/gopls@latest",
            "github.com/junegunn/fzf@latest",
        )
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/root/.cache/go-build,sharing=locked "
            '["go", "install", "github.com/junegunn/fzf@latest", '
            '"golang.org/x/tools/gopls@latest"]'
        ) in df_bk
        assert "go install " not in df_bk
        assert (
            'RUN ["go", "install", "github.com/junegunn/fzf@latest", '
            '"golang.org/x/tools/gopls@latest"]'
        ) in df_plain
        assert "--mount=" not in df_plain

    def test_yarn_install_bootstraps_yarn_and_renders_sorted_exec_form(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).yarn_install("prettier", "eslint")
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "yarn"]'
        ) in df_bk
        assert (
            "RUN --mount=type=cache,target=/root/.cache/yarn,sharing=locked "
            '["yarn", "global", "add", "eslint", "prettier"]'
        ) in df_bk
        assert "yarn global add " not in df_bk
        assert 'RUN ["npm", "install", "-g", "yarn"]' in df_plain
        assert 'RUN ["yarn", "global", "add", "eslint", "prettier"]' in df_plain
        assert "--mount=" not in df_plain

    def test_yarn_install_pins_the_bootstrap_version_in_both_modes(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).yarn_install(
            "eslint", yarn_version="1.22.22"
        )
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/root/.npm,sharing=locked "
            '["npm", "install", "-g", "yarn@1.22.22"]'
        ) in df_bk
        assert 'RUN ["npm", "install", "-g", "yarn@1.22.22"]' in df_plain
        assert '["npm", "install", "-g", "yarn"]' not in df_bk
        assert 'RUN ["yarn", "global", "add", "eslint"]' in df_plain

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    @pytest.mark.parametrize("manager", ["pnpm", "yarn"])
    def test_unpinned_js_manager_renders_the_full_dockerfile(
        self, manager: str, buildkit: bool
    ) -> None:
        package = "react" if manager == "pnpm" else "eslint"
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), f"{manager}_install")(
            package
        )

        header = "# syntax=docker/dockerfile:1.7\n" if buildkit else ""
        mount = (
            "--mount=type=cache,target=/root/.local/share/pnpm/store,sharing=locked "
            if manager == "pnpm" and buildkit
            else (
                "--mount=type=cache,target=/root/.cache/yarn,sharing=locked "
                if manager == "yarn" and buildkit
                else ""
            )
        )
        setup = (
            "ENV PNPM_HOME=/opt/pnpm\nENV PATH=/opt/pnpm/bin:$PATH\n" if manager == "pnpm" else ""
        )
        bootstrap_mount = "--mount=type=cache,target=/root/.npm,sharing=locked " if buildkit else ""
        bootstrap = (
            '["npm", "install", "-g", "--no-fund", "--no-audit", "pnpm"]'
            if manager == "pnpm"
            else '["npm", "install", "-g", "yarn"]'
        )
        if manager == "pnpm":
            add = (
                f'["pnpm", "add", "-g", "--store-dir", "/root/.local/share/pnpm/store", '
                f'"--config.enable-global-virtual-store=false", "{package}"]'
                if buildkit
                else f'["pnpm", "add", "-g", "{package}"]'
            )
        else:
            add = f'["yarn", "global", "add", "{package}"]'
        assert spec.to_dockerfile(buildkit=buildkit) == (
            f'{header}FROM base\n\n# {manager}_install("{package}")\n'
            f"RUN {bootstrap_mount}{bootstrap}\n"
            f"{setup}RUN {mount}{add}\n"
        )

    def test_cargo_install_renders_sorted_exec_form_and_cache_mounts(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).cargo_install("ripgrep", "fd-find")
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert (
            "RUN --mount=type=cache,target=/opt/cargo/registry,sharing=locked "
            "--mount=type=cache,target=/opt/cargo/git,sharing=locked "
            '["cargo", "install", "fd-find", "ripgrep"]'
        ) in df_bk
        assert "cargo install " not in df_bk
        assert 'RUN ["cargo", "install", "fd-find", "ripgrep"]' in df_plain
        assert "--mount=" not in df_plain

    def test_nvm_install_uses_scoped_pipefail_without_mutating_shell(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).nvm_install("22")
        df = spec.to_dockerfile()
        assert 'RUN ["/bin/bash", "-o", "pipefail", "-c",' in df
        assert "SHELL [" not in df

    def test_rust_install_uses_scoped_pipefail_without_mutating_shell(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).rust_install()
        df = spec.to_dockerfile()
        assert 'RUN ["/bin/bash", "-o", "pipefail", "-c",' in df
        assert "SHELL [" not in df

    def test_brew_install_uses_scoped_pipefail_without_mutating_shell(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).brew_install("jq")
        df = spec.to_dockerfile()
        assert 'RUN ["/bin/bash", "-o", "pipefail", "-c",' in df
        assert "SHELL [" not in df


_SHADOW_DISTROS: tuple[DistroName, ...] = ("debian", "rhel", "fedora", "arch", "opensuse")
_BUSYBOX_DISTROS: tuple[DistroName, ...] = ("alpine", "busybox")


def _passwd_check(comparisons: str) -> str:
    """Expected pure-POSIX ``/etc/passwd`` idempotency check for user ``app``."""
    return (
        '(while IFS=: read -r n _ u g _ h s || [ -n "$n" ]; do '
        '[ "$n" = "app" ] && [ "$u" = "1000" ] && [ "$g" = "1000" ] '
        f"{comparisons} && exit 0; done < /etc/passwd; exit 1)"
    )


def _user_creation_line(dockerfile: str) -> str:
    """Return the single RUN instruction that creates the account."""
    lines = [
        line
        for line in dockerfile.splitlines()
        if line.startswith("RUN ") and ("useradd" in line or "adduser" in line)
    ]
    assert len(lines) == 1, lines
    return lines[0]


_HARDENED_USER_CASES = [
    pytest.param(
        True,
        None,
        "/usr/sbin/nologin",
        _passwd_check(
            '&& [ "$h" = "/home/app" ] && [ "$s" = "/usr/sbin/nologin" ] && [ -d "/home/app" ]'
        ),
        "mkdir -p /home && useradd -u 1000 -g 1000 -m -d /home/app -s /usr/sbin/nologin app "
        "&& [ -d /home/app ] && chown 1000:1000 /home/app",
        "mkdir -p /home && adduser -u 1000 -G app -D -h /home/app -s /usr/sbin/nologin app "
        "&& [ -d /home/app ] && chown 1000:1000 /home/app",
        '# user(uid=1000, gid=1000, name="app", shell="/usr/sbin/nologin")',
        id="create-home-default-shell",
    ),
    pytest.param(
        True,
        "/var/lib/app",
        None,
        _passwd_check('&& [ "$h" = "/var/lib/app" ] && [ -d "/var/lib/app" ]'),
        "mkdir -p /var/lib && useradd -u 1000 -g 1000 -m -d /var/lib/app app "
        "&& [ -d /var/lib/app ] && chown 1000:1000 /var/lib/app",
        "mkdir -p /var/lib && adduser -u 1000 -G app -D -h /var/lib/app app "
        "&& [ -d /var/lib/app ] && chown 1000:1000 /var/lib/app",
        '# user(uid=1000, gid=1000, name="app", home="/var/lib/app")',
        id="custom-home",
    ),
    pytest.param(
        True,
        "/srv/app/data",
        None,
        _passwd_check('&& [ "$h" = "/srv/app/data" ] && [ -d "/srv/app/data" ]'),
        "mkdir -p /srv/app && useradd -u 1000 -g 1000 -m -d /srv/app/data app "
        "&& [ -d /srv/app/data ] && chown 1000:1000 /srv/app/data",
        "mkdir -p /srv/app && adduser -u 1000 -G app -D -h /srv/app/data app "
        "&& [ -d /srv/app/data ] && chown 1000:1000 /srv/app/data",
        '# user(uid=1000, gid=1000, name="app", home="/srv/app/data")',
        id="nested-custom-home",
    ),
    pytest.param(
        True,
        "/var/lib/app",
        "/usr/sbin/nologin",
        _passwd_check(
            '&& [ "$h" = "/var/lib/app" ] && [ "$s" = "/usr/sbin/nologin" ] '
            '&& [ -d "/var/lib/app" ]'
        ),
        "mkdir -p /var/lib && useradd -u 1000 -g 1000 -m -d /var/lib/app -s /usr/sbin/nologin app "
        "&& [ -d /var/lib/app ] && chown 1000:1000 /var/lib/app",
        "mkdir -p /var/lib && adduser -u 1000 -G app -D -h /var/lib/app -s /usr/sbin/nologin app "
        "&& [ -d /var/lib/app ] && chown 1000:1000 /var/lib/app",
        '# user(uid=1000, gid=1000, name="app", home="/var/lib/app", shell="/usr/sbin/nologin")',
        id="custom-home-nologin",
    ),
    pytest.param(
        False,
        None,
        None,
        _passwd_check('&& [ "$h" = "/home/app" ]'),
        "useradd -u 1000 -g 1000 -M -d /home/app app",
        "adduser -u 1000 -G app -D -H -h /home/app app",
        '# user(uid=1000, gid=1000, name="app", create_home=False)',
        id="no-home",
    ),
    pytest.param(
        False,
        None,
        "/usr/sbin/nologin",
        _passwd_check('&& [ "$h" = "/home/app" ] && [ "$s" = "/usr/sbin/nologin" ]'),
        "useradd -u 1000 -g 1000 -M -d /home/app -s /usr/sbin/nologin app",
        "adduser -u 1000 -G app -D -H -h /home/app -s /usr/sbin/nologin app",
        '# user(uid=1000, gid=1000, name="app", create_home=False, shell="/usr/sbin/nologin")',
        id="no-home-nologin",
    ),
    pytest.param(
        False,
        "/nonexistent",
        None,
        _passwd_check('&& [ "$h" = "/nonexistent" ]'),
        "useradd -u 1000 -g 1000 -M -d /nonexistent app",
        "adduser -u 1000 -G app -D -H -h /nonexistent app",
        '# user(uid=1000, gid=1000, name="app", create_home=False, home="/nonexistent")',
        id="no-create-nonexistent-home",
    ),
    pytest.param(
        False,
        "/nonexistent",
        "/usr/sbin/nologin",
        _passwd_check('&& [ "$h" = "/nonexistent" ] && [ "$s" = "/usr/sbin/nologin" ]'),
        "useradd -u 1000 -g 1000 -M -d /nonexistent -s /usr/sbin/nologin app",
        "adduser -u 1000 -G app -D -H -h /nonexistent -s /usr/sbin/nologin app",
        '# user(uid=1000, gid=1000, name="app", create_home=False, '
        'home="/nonexistent", shell="/usr/sbin/nologin")',
        id="hardened",
    ),
]


def _run_passwd_check(
    passwd_path: Path,
    *,
    name: str = "app",
    uid: int = 1000,
    gid: int = 1000,
    home: str,
    shell: str | None,
    create_home: bool,
) -> subprocess.CompletedProcess[str]:
    command = build_user_exists_check(
        name=name,
        uid=uid,
        gid=gid,
        home=home,
        shell=shell,
        create_home=create_home,
    ).replace("/etc/passwd", shlex.quote(str(passwd_path)))
    return subprocess.run(  # noqa: S603  # fixed executable; the generated command is the behavior under test
        ["/bin/sh", "-c", command],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def _run_group_check(
    group_path: Path, *, name: str = "app", gid: int = 999
) -> subprocess.CompletedProcess[str]:
    command = build_group_exists_check(name=name, gid=gid).replace(
        "/etc/group", shlex.quote(str(group_path))
    )
    return subprocess.run(  # noqa: S603  # fixed executable; the generated command is the behavior under test
        ["/bin/sh", "-c", command],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )


def _localize_account_files(command: str, *, group_path: Path, passwd_path: Path) -> str:
    """Redirect ``/etc/group`` and ``/etc/passwd`` reads to test fixtures, failing loudly if absent."""
    assert "/etc/group" in command
    assert "/etc/passwd" in command
    return command.replace("/etc/group", shlex.quote(str(group_path))).replace(
        "/etc/passwd", shlex.quote(str(passwd_path))
    )


class TestHardenedUserRendering:
    def test_passwd_check_accepts_exact_final_record_without_newline(self, tmp_path: Path) -> None:
        home = tmp_path / "home"
        passwd_path = tmp_path / "passwd"
        passwd_path.write_text(
            f"root:x:0:0::/root:/bin/sh\napp:x:1000:1000::{home}:/usr/sbin/nologin"
        )

        result = _run_passwd_check(  # noqa: S604  # login-shell path, not subprocess shell=True
            passwd_path,
            home=str(home),
            shell="/usr/sbin/nologin",
            create_home=False,
        )

        assert result.returncode == 0, result.stderr

    @pytest.mark.parametrize(
        ("field", "recorded_value"),
        [
            pytest.param("name", "other", id="name"),
            pytest.param("uid", "1001", id="uid"),
            pytest.param("gid", "1001", id="gid"),
            pytest.param("home", "/srv/other", id="home"),
            pytest.param("shell", "/bin/sh", id="shell"),
        ],
    )
    def test_passwd_check_rejects_each_account_field_mismatch(
        self, tmp_path: Path, field: str, recorded_value: str
    ) -> None:
        home = tmp_path / "home"
        expected = {
            "name": "app",
            "password": "x",
            "uid": "1000",
            "gid": "1000",
            "gecos": "",
            "home": str(home),
            "shell": "/usr/sbin/nologin",
        }
        recorded = {**expected, field: recorded_value}
        passwd_path = tmp_path / "passwd"
        passwd_path.write_text(":".join(recorded.values()) + "\n")

        result = _run_passwd_check(  # noqa: S604  # login-shell path, not subprocess shell=True
            passwd_path,
            home=str(home),
            shell="/usr/sbin/nologin",
            create_home=False,
        )

        assert result.returncode == 1, result.stderr

    def test_passwd_check_requires_home_directory_only_when_creating_home(
        self, tmp_path: Path
    ) -> None:
        home = tmp_path / "home"
        passwd_path = tmp_path / "passwd"
        passwd_path.write_text(f"app:x:1000:1000::{home}:/bin/sh\n")

        without_home = _run_passwd_check(passwd_path, home=str(home), shell=None, create_home=False)
        missing_home = _run_passwd_check(passwd_path, home=str(home), shell=None, create_home=True)
        home.mkdir()
        existing_home = _run_passwd_check(passwd_path, home=str(home), shell=None, create_home=True)

        assert without_home.returncode == 0, without_home.stderr
        assert missing_home.returncode == 1, missing_home.stderr
        assert existing_home.returncode == 0, existing_home.stderr

    @pytest.mark.parametrize(
        (
            "create_home",
            "home",
            "shell",
            "passwd_check",
            "shadow_command",
            "busybox_command",
            "comment",
        ),
        _HARDENED_USER_CASES,
    )
    def test_custom_options_render_an_idempotent_check_and_distro_commands(
        self,
        create_home: bool,
        home: str | None,
        shell: str | None,
        passwd_check: str,
        shadow_command: str,
        busybox_command: str,
        comment: str,
    ) -> None:
        for distro in (*_SHADOW_DISTROS, *_BUSYBOX_DISTROS):
            spec = ImageSpec.from_registry("base", pin_digest=False, distro=distro).user(
                uid=1000,
                gid=1000,
                name="app",
                create_home=create_home,
                home=home,
                shell=shell,
            )
            dockerfile = spec.to_dockerfile()
            creation_line = _user_creation_line(dockerfile)
            create_command = busybox_command if distro in _BUSYBOX_DISTROS else shadow_command

            assert creation_line.startswith("RUN if ! (while IFS=: read -r n _ g _"), distro
            assert creation_line.endswith(f"&& if ! {passwd_check}; then {create_command}; fi"), (
                distro
            )
            assert "$(id -u app 2>/dev/null)" not in creation_line, distro
            assert comment in dockerfile, distro
            assert "USER 1000:1000" in dockerfile, distro

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    def test_default_options_keep_the_legacy_creation_template(self, distro: DistroName) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False, distro=distro).user(
            uid=1000, gid=1000, name="app"
        )
        dockerfile = spec.to_dockerfile()
        creation_line = _user_creation_line(dockerfile)
        create_command = (
            "adduser -u 1000 -G app -D -h /home/app app"
            if distro in _BUSYBOX_DISTROS
            else "useradd -u 1000 -g 1000 -m -d /home/app app"
        )

        assert '# user(uid=1000, gid=1000, name="app")' in dockerfile
        assert "create_home" not in dockerfile
        assert 'if ! { [ "$(id -u app 2>/dev/null)" = "1000" ]' in creation_line
        assert creation_line.endswith(f"then {create_command}; fi")

    def test_alpine_flag_selects_busybox_templates_for_custom_options(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).user(
            uid=1000, gid=1000, name="app", alpine=True, create_home=False
        )

        creation_line = _user_creation_line(spec.to_dockerfile())

        assert creation_line.endswith("then adduser -u 1000 -G app -D -H -h /home/app app; fi")


class TestSystemUserRendering:
    @pytest.mark.parametrize(
        ("distro", "group_command", "user_command"),
        [
            pytest.param(
                "debian",
                "groupadd -r -g 999 app",
                "useradd -r -u 999 -g 999 -m -d /home/app app",
                id="debian",
            ),
            pytest.param(
                "rhel",
                "groupadd -r -g 999 app",
                "useradd -r -u 999 -g 999 -m -d /home/app app",
                id="rhel",
            ),
            pytest.param(
                "fedora",
                "groupadd -r -g 999 app",
                "useradd -r -u 999 -g 999 -m -d /home/app app",
                id="fedora",
            ),
            pytest.param(
                "arch",
                "groupadd -r -g 999 app",
                "useradd -r -u 999 -g 999 -m -d /home/app app",
                id="arch",
            ),
            pytest.param(
                "opensuse",
                "groupadd -r -g 999 app",
                "useradd -r -u 999 -g 999 -m -d /home/app app",
                id="opensuse",
            ),
            pytest.param(
                "alpine",
                "addgroup -S -g 999 app",
                "adduser -S -u 999 -G app -D -h /home/app app",
                id="alpine",
            ),
            pytest.param(
                "busybox",
                "addgroup -S -g 999 app",
                "adduser -S -u 999 -G app -D -h /home/app app",
                id="busybox",
            ),
        ],
    )
    def test_system_account_renders_distro_creation_commands(
        self, distro: DistroName, group_command: str, user_command: str
    ) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro=distro)
            .user(uid=999, gid=999, name="app", system=True)
            .to_dockerfile()
        )
        creation_line = _user_creation_line(dockerfile)

        assert creation_line.startswith("RUN if ! (while IFS=: read -r n _ g _")
        assert group_command in creation_line
        assert user_command in creation_line
        assert '# user(uid=999, gid=999, name="app", system=True)' in dockerfile
        assert "USER 999:999" in dockerfile
        assert "|| true" not in creation_line
        assert " | " not in creation_line

    @pytest.mark.parametrize(
        ("create_home", "home", "shell", "shadow_user", "busybox_user"),
        [
            pytest.param(
                True,
                "/var/lib/app",
                "/usr/sbin/nologin",
                "useradd -r -u 999 -g 999 -m -d /var/lib/app -s /usr/sbin/nologin app",
                "adduser -S -u 999 -G app -D -h /var/lib/app -s /usr/sbin/nologin app",
                id="custom-home-and-shell",
            ),
            pytest.param(
                False,
                "/nonexistent",
                None,
                "useradd -r -u 999 -g 999 -M -d /nonexistent app",
                "adduser -S -u 999 -G app -D -H -h /nonexistent app",
                id="no-create-home",
            ),
        ],
    )
    def test_system_account_honours_home_and_shell_options(
        self,
        create_home: bool,
        home: str,
        shell: str | None,
        shadow_user: str,
        busybox_user: str,
    ) -> None:
        for distro in (*_SHADOW_DISTROS, *_BUSYBOX_DISTROS):
            dockerfile = (
                ImageSpec.from_registry("base", pin_digest=False, distro=distro)
                .user(
                    uid=999,
                    gid=999,
                    name="app",
                    system=True,
                    create_home=create_home,
                    home=home,
                    shell=shell,
                )
                .to_dockerfile()
            )
            creation_line = _user_creation_line(dockerfile)
            create_command = busybox_user if distro in _BUSYBOX_DISTROS else shadow_user

            if create_home:
                assert (
                    f"mkdir -p /var/lib && {create_command} "
                    "&& [ -d /var/lib/app ] && chown 999:999 /var/lib/app; fi" in creation_line
                ), distro
            else:
                assert f"; then {create_command}; fi" in creation_line, distro
                assert "mkdir -p" not in creation_line, distro
                assert "chown" not in creation_line, distro

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    def test_deferred_system_account_creation_does_not_switch_user(
        self, distro: DistroName
    ) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro=distro)
            .user(uid=999, gid=999, name="app", system=True, switch=False)
            .to_dockerfile()
        )

        assert '# user(uid=999, gid=999, name="app", switch=False, system=True)' in dockerfile
        assert "USER 999:999" not in dockerfile

    def test_alpine_flag_and_inferred_distro_render_busybox_system_commands(self) -> None:
        flagged = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).user(
            uid=999, gid=999, name="app", alpine=True, system=True
        )
        inferred = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("ca-certificates")
            .user(uid=999, gid=999, name="app", system=True)
        )

        for spec in (flagged, inferred):
            creation_line = _user_creation_line(spec.to_dockerfile())
            assert "addgroup -S -g 999 app" in creation_line
            assert "adduser -S -u 999 -G app -D -h /home/app app" in creation_line
            assert "groupadd" not in creation_line

    def test_alpine_base_without_alpine_selection_renders_shadow_utils(self) -> None:
        """The BusyBox spelling needs an explicit or inferred Alpine profile, not the image name."""
        dockerfile = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .user(uid=999, gid=999, name="app", system=True)
            .to_dockerfile()
        )

        creation_line = _user_creation_line(dockerfile)
        assert "groupadd -r -g 999 app" in creation_line
        assert "useradd -r -u 999 -g 999 -m -d /home/app app" in creation_line
        assert "addgroup" not in creation_line

    @pytest.mark.parametrize(
        ("profile_kwargs", "create_home", "missing_fields"),
        [
            pytest.param(
                {},
                True,
                (
                    "group_add_cmd",
                    "user_add_create_home_cmd",
                    "system_flag",
                ),
                id="legacy-only-profile-create-home",
            ),
            pytest.param(
                {},
                False,
                (
                    "group_add_cmd",
                    "user_add_no_create_home_cmd",
                    "system_flag",
                ),
                id="legacy-only-profile-no-create-home",
            ),
            pytest.param(
                {
                    "group_add_cmd": "custom-groupadd{system_arg} -g {gid} {name}",
                    "user_add_no_create_home_cmd": (
                        "custom-useradd{system_arg} -u {uid} -g {gid} -M {name}"
                    ),
                },
                False,
                ("system_flag",),
                id="missing-system-flag",
            ),
        ],
    )
    def test_custom_profile_without_system_templates_fails_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        profile_kwargs: dict[str, str],
        create_home: bool,
        missing_fields: tuple[str, ...],
    ) -> None:
        from containerspec.distros import DISTRO_PROFILES, DistroProfile

        monkeypatch.setitem(
            DISTRO_PROFILES,
            "customos",
            DistroProfile(
                group_add="custom-groupadd {gid} {name}",
                user_add="custom-useradd {uid} {gid} {name}",
                ensure_curl=None,
                **profile_kwargs,
            ),
        )
        base = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        )

        assert (
            "custom-useradd 999 999 app" in base.user(uid=999, gid=999, name="app").to_dockerfile()
        )

        with pytest.raises(SpecValidationError) as excinfo:
            base.user(
                uid=999, gid=999, name="app", system=True, create_home=create_home
            ).to_dockerfile()

        message = str(excinfo.value)
        assert "'customos'" in message
        assert "missing" in message
        for field in missing_fields:
            assert field in message

    def test_group_existence_check_matches_only_the_same_name_and_gid(self, tmp_path: Path) -> None:
        group_path = tmp_path / "group"

        group_path.write_text("root:x:0:\napp:x:999:")
        exact = _run_group_check(group_path)

        group_path.write_text("root:x:0:\napp:x:1000:\n")
        wrong_gid = _run_group_check(group_path)

        group_path.write_text("root:x:0:\nother:x:999:\n")
        wrong_name = _run_group_check(group_path)

        assert exact.returncode == 0, exact.stderr
        assert wrong_gid.returncode == 1, wrong_gid.stderr
        assert wrong_name.returncode == 1, wrong_name.stderr

    def test_system_account_creation_is_idempotent_when_replayed(self, tmp_path: Path) -> None:
        group_path = tmp_path / "group"
        passwd_path = tmp_path / "passwd"
        calls_path = tmp_path / "calls"
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        group_path.write_text("root:x:0:\n")
        passwd_path.write_text("root:x:0:0::/root:/bin/sh\n")

        for command, record, target_var in (
            ("groupadd", "app:x:999:", "GROUP_FILE"),
            ("useradd", "app:x:999:999::/nonexistent:/bin/sh", "PASSWD_FILE"),
        ):
            tool = bin_dir / command
            tool.write_text(
                "#!/bin/sh\n"
                f'printf \'%s\\n\' "{command} $*" >> "$ACCOUNT_CALLS"\n'
                f"printf '%s\\n' '{record}' >> \"${target_var}\"\n"
            )
            tool.chmod(0o755)

        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro="debian")
            .user(
                uid=999,
                gid=999,
                name="app",
                system=True,
                create_home=False,
                home="/nonexistent",
            )
            .to_dockerfile()
        )
        command = _localize_account_files(
            _user_creation_line(dockerfile).removeprefix("RUN "),
            group_path=group_path,
            passwd_path=passwd_path,
        )
        env = {
            "PATH": str(bin_dir),
            "ACCOUNT_CALLS": str(calls_path),
            "GROUP_FILE": str(group_path),
            "PASSWD_FILE": str(passwd_path),
        }

        for _ in range(2):
            result = subprocess.run(  # noqa: S603  # fixed executable; the rendered script is under test
                ["/bin/sh", "-c", command],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
                env=env,
            )
            assert result.returncode == 0, result.stderr

        assert calls_path.read_text().splitlines() == [
            "groupadd -r -g 999 app",
            "useradd -r -u 999 -g 999 -M -d /nonexistent app",
        ]

    def test_system_account_creation_failure_aborts_before_home_chown(self, tmp_path: Path) -> None:
        harness = _reuse_harness(tmp_path)
        spec = ImageSpec.from_registry("base", pin_digest=False, distro="debian").user(
            uid=1000, gid=1000, name="app", home=str(harness.account_home), system=True
        )
        harness = replace(harness, script=_user_creation_line(spec.to_dockerfile()))
        tool = harness.workdir / "bin" / "useradd"
        tool.write_text(
            "#!/bin/sh\n"
            'printf \'%s\\n\' "${0##*/} $*" >> "$ACCOUNT_CALLS"\n'
            "printf 'account tool failed\\n' >&2\nexit 23\n"
        )
        tool.chmod(0o755)

        result = harness.run(passwd=_ROOT_PASSWD, group=_ROOT_GROUP)

        assert result.returncode == 23
        assert "account tool failed" in result.stderr
        assert result.calls == (
            "groupadd -r -g 1000 app",
            f"useradd -r -u 1000 -g 1000 -m -d {harness.account_home} app",
        )
        assert not harness.account_home.exists()


_REUSE_USERADD_SHIM = """
home=""
create=0
previous=""
for argument in "$@"; do
    if [ "$previous" = "-d" ]; then home="$argument"; fi
    if [ "$argument" = "-m" ]; then create=1; fi
    if [ "$argument" = "-M" ]; then create=0; fi
    previous="$argument"
done
if [ "$create" = "1" ] && [ -n "$home" ]; then mkdir -p "$home" || exit 1; fi
exit 0
"""

_REUSE_ADDUSER_SHIM = """
home=""
create=1
previous=""
for argument in "$@"; do
    if [ "$previous" = "-h" ]; then home="$argument"; fi
    if [ "$argument" = "-H" ]; then create=0; fi
    previous="$argument"
done
if [ "$create" = "1" ] && [ -n "$home" ]; then mkdir -p "$home" || exit 1; fi
exit 0
"""


def _write_reuse_account_shims(bin_dir: Path) -> None:
    """Fake account tools that record argv and create the home their flags request."""
    record = 'printf \'%s\\n\' "${0##*/} $*" >> "$ACCOUNT_CALLS"\n'
    shims = {
        "groupadd": "exit 0\n",
        "addgroup": "exit 0\n",
        "chown": "exit 0\n",
        "useradd": _REUSE_USERADD_SHIM,
        "adduser": _REUSE_ADDUSER_SHIM,
    }
    bin_dir.mkdir()
    for name, body in shims.items():
        tool = bin_dir / name
        tool.write_text(f"#!/bin/sh\n{record}{body}")
        tool.chmod(0o755)


class _ReuseRun(NamedTuple):
    returncode: int
    stdout: str
    stderr: str
    calls: tuple[str, ...]


@dataclass(frozen=True)
class _ReuseHarness:
    """A rendered reuse ``RUN`` line plus fake account tools and writable home."""

    script: str
    workdir: Path
    calls_path: Path
    env: dict[str, str]
    account_home: Path

    def run(
        self,
        *,
        passwd: str | None,
        group: str | None,
        runner: tuple[str, ...] = ("/bin/sh", "-c"),
    ) -> _ReuseRun:
        passwd_path = self.workdir / "passwd"
        group_path = self.workdir / "group"
        if passwd is None:
            passwd_path.unlink(missing_ok=True)
        else:
            passwd_path.write_text(passwd)
        if group is None:
            group_path.unlink(missing_ok=True)
        else:
            group_path.write_text(group)
        self.calls_path.unlink(missing_ok=True)
        command = _localize_account_files(
            self.script.removeprefix("RUN "),
            group_path=group_path,
            passwd_path=passwd_path,
        )
        completed = subprocess.run(  # noqa: S603  # fixed executable; the rendered script is under test
            (*runner, command),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
            env=self.env,
        )
        calls = self.calls_path.read_text().splitlines() if self.calls_path.exists() else []
        return _ReuseRun(completed.returncode, completed.stdout, completed.stderr, tuple(calls))


def _reuse_harness(
    tmp_path: Path,
    *,
    distro: DistroName = "debian",
    uid: int = 1000,
    gid: int = 1000,
    name: str = "app",
    home: str | None = None,
    shell: str | None = None,
    create_home: bool = True,
    system: bool = False,
) -> _ReuseHarness:
    """Render a reuse spec and prepare fake account tools around a writable home."""
    workdir = tmp_path / "reuse"
    workdir.mkdir()
    account_home = Path(home) if home is not None else workdir / "srv" / "app"
    bin_dir = workdir / "bin"
    _write_reuse_account_shims(bin_dir)
    calls_path = workdir / "calls"
    spec = ImageSpec.from_registry("base", pin_digest=False, distro=distro).user(
        uid=uid,
        gid=gid,
        name=name,
        home=str(account_home),
        shell=shell,
        create_home=create_home,
        system=system,
        on_conflict="reuse",
    )
    script = _user_creation_line(spec.to_dockerfile())
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "ACCOUNT_CALLS": str(calls_path),
    }
    return _ReuseHarness(script, workdir, calls_path, env, account_home)


_ROOT_PASSWD = "root:x:0:0::/root:/bin/sh\n"
_ROOT_GROUP = "root:x:0:\n"


class TestReusableUserRendering:
    """``on_conflict="reuse"`` renders a fail-closed dual-namespace preflight."""

    def test_direct_reuse_renders_comment_user_directive_and_home(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro="debian")
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .to_dockerfile()
        )

        run_line = _user_creation_line(dockerfile)
        assert '# user(uid=1000, gid=1000, name="app", on_conflict="reuse")' in dockerfile
        assert "USER 1000:1000" in dockerfile
        assert "ENV HOME=/home/app" in dockerfile
        assert "useradd -u 1000 -g 1000 -m -d /home/app app" in run_line
        assert "|| true" not in run_line
        assert "getent" not in run_line
        assert " | " not in run_line

    def test_active_env_home_is_not_overridden(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"HOME": "/srv/app"})
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .to_dockerfile()
        )

        assert dockerfile.count("ENV HOME=") == 1
        assert "ENV HOME=/srv/app" in dockerfile

    def test_deferred_reuse_emits_no_user_or_home(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse", switch=False)
            .to_dockerfile()
        )

        assert "# user(" in dockerfile
        assert 'switch=False, on_conflict="reuse")' in dockerfile
        assert "USER 1000:1000" not in dockerfile
        assert "ENV HOME" not in dockerfile

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    @pytest.mark.parametrize(
        ("system", "create_home"),
        [(False, True), (False, False), (True, True), (True, False)],
        ids=["regular-home", "regular-nohome", "system-home", "system-nohome"],
    )
    def test_creates_the_missing_account(
        self, tmp_path: Path, distro: DistroName, system: bool, create_home: bool
    ) -> None:
        harness = _reuse_harness(tmp_path, distro=distro, system=system, create_home=create_home)
        shadow = distro in _SHADOW_DISTROS
        system_arg = (" -r" if shadow else " -S") if system else ""
        group_cmd = f"{'groupadd' if shadow else 'addgroup'}{system_arg} -g 1000 app"
        if shadow:
            home_flag = "-m" if create_home else "-M"
            user_cmd = (
                f"useradd{system_arg} -u 1000 -g 1000 {home_flag} -d {harness.account_home} app"
            )
        else:
            no_home_flag = "" if create_home else " -H"
            user_cmd = (
                f"adduser{system_arg} -u 1000 -G app -D{no_home_flag} -h {harness.account_home} app"
            )

        result = harness.run(passwd=_ROOT_PASSWD, group=_ROOT_GROUP)

        assert result.returncode == 0, result.stderr
        expected_calls = [group_cmd, user_cmd]
        if create_home:
            expected_calls.append(f"chown 1000:1000 {harness.account_home}")
        assert list(result.calls) == expected_calls
        assert harness.account_home.is_dir() == create_home

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    def test_creates_the_missing_account_with_a_custom_shell(
        self, tmp_path: Path, distro: DistroName
    ) -> None:
        harness = _reuse_harness(  # noqa: S604  # login-shell path, not a subprocess shell
            tmp_path,
            distro=distro,
            shell="/usr/sbin/nologin",
            create_home=False,
        )

        result = harness.run(passwd=_ROOT_PASSWD, group=_ROOT_GROUP)

        assert result.returncode == 0, result.stderr
        assert len(result.calls) == 2
        assert " -s /usr/sbin/nologin " in result.calls[1]

    @pytest.mark.parametrize("failing_tool", ["groupadd", "useradd"])
    def test_account_creation_tool_failure_aborts_the_setup(
        self, tmp_path: Path, failing_tool: str
    ) -> None:
        harness = _reuse_harness(tmp_path)
        tool = harness.workdir / "bin" / failing_tool
        tool.write_text(
            "#!/bin/sh\n"
            'printf \'%s\\n\' "${0##*/} $*" >> "$ACCOUNT_CALLS"\n'
            "printf 'account tool failed\\n' >&2\nexit 23\n"
        )
        tool.chmod(0o755)

        result = harness.run(passwd=_ROOT_PASSWD, group=_ROOT_GROUP)

        expected_calls = ("groupadd -g 1000 app",)
        if failing_tool == "useradd":
            expected_calls += (f"useradd -u 1000 -g 1000 -m -d {harness.account_home} app",)
        assert result.returncode == 23
        assert "account tool failed" in result.stderr
        assert result.calls == expected_calls
        assert not harness.account_home.exists()

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    def test_reuses_a_group_by_id_and_captures_its_actual_name(
        self, tmp_path: Path, distro: DistroName
    ) -> None:
        harness = _reuse_harness(tmp_path, distro=distro, create_home=False)

        result = harness.run(
            passwd=_ROOT_PASSWD,
            group="root:x:0:\nusers:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        assert len(result.calls) == 1, result.calls
        if distro in _BUSYBOX_DISTROS:
            assert result.calls[0] == (
                f"adduser -u 1000 -G users -D -H -h {harness.account_home} app"
            )
        else:
            assert result.calls[0] == (f"useradd -u 1000 -g 1000 -M -d {harness.account_home} app")

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    @pytest.mark.parametrize("existing_name", ["app", "ubuntu"])
    @pytest.mark.parametrize("create_home", [True, False], ids=["home", "nohome"])
    def test_reuses_an_existing_account_without_mutating_it(
        self, tmp_path: Path, distro: DistroName, existing_name: str, create_home: bool
    ) -> None:
        harness = _reuse_harness(tmp_path, distro=distro, create_home=create_home)

        result = harness.run(
            passwd=(f"{_ROOT_PASSWD}{existing_name}:x:1000:1000::{harness.account_home}:/bin/sh\n"),
            group=f"root:x:0:\n{existing_name}:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        if create_home:
            assert list(result.calls) == [f"chown 1000:1000 {harness.account_home}"]
        else:
            assert result.calls == ()

    def test_reuse_home_side_effect_is_a_non_recursive_chown(self, tmp_path: Path) -> None:
        harness = _reuse_harness(tmp_path)
        (harness.account_home / "cache").mkdir(parents=True)

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::{harness.account_home}:/bin/sh\n",
            group="root:x:0:\napp:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        assert list(result.calls) == [f"chown 1000:1000 {harness.account_home}"]

    def test_existing_shell_is_preserved_when_none_is_requested(self, tmp_path: Path) -> None:
        harness = _reuse_harness(tmp_path, create_home=False)

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/bin/bash\n",
            group="root:x:0:\napp:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        assert result.calls == ()

    def test_explicit_matching_shell_reuses_the_account(self, tmp_path: Path) -> None:
        harness = _reuse_harness(  # noqa: S604  # login-shell path, not a subprocess shell
            tmp_path,
            shell="/usr/sbin/nologin",
            create_home=False,
        )

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/usr/sbin/nologin\n",
            group="root:x:0:\napp:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        assert result.calls == ()

    def test_shell_mismatch_fails_closed_naming_both_shells(self, tmp_path: Path) -> None:
        harness = _reuse_harness(  # noqa: S604  # login-shell path, not a subprocess shell
            tmp_path,
            shell="/usr/sbin/nologin",
        )

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/bin/bash\n",
            group="root:x:0:\napp:x:1000:\n",
        )

        assert result.returncode != 0
        assert "/bin/bash" in result.stderr
        assert "/usr/sbin/nologin" in result.stderr
        assert result.calls == ()
        assert not harness.account_home.exists()

    def test_shell_mismatch_does_not_create_a_missing_group(self, tmp_path: Path) -> None:
        harness = _reuse_harness(  # noqa: S604  # login-shell path, not a subprocess shell
            tmp_path,
            shell="/usr/sbin/nologin",
        )

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/bin/bash\n",
            group=_ROOT_GROUP,
        )

        assert result.returncode != 0
        assert "/bin/bash" in result.stderr
        assert "/usr/sbin/nologin" in result.stderr
        assert result.calls == ()
        assert not harness.account_home.exists()

    def test_system_reuse_accepts_an_existing_regular_account(self, tmp_path: Path) -> None:
        harness = _reuse_harness(tmp_path, system=True, create_home=False)

        result = harness.run(
            passwd=f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/bin/bash\n",
            group="root:x:0:\napp:x:1000:\n",
        )

        assert result.returncode == 0, result.stderr
        assert result.calls == ()

    @pytest.mark.parametrize(
        ("passwd", "group", "diagnostic"),
        [
            pytest.param(
                _ROOT_PASSWD,
                "root:x:0:\nother:x:1000:\napp:x:2000:\n",
                "group app already exists with gid 2000",
                id="group-name-wrong-gid",
            ),
            pytest.param(
                f"{_ROOT_PASSWD}app:x:2000:1000::/home/app:/bin/sh\n",
                "root:x:0:\napp:x:1000:\n",
                "user app already exists with uid 2000",
                id="user-name-wrong-uid",
            ),
            pytest.param(
                f"{_ROOT_PASSWD}other:x:1000:2000::/home/other:/bin/sh\n",
                _ROOT_GROUP,
                "user other already owns uid 1000 with gid 2000",
                id="uid-wrong-gid",
            ),
        ],
    )
    def test_conflicts_fail_closed_before_any_mutation(
        self, tmp_path: Path, passwd: str, group: str, diagnostic: str
    ) -> None:
        harness = _reuse_harness(tmp_path)

        result = harness.run(passwd=passwd, group=group)

        assert result.returncode != 0
        assert diagnostic in result.stderr
        assert result.calls == ()
        assert not harness.account_home.exists()

    @pytest.mark.parametrize(
        ("passwd", "group"),
        [
            pytest.param(None, _ROOT_GROUP, id="missing-passwd"),
            pytest.param(_ROOT_PASSWD, None, id="missing-group"),
        ],
    )
    def test_missing_account_files_fail_before_any_mutation(
        self, tmp_path: Path, passwd: str | None, group: str | None
    ) -> None:
        harness = _reuse_harness(tmp_path, create_home=False)

        result = harness.run(passwd=passwd, group=group)

        assert result.returncode != 0
        assert result.calls == ()

    @pytest.mark.parametrize(
        ("passwd", "group", "exit_ok", "expect_calls"),
        [
            pytest.param(
                "root:x:0:0::/root:/bin/sh",
                "root:x:0:",
                True,
                True,
                id="create",
            ),
            pytest.param(
                f"{_ROOT_PASSWD}app:x:1000:1000::/home/app:/bin/sh",
                "root:x:0:\napp:x:1000:",
                True,
                False,
                id="reuse",
            ),
            pytest.param(
                f"{_ROOT_PASSWD}app:x:2000:1000::/home/app:/bin/sh",
                "root:x:0:\napp:x:1000:",
                False,
                False,
                id="conflict",
            ),
        ],
    )
    def test_scans_a_final_line_without_a_trailing_newline(
        self, tmp_path: Path, passwd: str, group: str, exit_ok: bool, expect_calls: bool
    ) -> None:
        harness = _reuse_harness(tmp_path, create_home=False)

        result = harness.run(passwd=passwd, group=group)

        assert (result.returncode == 0) is exit_ok, result.stderr
        assert (result.calls != ()) is expect_calls

    @pytest.mark.parametrize(
        ("passwd", "group", "succeeds"),
        [
            pytest.param(_ROOT_PASSWD, _ROOT_GROUP, True, id="create"),
            pytest.param(
                f"{_ROOT_PASSWD}other:x:1000:2000::/home/other:/bin/sh\n",
                _ROOT_GROUP,
                False,
                id="conflict",
            ),
        ],
    )
    def test_runs_unchanged_under_bash_pipefail(
        self, tmp_path: Path, passwd: str, group: str, succeeds: bool
    ) -> None:
        harness = _reuse_harness(tmp_path, create_home=False)

        result = harness.run(passwd=passwd, group=group, runner=("bash", "-o", "pipefail", "-c"))

        assert (result.returncode == 0) is succeeds, result.stderr
        assert (result.calls != ()) is succeeds

    @pytest.mark.parametrize(
        ("profile_kwargs", "system", "missing_fields"),
        [
            pytest.param(
                {},
                False,
                ("group_add_cmd", "user_add_no_create_home_cmd"),
                id="legacy-only-profile",
            ),
            pytest.param(
                {},
                True,
                ("group_add_cmd", "user_add_no_create_home_cmd", "system_flag"),
                id="legacy-only-profile-system",
            ),
            pytest.param(
                {
                    "group_add_cmd": "custom-groupadd{system_arg} -g {gid} {name}",
                    "user_add_no_create_home_cmd": (
                        "custom-useradd{system_arg} -u {uid} -g {gid} -M {name}"
                    ),
                },
                True,
                ("system_flag",),
                id="missing-system-flag",
            ),
        ],
    )
    def test_custom_profile_without_creation_commands_fails_closed(
        self,
        monkeypatch: pytest.MonkeyPatch,
        profile_kwargs: dict[str, str],
        system: bool,
        missing_fields: tuple[str, ...],
    ) -> None:
        from containerspec.distros import DISTRO_PROFILES, DistroProfile

        monkeypatch.setitem(
            DISTRO_PROFILES,
            "customos",
            DistroProfile(
                group_add="custom-groupadd {gid} {name}",
                user_add="custom-useradd {uid} {gid} {name}",
                ensure_curl=None,
                **profile_kwargs,
            ),
        )
        spec = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        )

        with pytest.raises(SpecValidationError) as excinfo:
            spec.user(
                uid=999,
                gid=999,
                name="app",
                create_home=False,
                system=system,
                on_conflict="reuse",
            ).to_dockerfile()

        message = str(excinfo.value)
        assert "'customos'" in message
        assert "missing" in message
        for field_name in missing_fields:
            assert field_name in message

    def test_custom_profile_reuse_does_not_require_a_system_flag(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from containerspec.distros import DISTRO_PROFILES, DistroProfile

        monkeypatch.setitem(
            DISTRO_PROFILES,
            "customos",
            DistroProfile(
                group_add="custom-groupadd {gid} {name}",
                user_add="custom-useradd {uid} {gid} {name}",
                ensure_curl=None,
                group_add_cmd="custom-groupadd{system_arg} -g {gid} {name}",
                user_add_create_home_cmd=(
                    "custom-useradd{system_arg} -u {uid} -g {gid} -m -d {home} {name}"
                ),
            ),
        )
        spec = ImageSpec.from_registry(
            "customos:1.0",
            pin_digest=False,
            distro="customos",  # type: ignore[arg-type]  # profile registered at runtime
        )

        dockerfile = spec.user(uid=1000, gid=1000, name="app", on_conflict="reuse").to_dockerfile()

        run_line = _user_creation_line(dockerfile)
        assert "custom-groupadd -g 1000 app" in run_line
        assert "custom-useradd -u 1000 -g 1000 -m -d /home/app app" in run_line

    def test_alpine_flag_renders_busybox_reuse_commands(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
            .user(uid=999, gid=999, name="app", alpine=True, on_conflict="reuse")
            .to_dockerfile()
        )

        run_line = _user_creation_line(dockerfile)
        assert "addgroup -g 999 app" in run_line
        assert 'adduser -u 999 -G "$cs_g" -D -h /home/app app' in run_line
        assert "groupadd" not in run_line


class TestNamedUserRendering:
    """``switch="name"`` keeps numeric identity but spells ``USER <name>``."""

    def test_legacy_account_emits_the_named_directive_and_comment(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro="debian")
            .user(uid=1000, gid=1000, name="app", switch="name")
            .to_dockerfile()
        )

        assert '# user(uid=1000, gid=1000, name="app", switch="name")' in dockerfile
        assert "USER app" in dockerfile
        assert "USER 1000:1000" not in dockerfile

    @pytest.mark.parametrize("distro", [*_SHADOW_DISTROS, *_BUSYBOX_DISTROS])
    def test_system_account_emits_the_named_directive(self, distro: DistroName) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro=distro)
            .user(uid=999, gid=999, name="app", system=True, switch="name")
            .to_dockerfile()
        )

        assert '# user(uid=999, gid=999, name="app", switch="name", system=True)' in dockerfile
        assert "USER app" in dockerfile
        assert "USER 999:999" not in dockerfile

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_numeric_spelling_renders_the_default_dockerfile(self, buildkit: bool) -> None:
        base = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False)
        default = base.user(uid=1000, gid=1000, name="app")
        numeric = base.user(uid=1000, gid=1000, name="app", switch="numeric")

        assert numeric.to_dockerfile(buildkit=buildkit) == default.to_dockerfile(buildkit=buildkit)

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_chown_restores_the_named_user_after_the_root_sandwich(self, buildkit: bool) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro="debian")
            .user(uid=1000, gid=1000, name="app", switch="name")
            .chown("/data")
            .to_dockerfile(buildkit=buildkit)
        )

        chown_section = dockerfile.split('# chown("/data")')[1]
        assert "USER root" in chown_section
        assert "USER app" in chown_section
        assert "USER 1000:1000" not in chown_section

    def test_reuse_still_requires_the_numeric_spelling(self) -> None:
        dockerfile = (
            ImageSpec.from_registry("base", pin_digest=False, distro="debian")
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .to_dockerfile()
        )

        assert "USER 1000:1000" in dockerfile


class TestNativePackageManagerRendering:
    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_mounted_install_is_one_atomic_run_with_argv_packages(
        self, case: _NativeManagerCase
    ) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False), f"{case.manager}_install"
        )("git", "curl")
        run_lines = [line for line in spec.to_dockerfile().splitlines() if line.startswith("RUN ")]

        assert len(run_lines) == 1
        run = run_lines[0]
        for target in case.cache_targets:
            assert f"--mount=type=cache,target={target}" in run
        argv = _exec_run_argv(run)
        script = argv[2]
        assert argv[0:2] == ["/bin/sh", "-c"]
        install_command = case.install_with_cache or case.install_command
        assert script == " && ".join(filter(None, (case.prelude, install_command)))
        # Packages travel as positional argv only; the script never names them.
        assert argv[3] == "--"
        assert argv[4:] == ["curl", "git"]
        assert "curl" not in script
        assert "git" not in script

    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_unmounted_install_cleans_caches_in_the_same_run(
        self, case: _NativeManagerCase
    ) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False), f"{case.manager}_install"
        )("git", "curl")
        run_lines = [
            line
            for line in spec.to_dockerfile(buildkit=False).splitlines()
            if line.startswith("RUN ")
        ]

        assert len(run_lines) == 1
        assert "--mount" not in run_lines[0]
        argv = _exec_run_argv(run_lines[0])
        assert argv[2] == f"{case.install_command} && {case.cleanup}"
        assert argv[4:] == ["curl", "git"]

    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_mounted_update_is_one_atomic_run(self, case: _NativeManagerCase) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False), f"{case.manager}_update"
        )()
        run_lines = [line for line in spec.to_dockerfile().splitlines() if line.startswith("RUN ")]

        assert len(run_lines) == 1
        run = run_lines[0]
        for target in case.cache_targets:
            assert f"--mount=type=cache,target={target}" in run
        argv = _exec_run_argv(run)
        assert argv[0:2] == ["/bin/sh", "-c"]
        update_command = case.update_with_cache or case.update_command
        assert argv[2] == " && ".join(filter(None, (case.prelude, update_command)))
        assert argv[3:] == []

    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_unmounted_update_cleans_caches_in_the_same_run(self, case: _NativeManagerCase) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False), f"{case.manager}_update"
        )()
        run_lines = [
            line
            for line in spec.to_dockerfile(buildkit=False).splitlines()
            if line.startswith("RUN ")
        ]

        assert len(run_lines) == 1
        assert "--mount" not in run_lines[0]
        argv = _exec_run_argv(run_lines[0])
        assert argv[2] == f"{case.update_command} && {case.cleanup}"
        assert argv[3:] == []

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_apt_update_scopes_debian_frontend_inside_the_run(self, buildkit: bool) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).apt_update()
        df = spec.to_dockerfile(buildkit=buildkit)
        assert "ENV DEBIAN_FRONTEND" not in df
        assert "DEBIAN_FRONTEND=noninteractive" in _single_run(df)[2]

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_apt_update_runs_upgrade_without_dist_upgrade_in_both_modes(
        self, buildkit: bool
    ) -> None:
        """``apt-get dist-upgrade`` can remove packages unpredictably (Trivy DS-0017)."""
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).apt_update()
        dockerfile = spec.to_dockerfile(buildkit=buildkit)
        script = _single_run(dockerfile)[2]
        assert "apt-get update && apt-get upgrade -y --no-install-recommends" in script
        assert "dist-upgrade" not in dockerfile

    def test_pacman_install_and_arch_bootstrap_use_full_upgrade_with_needed(self) -> None:
        """Arch package installs must run full upgrades (-Syu --needed) rather than partial -Sy."""
        install_spec = ImageSpec.from_registry("archlinux:latest", pin_digest=False).pacman_install(
            "git", "curl"
        )
        mounted_script = _single_run(install_spec.to_dockerfile())[2]
        unmounted_script = _single_run(install_spec.to_dockerfile(buildkit=False))[2]

        assert (
            mounted_script
            == 'rm -f /usr/share/libalpm/hooks/package-cleanup.hook && pacman -Syu --needed --noconfirm "$@"'
        )
        assert (
            unmounted_script == 'pacman -Syu --needed --noconfirm "$@" && pacman -Scc --noconfirm'
        )

        portable_python = (
            ImageSpec.from_registry("archlinux:latest", pin_digest=False)
            .add_python("3.12")
            .to_dockerfile(buildkit=False)
        )
        assert (
            "pacman -Syu --needed --noconfirm curl ca-certificates && pacman -Scc --noconfirm"
            in portable_python
        )

    def test_native_install_subclass_renders_and_infers_distro(self) -> None:
        """Public install-layer subclasses must render and infer distro like their base class."""

        @dataclass(frozen=True)
        class CustomAptInstall(AptInstall):
            pass

        base_spec = ImageSpec.from_registry("custom-base:latest", pin_digest=False)
        spec = replace(base_spec, layers=(CustomAptInstall(packages=("git",)),)).add_python("3.12")
        df = spec.to_dockerfile(buildkit=False)

        install_line = next(line for line in df.splitlines() if line.startswith("RUN ["))
        argv = _exec_run_argv(install_line)
        assert "apt-get install -y --no-install-recommends" in argv[2]
        assert argv[4:] == ["git"]
        # The subclass also has to reach distro inference, which is what makes the
        # portable add_python() fallback pick the Debian curl bootstrap.
        assert "apt-get install -y --no-install-recommends curl ca-certificates" in df


class TestSystemUpdateCacheControls:
    """`no_cache` and `cache_bust_arg` reshape only the system-update `RUN`."""

    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_no_cache_drops_mounts_and_preludes_and_cleans_in_the_same_run(
        self, case: _NativeManagerCase
    ) -> None:
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), f"{case.manager}_update")(
            no_cache=True
        )
        dockerfile = spec.to_dockerfile()
        run = _single_run_line(dockerfile)

        assert "--mount" not in run
        assert "keepcache=True" not in dockerfile
        if case.prelude:
            assert case.prelude not in dockerfile
        argv = _exec_run_argv(run)
        assert argv[:2] == ["/bin/sh", "-c"]
        assert argv[2] == f"{case.update_command} && {case.cleanup}"

    @pytest.mark.parametrize("case", _NATIVE_PACKAGE_MANAGERS, ids=lambda case: case.manager)
    def test_cache_bust_value_leads_the_mounted_update(self, case: _NativeManagerCase) -> None:
        spec = getattr(
            ImageSpec.from_registry("base", pin_digest=False).arg("SECURITY_UPDATE"),
            f"{case.manager}_update",
        )(cache_bust_arg="SECURITY_UPDATE")

        run = _single_run_line(spec.to_dockerfile())
        for target in case.cache_targets:
            assert f"--mount=type=cache,target={target}" in run
        update_command = case.update_with_cache or case.update_command
        expected = " && ".join(filter(None, (case.prelude, update_command)))
        assert _exec_run_argv(run)[2] == f': "${{SECURITY_UPDATE}}" && {expected}'

    def test_no_cache_and_cache_bust_value_update_then_clean_up(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("SECURITY_UPDATE")
            .dnf_update(no_cache=True, cache_bust_arg="SECURITY_UPDATE")
        )

        run = _single_run_line(spec.to_dockerfile())
        assert "--mount" not in run
        assert _exec_run_argv(run)[2] == (
            ': "${SECURITY_UPDATE}" && dnf upgrade -y && dnf clean all'
        )

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_cache_bust_value_runs_under_posix_sh_whatever_shell_is_active(
        self, buildkit: bool
    ) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("SECURITY_UPDATE")
            .shell(["/bin/false"])
            .apt_update(cache_bust_arg="SECURITY_UPDATE")
        )

        argv = _single_run(spec.to_dockerfile(buildkit=buildkit))
        assert argv[:2] == ["/bin/sh", "-c"]
        assert argv[2].startswith(': "${SECURITY_UPDATE}" && ')

    def test_comment_omits_default_options(self) -> None:
        df = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).apt_update()
        dockerfile = df.to_dockerfile()

        assert '# system_update("apt")\n' in dockerfile
        assert "no_cache" not in dockerfile
        assert "cache_bust_arg" not in dockerfile

    def test_comment_records_every_non_default_option(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("SECURITY_UPDATE")
            .apt_update(no_cache=True, cache_bust_arg="SECURITY_UPDATE")
        )

        assert (
            '# system_update("apt", no_cache=True, cache_bust_arg="SECURITY_UPDATE")'
            in spec.to_dockerfile()
        )


_CACHED_INSTALLERS = [
    pytest.param("pip_install", "--no-cache-dir", id="pip"),
    pytest.param("uv_pip_install", "--no-cache", id="uv-pip"),
    pytest.param("uvx_install", "--no-cache", id="uvx"),
]


class TestInstallCacheFlags:
    @pytest.mark.parametrize(("installer", "cache_flag"), _CACHED_INSTALLERS)
    def test_omits_no_cache_flag_while_a_cache_mount_is_active(
        self, installer: str, cache_flag: str
    ) -> None:
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), installer)("httpx")
        df = spec.to_dockerfile()

        assert "--mount=type=cache" in df
        assert cache_flag not in df

    @pytest.mark.parametrize(("installer", "cache_flag"), _CACHED_INSTALLERS)
    def test_passes_no_cache_flag_for_an_unknown_numeric_uid(
        self, installer: str, cache_flag: str
    ) -> None:
        """A named switch_user with home= but no numeric uid cannot own a mount."""
        spec = ImageSpec.from_registry("base", pin_digest=False).switch_user(
            "app", home="/home/app"
        )
        df = getattr(spec, installer)("httpx").to_dockerfile()

        assert "--mount=type=cache" not in df
        assert cache_flag in df


_CACHED_PYTHON_INSTALLERS = [
    pytest.param("pip_install", ("pip", "install"), "--no-cache-dir", "--pre", id="pip"),
    pytest.param(
        "uv_pip_install",
        ("uv", "pip", "install"),
        "--no-cache",
        "--prerelease=allow",
        id="uv-pip",
    ),
]


class TestPythonInstallOptions:
    @pytest.mark.parametrize(
        ("installer", "command", "cache_flag", "prerelease_flag"), _CACHED_PYTHON_INSTALLERS
    )
    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_renders_index_and_install_flags_in_deterministic_order(
        self,
        installer: str,
        command: tuple[str, ...],
        cache_flag: str,
        prerelease_flag: str,
        buildkit: bool,
    ) -> None:
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), installer)(
            "vllm",
            "httpx",
            index_url="https://pypi.internal/simple",
            extra_index_url=[
                "https://b.internal/simple",
                "https://a.internal/simple",
                "https://a.internal/simple",
            ],
            find_links=["/app/wheels", "wheels", "/app/wheels"],
            no_deps=True,
            no_build_isolation=True,
            pre=True,
        )

        argv = _single_run(spec.to_dockerfile(buildkit=buildkit))

        assert argv == [
            *command,
            *([] if buildkit else [cache_flag]),
            "--index-url",
            "https://pypi.internal/simple",
            "--extra-index-url",
            "https://b.internal/simple",
            "--extra-index-url",
            "https://a.internal/simple",
            "--extra-index-url",
            "https://a.internal/simple",
            "--find-links",
            "/app/wheels",
            "--find-links",
            "wheels",
            "--find-links",
            "/app/wheels",
            "--no-deps",
            "--no-build-isolation",
            prerelease_flag,
            "httpx",
            "vllm",
        ]

    @pytest.mark.parametrize("installer", ["pip_install", "uv_pip_install"], ids=["pip", "uv-pip"])
    def test_comment_json_escapes_requirements_without_repeating_options(
        self,
        installer: str,
    ) -> None:
        spec = getattr(ImageSpec.from_registry("base", pin_digest=False), installer)(
            'pkg; python_version < "3.13"', find_links=["/app/wheels"], no_deps=True
        )

        comment = next(
            line for line in spec.to_dockerfile().splitlines() if line.startswith(f"# {installer}(")
        )

        assert comment == f'# {installer}("pkg; python_version < \\"3.13\\"")'
        assert "--find-links" not in comment
        assert "--no-deps" not in comment

    def test_optionless_calls_render_the_pre_options_dockerfile(self) -> None:
        pip_df = ImageSpec.from_registry("base", pin_digest=False).pip_install("httpx")
        uv_df = ImageSpec.from_registry("base", pin_digest=False).uv_pip_install("vllm")

        assert pip_df.to_dockerfile(buildkit=False) == (
            'FROM base\n\n# pip_install("httpx")\n'
            'RUN ["pip", "install", "--no-cache-dir", "httpx"]\n'
        )
        assert uv_df.to_dockerfile(buildkit=False) == (
            'FROM base\n\n# uv_pip_install("vllm")\nENV UV_LINK_MODE=copy\n'
            'RUN ["uv", "pip", "install", "--no-cache", "vllm"]\n'
        )


class TestBindMountRendering:
    def _stage(self) -> StageSpec:
        return ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")

    def test_host_bind_renders_the_callers_source_and_bare_rw(self, tmp_path: Path) -> None:
        lock = tmp_path / "uv.lock"
        lock.write_text("lock\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "cat /app/uv.lock", mounts=[BindMount("/app/uv.lock", source=str(lock), rw=True)]
        )

        df = spec.to_dockerfile()

        assert f"RUN --mount=type=bind,source={lock},target=/app/uv.lock,rw cat /app/uv.lock" in df
        assert "rw=true" not in df

    def test_stage_bind_renders_from_and_an_absolute_source(self) -> None:
        stage = self._stage()
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "cp /assets/dist /app", mounts=[BindMount("/assets", from_stage=stage, source="dist")]
        )

        df = spec.to_dockerfile()

        assert "FROM node:22 AS assets" in df
        assert (
            "RUN --mount=type=bind,from=assets,source=/dist,target=/assets cp /assets/dist /app"
            in df
        )

    def test_stage_bind_omits_source_when_it_names_the_root(self) -> None:
        stage = self._stage()
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=stage, source="/")]
        )

        assert "RUN --mount=type=bind,from=assets,target=/assets ls /assets" in spec.to_dockerfile()

    def test_image_bind_renders_the_pinned_reference(self) -> None:
        digest = _sha256_digest("bc")
        spec = ImageSpec.from_registry("base").run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")]
        )

        df = spec.to_dockerfile(
            resolved_digests={"base": _sha256_digest("de"), "ghcr.io/acme/assets:1": digest}
        )

        assert f"from=ghcr.io/acme/assets:1@{digest}" in df

    @pytest.mark.parametrize(
        "user_call",
        [
            pytest.param(lambda spec: spec.user(uid=1000, gid=1000, name="app"), id="numeric"),
            pytest.param(
                lambda spec: spec.switch_user("app", home="/home/app"), id="unknown-numeric"
            ),
        ],
    )
    def test_bind_mount_never_inherits_ownership_or_mode(
        self, user_call: Callable[[ImageSpec], ImageSpec]
    ) -> None:
        stage = self._stage()
        spec = user_call(ImageSpec.from_registry("base", pin_digest=False)).run_commands(
            "ls /assets", mounts=[BindMount("/assets", from_stage=stage)]
        )

        flag = next(line for line in spec.to_dockerfile().splitlines() if "--mount" in line)

        assert flag == "RUN --mount=type=bind,from=assets,target=/assets ls /assets"
        assert "uid=" not in flag
        assert "gid=" not in flag
        assert "mode=" not in flag

    def test_run_script_renders_a_bind_mount_before_the_heredoc(self) -> None:
        stage = self._stage()
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "ls /assets\n", mounts=[BindMount("/assets", from_stage=stage)]
        )

        assert (
            "RUN --mount=type=bind,from=assets,target=/assets <<'EOF'\nls /assets\nEOF\n"
            in spec.to_dockerfile()
        )

    @pytest.mark.parametrize("method", ["run_commands", "run_script"])
    def test_portable_rendering_fails_closed_instead_of_dropping_the_mount(
        self, method: str
    ) -> None:
        stage = self._stage()
        base = ImageSpec.from_registry("base", pin_digest=False)
        mount = BindMount("/assets", from_stage=stage)
        spec = (
            base.run_commands("ls /assets", mounts=[mount])
            if method == "run_commands"
            else base.run_script("ls /assets\n", mounts=[mount])
        )

        with pytest.raises(SpecValidationError, match=r"BindMount.*requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    def test_unhashed_direct_host_bind_fails_closed_at_render(self) -> None:
        spec = ImageSpec(
            base="base",
            pin_digest=False,
            layers=(RunCommands(("ls",), (BindMount("/assets", source="pkg"),)),),
        )

        with pytest.raises(SpecValidationError, match="no recorded content hash"):
            spec.to_dockerfile()


class TestRunMountComments:
    """A mounted ``RUN`` annotates its mounts; an unmounted one keeps the old comment."""

    def test_run_commands_lists_each_mount_in_caller_order(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "make",
            mounts=[
                CacheMount(
                    "/var/cache/app", sharing="shared", id="team/app", uid=1000, mode="0770"
                ),
                SecretMount("build_token", target="/run/secrets/token", required=True),
            ],
        )

        assert (
            '# run_commands("make") mounts=['
            'CacheMount(target="/var/cache/app", sharing="shared", id="team/app", '
            'uid=1000, mode="0770"), SecretMount(id="build_token", '
            'target="/run/secrets/token", required=True)]'
        ) in spec.to_dockerfile()

    def test_bind_mount_comment_names_the_stage_without_its_spec(self) -> None:
        stage = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("assets")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "cp /assets/dist /app",
            mounts=[BindMount("/assets", from_stage=stage, source="dist", rw=True)],
        )

        comment = next(
            line for line in spec.to_dockerfile().splitlines() if line.startswith("# run_commands")
        )

        assert comment == (
            '# run_commands("cp /assets/dist /app") mounts=['
            'BindMount(target="/assets", from_stage="assets", source="/dist", rw=True)]'
        )
        assert "StageSpec" not in comment

    def test_host_bind_comment_lists_its_ignore_patterns(self, tmp_path: Path) -> None:
        root = tmp_path / "pkg"
        root.mkdir()
        (root / "mod.py").write_text("x = 1\n")
        spec = ImageSpec.from_registry("base", pin_digest=False).run_commands(
            "ls /pkg",
            mounts=[BindMount("/pkg", source=str(root), ignore=("*.pyc", "!keep.pyc"))],
        )

        assert (
            f'# run_commands("ls /pkg") mounts=[BindMount(target="/pkg", '
            f'source="{root}", ignore=["*.pyc", "!keep.pyc"])]'
        ) in spec.to_dockerfile()

    def test_run_script_comment_appends_mounts_after_the_shell(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(  # noqa: S604  # interpreter argv, not a subprocess shell
            "ls /assets\n",
            shell=["python3", "-u"],
            mounts=[BindMount("/assets", from_image="ghcr.io/acme/assets:1")],
        )

        assert (
            '# run_script(shell=["python3", "-u"]) mounts=['
            'BindMount(target="/assets", from_image="ghcr.io/acme/assets:1")]'
        ) in spec.to_dockerfile()

    def test_run_script_mount_comment_does_not_echo_the_script_body(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "echo super-secret-token\n", mounts=[SecretMount("build_token")]
        )

        comment = next(
            line for line in spec.to_dockerfile().splitlines() if line.startswith("# run_script")
        )

        assert comment == '# run_script() mounts=[SecretMount(id="build_token")]'
        assert "super-secret-token" not in comment

    def test_unmounted_run_commands_comment_keeps_no_suffix(self) -> None:
        df = ImageSpec.from_registry("base", pin_digest=False).run_commands("make").to_dockerfile()

        assert '# run_commands("make")\n' in df

    def test_portable_rendering_still_annotates_a_configured_cache_mount(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_commands("make", mounts=[CacheMount("/var/cache/app")])
            .to_dockerfile(buildkit=False)
        )

        assert (
            '# run_commands("make") mounts=[CacheMount(target="/var/cache/app", sharing="locked")]'
        ) in df
        assert "--mount" not in df

    @pytest.mark.parametrize("method", ["run_commands", "run_script"])
    def test_comments_false_drops_a_mount_comment_and_keeps_the_directive(
        self, method: str
    ) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        mounts = [CacheMount("/var/cache/app")]
        spec = (
            base.run_commands("make", mounts=mounts)
            if method == "run_commands"
            else base.run_script("make\n", mounts=mounts)
        )

        df = spec.to_dockerfile(comments=False)

        directive = (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked make"
            if method == "run_commands"
            else "RUN --mount=type=cache,target=/var/cache/app,sharing=locked <<'EOF'\nmake\nEOF"
        )
        assert f"# {method}" not in df
        assert directive in df


class TestNonBuildKitRendering:
    def test_omits_syntax_header_and_leading_blank_lines(self) -> None:
        spec = ImageSpec.from_registry("python:3.12-slim", pin_digest=False).workdir("/app")
        df = spec.to_dockerfile(buildkit=False)
        assert "# syntax=" not in df
        assert df.startswith("FROM python:3.12-slim\n")

    def test_omits_cache_mounts_across_all_installers(self) -> None:
        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .apt_install("git")
            .apk_install("curl")
            .dnf_install("jq")
            .uv_pip_install("httpx")
            .pip_install("rich")
            .npm_install("typescript")
            .pnpm_setup()
            .pnpm_install("react")
            .cargo_install("ripgrep")
            .uvx_install("ruff")
            .yarn_install("eslint")
            .go_install("github.com/junegunn/fzf@latest")
        )
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)
        assert "--mount=type=cache" in df_bk
        assert "--mount=type=cache" not in df_plain
        assert "--mount=" not in df_plain
        assert "apt-get update" in df_plain
        assert 'RUN ["uv", "pip", "install", "--no-cache", "httpx"]' in df_plain
        assert 'RUN ["pip", "install", "--no-cache-dir", "rich"]' in df_plain
        assert 'RUN ["uv", "tool", "install", "--no-cache", "ruff"]' in df_plain

    def test_add_python_non_buildkit_root_debian_default(self) -> None:
        from containerspec.renderers import UV_SHA256, UV_VERSION

        spec = ImageSpec.from_registry("ubuntu:24.04", pin_digest=False).add_python("3.12")
        df = spec.to_dockerfile(buildkit=False)
        assert "ghcr.io/astral-sh/uv" not in df
        assert "https://astral.sh/uv/install.sh" not in df
        assert (
            f"https://github.com/astral-sh/uv/releases/download/{UV_VERSION}/uv-${{target}}.tar.gz"
            in df
        )
        for digest in UV_SHA256.values():
            assert digest in df
        assert "sha256sum -c -" in df
        assert "mv /tmp/uv-extract/*/uv /tmp/uv-extract/*/uvx /bin/" in df
        assert (
            "apt-get update && DEBIAN_FRONTEND=noninteractive "
            "apt-get install -y --no-install-recommends curl ca-certificates"
        ) in df
        assert "| sh " not in df
        assert "| bash" not in df
        assert "ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python" in df
        assert "RUN uv python install 3.12 && uv venv --python 3.12 /opt/venv" in df
        assert "ENV PATH=/opt/venv/bin:$PATH" in df

    @pytest.mark.parametrize(
        ("distro", "expected_curl"),
        [
            ("alpine", "apk add --no-cache curl ca-certificates"),
            ("rhel", "dnf install -y curl ca-certificates && dnf clean all"),
            ("fedora", "dnf install -y curl ca-certificates && dnf clean all"),
            (
                "arch",
                "pacman -Syu --needed --noconfirm curl ca-certificates && pacman -Scc --noconfirm",
            ),
            ("opensuse", "zypper install -y curl ca-certificates && zypper clean -a"),
        ],
    )
    def test_add_python_non_buildkit_installs_curl_only_without_a_downloader(
        self, distro: DistroName, expected_curl: str
    ) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False, distro=distro).add_python("3.12")
        df = spec.to_dockerfile(buildkit=False)
        assert expected_curl in df
        # The package-manager install must be the last-resort branch: Alpine ships
        # wget and python:*-slim ships python3, so neither should be mutated.
        assert (
            "(command -v curl >/dev/null 2>&1 || command -v wget >/dev/null 2>&1 "
            f"|| command -v python3 >/dev/null 2>&1 || ({expected_curl}))"
        ) in df

    @pytest.mark.parametrize(
        ("base", "expected_curl"),
        [
            ("alpine:3.20", "apk add --no-cache curl ca-certificates"),
            ("localhost:5000/alpine:3.20", "apk add --no-cache curl ca-certificates"),
            ("python:3.12-alpine", "apk add --no-cache curl ca-certificates"),
            ("python:3.12-slim", "apt-get install -y --no-install-recommends curl ca-certificates"),
            (
                "nvidia/cuda:13.3.0-devel-ubuntu24.04",
                "apt-get install -y --no-install-recommends curl ca-certificates",
            ),
            ("fedora:40", "dnf install -y curl ca-certificates && dnf clean all"),
            ("rockylinux:9", "dnf install -y curl ca-certificates && dnf clean all"),
            (
                "archlinux:latest",
                "pacman -Syu --needed --noconfirm curl ca-certificates && pacman -Scc --noconfirm",
            ),
            ("opensuse/leap:15.6", "zypper install -y curl ca-certificates && zypper clean -a"),
        ],
    )
    def test_add_python_non_buildkit_infers_distro_from_base_image(
        self, base: str, expected_curl: str
    ) -> None:
        spec = ImageSpec.from_registry(base, pin_digest=False).add_python("3.12")
        df = spec.to_dockerfile(buildkit=False)
        assert expected_curl in df

    def test_add_python_non_buildkit_unknown_base_uses_generic_pm_fallback(self) -> None:
        spec = ImageSpec.from_registry("custom/my-base:1.0", pin_digest=False).add_python("3.12")
        df = spec.to_dockerfile(buildkit=False)
        assert "command -v apt-get" in df
        assert "command -v apk" in df
        assert "command -v dnf" in df
        assert "command -v pacman" in df
        assert "command -v zypper" in df
        assert "requires curl, wget, python3, or a supported package manager" in df

    def test_infer_distro_from_base_handles_digests_ports_and_unknown_bases(self) -> None:
        from containerspec.distros import infer_distro_from_base

        assert infer_distro_from_base("localhost:5000/alpine:3.20@sha256:abc") == "alpine"
        assert infer_distro_from_base("localhost:5000/alpine") == "alpine"
        assert infer_distro_from_base("registry.access.redhat.com/ubi9/ubi-minimal:9.4") == "rhel"
        assert infer_distro_from_base("python:3.12-alpine3.20") == "alpine"
        assert infer_distro_from_base("golang:1.22") == "debian"
        assert infer_distro_from_base("debian:sid") == "debian"
        assert infer_distro_from_base("myorg/app:debian12-slim") == "debian"
        assert infer_distro_from_base("myorg/app:ubi9-minimal") == "rhel"
        assert infer_distro_from_base("custom/internal:v2") is None
        # Substring lookalikes must not misclassify by tag substring matching.
        assert infer_distro_from_base("rockylinux:9-inside") == "rhel"
        assert infer_distro_from_base("fedora:residual") == "fedora"
        assert infer_distro_from_base("busybox:obsidian") == "busybox"
        assert infer_distro_from_base("myorg/app:cubic") is None
        assert infer_distro_from_base("myorg/ubiquity:latest") is None

    def test_get_profile_defaults_only_none_and_rejects_typos(self) -> None:
        from containerspec.distros import DISTRO_PROFILES, get_profile

        assert get_profile(None) == DISTRO_PROFILES["debian"]
        assert get_profile("fedora") == DISTRO_PROFILES["fedora"]
        with pytest.raises(ValueError, match="distro must be one of"):
            get_profile("typo")
        with pytest.raises(ValueError, match="distro must be one of"):
            get_profile("")
        with pytest.raises(ValueError, match="distro must be a str"):
            get_profile(["debian"])  # type: ignore[arg-type]  # runtime type boundary

    def test_explicit_fedora_distro_is_preserved_across_dnf_install(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Explicit distro='fedora' must not be overwritten to 'rhel'."""
        from dataclasses import replace

        from containerspec.distros import DISTRO_PROFILES

        monkeypatch.setitem(
            DISTRO_PROFILES,
            "fedora",
            replace(DISTRO_PROFILES["fedora"], ensure_curl="fedora-only-curl-installer"),
        )
        spec = (
            ImageSpec.from_registry("fedora:40", pin_digest=False, distro="fedora")
            .dnf_install("git")
            .add_python("3.12")
        )
        assert "fedora-only-curl-installer" in spec.to_dockerfile(buildkit=False)

    def test_add_python_non_buildkit_infers_alpine_from_apk_install(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .apk_install("git")
            .add_python("3.12")
        )
        df = spec.to_dockerfile(buildkit=False)
        assert "apk add --no-cache curl ca-certificates" in df
        assert "apt-get" not in df

    def test_add_python_buildkit_non_root_installs_in_user_home(self) -> None:
        from containerspec.renderers import UV_IMAGE

        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .add_python("3.12")
        )
        df = spec.to_dockerfile(buildkit=True)
        assert f"COPY --from={UV_IMAGE} /uv /uvx /bin/" in df
        assert "ENV UV_PYTHON_INSTALL_DIR=/home/warden/.local/share/uv/python" in df
        assert "RUN uv python install 3.12 && uv venv --python 3.12 /home/warden/.venv" in df
        assert "ENV PATH=/home/warden/.venv/bin:$PATH" in df
        assert "ENV VIRTUAL_ENV=/home/warden/.venv" in df
        assert "/opt/uv-python" not in df
        assert "/opt/venv" not in df

    def test_add_python_non_buildkit_non_root_installs_in_user_home_with_downloader_fallbacks(
        self,
    ) -> None:
        spec = (
            ImageSpec.from_registry("ubuntu:24.04", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .add_python("3.12")
        )
        df = spec.to_dockerfile(buildkit=False)
        assert "apt-get" not in df
        assert "command -v curl" in df
        assert "command -v wget" in df
        assert "command -v python3" in df
        assert "containerspec: portable add_python() requires curl, wget, or python3" in df
        assert "sha256sum -c -" in df
        assert "mv /tmp/uv-extract/*/uv /tmp/uv-extract/*/uvx /home/warden/.local/bin/" in df
        assert "ENV PATH=/home/warden/.local/bin:$PATH" in df
        assert "ENV UV_PYTHON_INSTALL_DIR=/home/warden/.local/share/uv/python" in df
        assert "uv venv --python 3.12 /home/warden/.venv" in df
        assert "ENV PATH=/home/warden/.venv/bin:$PATH" in df
        assert "ENV VIRTUAL_ENV=/home/warden/.venv" in df


class TestAddPythonUvPinning:
    @pytest.mark.parametrize("uv_version", ["0.14.0", "0.14.0-rc.1"], ids=["stable", "prerelease"])
    def test_custom_uv_version_renders_tag_only(self, uv_version: str) -> None:
        from containerspec.renderers import UV_IMAGE

        spec = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version=uv_version
        )
        df = spec.to_dockerfile()

        assert f"COPY --from=ghcr.io/astral-sh/uv:{uv_version} /uv /uvx /bin/" in df
        assert f"COPY --from={UV_IMAGE} " not in df
        assert "RUN uv python install 3.12 && uv venv --python 3.12 /opt/venv" in df

    def test_explicit_uv_digest_stays_pinned_without_digest_pinning(self) -> None:
        digest = "AB" * 32
        spec = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version="0.14.0", uv_digest=digest
        )
        df = spec.to_dockerfile()

        assert (
            f"COPY --from=ghcr.io/astral-sh/uv:0.14.0@sha256:{digest.lower()} /uv /uvx /bin/" in df
        )

    @pytest.mark.parametrize("uv_digest", [None, "a" * 64], ids=["tag-only", "explicit-digest"])
    def test_custom_uv_version_identical_to_builtin_is_rejected_for_portable_rendering(
        self, uv_digest: str | None
    ) -> None:
        from containerspec.renderers import UV_VERSION

        spec = ImageSpec.from_registry("base", pin_digest=False).add_python(
            "3.12", uv_version=UV_VERSION, uv_digest=uv_digest
        )

        with pytest.raises(ValueError, match="requires BuildKit") as exc_info:
            spec.to_dockerfile(buildkit=False)
        assert "omit both uv_version and uv_digest" in str(exc_info.value)


class TestUvxInstallRendering:
    def test_uvx_install_root_uses_uv_tool_install_per_package(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).uvx_install("ruff", "mypy")
        df = spec.to_dockerfile()
        assert "uvx --system" not in df
        assert "ENV UV_TOOL_DIR=/opt/uv-tools" in df
        assert "ENV UV_TOOL_BIN_DIR=/usr/local/bin" in df
        assert '["uv", "tool", "install", "mypy"]' in df
        assert '["uv", "tool", "install", "ruff"]' in df
        assert "--mount=type=cache,target=/root/.cache/uv,sharing=locked" in df

    def test_uvx_install_non_root_uses_home_dirs_and_path(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="warden")
            .uvx_install("ruff")
        )
        df = spec.to_dockerfile()
        assert "ENV UV_TOOL_DIR=/home/warden/.local/share/uv/tools" in df
        assert "ENV UV_TOOL_BIN_DIR=/home/warden/.local/bin" in df
        assert "ENV PATH=/home/warden/.local/bin:$PATH" in df
        assert (
            '--mount=type=cache,target=/home/warden/.cache/uv,sharing=locked,uid=1000,gid=1000 ["uv", "tool", "install", "ruff"]'
            in df
        )


class TestEnvExpansionAndEscaping:
    def test_env_escapes_dollar_by_default(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).env(
            {"TOKEN": "abc$def", "MSG": "hello $USER", "MIXED": "\\$x"}
        )
        df = spec.to_dockerfile()
        assert 'ENV TOKEN="abc\\$def"' in df
        assert 'ENV MSG="hello \\$USER"' in df
        assert 'ENV MIXED="\\\\\\$x"' in df

    def test_env_expand_true_preserves_dollar_for_substitution(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).env(
            {"PATH": "/app/.venv/bin:$PATH", "GREETING": "hello $USER"},
            expand=True,
        )
        df = spec.to_dockerfile()
        assert "ENV PATH=/app/.venv/bin:$PATH" in df
        assert 'ENV GREETING="hello $USER"' in df

    def test_env_double_quotes_apostrophes_without_escaping_single_quote(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .env({"ODD": "don't", "BALANCED": "a'b'c", "MIXED_LIT": "don't$HOME"})
            .env({"MIXED_EXP": "don't$HOME"}, expand=True)
        )
        df = spec.to_dockerfile()
        assert 'ENV ODD="don\'t"\n' in df
        assert "ENV BALANCED=\"a'b'c\"\n" in df
        assert 'ENV MIXED_LIT="don\'t\\$HOME"\n' in df
        assert 'ENV MIXED_EXP="don\'t$HOME"\n' in df


class TestDockerfileExpressiveness:
    def test_arg_variants(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("NO_DEFAULT")
            .arg("EMPTY", "")
            .arg("SIMPLE", "1.2.3")
            .arg("QUOTED", 'hello "world" \\x')
        )
        df = spec.to_dockerfile()
        assert "ARG NO_DEFAULT\n" in df
        assert 'ARG EMPTY=""\n' in df
        assert "ARG SIMPLE=1.2.3\n" in df
        assert 'ARG QUOTED="hello \\"world\\" \\\\x"\n' in df

    def test_arg_escapes_dollar_by_default(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("TOKEN", "abc$def")
            .arg("MSG", "hello $USER")
            .arg("MIXED", "a\\$b")
        )
        df = spec.to_dockerfile()
        assert 'ARG TOKEN="abc\\$def"\n' in df
        assert 'ARG MSG="hello \\$USER"\n' in df
        assert 'ARG MIXED="a\\\\\\$b"\n' in df

    def test_arg_expand_true_preserves_dollar_for_substitution(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("SUB", "$BASE/app", expand=True)
            .arg("GREETING", "hello $USER", expand=True)
            .arg("QUOTED", 'say "$USER"', expand=True)
            .arg("BS", "a\\$BASE", expand=True)
            .arg("EMPTY", "", expand=True)
        )
        df = spec.to_dockerfile()
        assert "ARG SUB=$BASE/app\n" in df
        assert 'ARG GREETING="hello $USER"\n' in df
        assert 'ARG QUOTED="say \\"$USER\\""\n' in df
        assert 'ARG BS="a\\\\$BASE"\n' in df
        assert 'ARG EMPTY=""\n' in df

    def test_arg_double_quotes_apostrophes_without_escaping_single_quote(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .arg("ODD", "don't")
            .arg("BALANCED", "a'b'c")
            .arg("MIXED_LIT", "don't$HOME")
            .arg("MIXED_EXP", "don't$HOME", expand=True)
        )
        df = spec.to_dockerfile()
        assert 'ARG ODD="don\'t"\n' in df
        assert "ARG BALANCED=\"a'b'c\"\n" in df
        assert 'ARG MIXED_LIT="don\'t\\$HOME"\n' in df
        assert 'ARG MIXED_EXP="don\'t$HOME"\n' in df

    @pytest.mark.parametrize(
        ("distro", "expected_group", "expected_user"),
        [
            ("debian", "groupadd -g 1000 app", "useradd -u 1000 -g 1000"),
            ("alpine", "addgroup -g 1000 app", "adduser -u 1000 -G app"),
            ("busybox", "addgroup -g 1000 app", "adduser -u 1000 -G app"),
        ],
    )
    def test_user_creation_renders_idempotent_checks_without_swallowing_failures(
        self, distro: DistroName, expected_group: str, expected_user: str
    ) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False, distro=distro)
            .user(uid=1000, gid=1000, name="app")
            .to_dockerfile()
        )
        run_line = next(line for line in df.splitlines() if line.startswith("RUN "))
        assert "|| true" not in run_line
        assert " | " not in run_line
        assert expected_group in run_line
        assert expected_user in run_line
        assert "[ -d /home/app ]" in run_line

    def test_arg_rejects_invalid_name_and_default(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for build, match in (
            (lambda: base.arg("BAD NAME"), "Invalid arg name"),
            (lambda: base.arg("A\nRUN evil"), "Invalid arg name"),
            (lambda: base.arg("OK", "val\nRUN evil"), "control characters"),
            (lambda: base.arg("OK", "val\tother"), "control characters"),
            (lambda: base.arg("OK", "trailing\\"), "trailing backslash"),
            (lambda: base.arg("OK", "trailing\\   "), "trailing backslash"),
        ):
            with pytest.raises(ValueError, match=match):
                build()

    def test_env_and_arg_reject_non_string_values(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)

        with pytest.raises(ValueError, match="must be a str"):
            base.env({"PORT": 8080})  # type: ignore[dict-item]  # runtime type boundary
        with pytest.raises(ValueError, match="must be a str"):
            base.arg("PORT", 8080)  # type: ignore[arg-type]  # runtime type boundary

    def test_copy_from_image_renders_in_both_buildkit_modes(self) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).copy_from_image(
            _PINNED_UV_COPY_IMAGE,
            ["/uv", "/uvx"],
            "/bin/",
            chown="0:0",
        )
        expected_line = f"COPY --from={_PINNED_UV_COPY_IMAGE} --chown=0:0 /uv /uvx /bin/"
        df_bk = spec.to_dockerfile(buildkit=True)
        df_plain = spec.to_dockerfile(buildkit=False)

        assert df_bk.startswith("# syntax=docker/dockerfile:1.7\n")
        assert expected_line in df_bk
        assert "# syntax=" not in df_plain
        assert df_plain.startswith("FROM debian:bookworm-slim\n")
        assert expected_line in df_plain

    def test_copy_from_image_renders_without_registering_stage(self) -> None:
        spec = ImageSpec.from_registry("debian:bookworm-slim", pin_digest=False).copy_from_image(
            _PINNED_UV_COPY_IMAGE,
            ["/uv", "/uvx"],
            "/bin/",
            chown="0:0",
        )
        df = spec.to_dockerfile()
        assert df.count("\nFROM ") == 1
        assert f"COPY --from={_PINNED_UV_COPY_IMAGE} --chown=0:0 /uv /uvx /bin/" in df

    def test_copy_from_image_rejects_malformed_digest_payload(self) -> None:
        """A digest-pinned COPY --from image must carry a valid digest payload."""
        base = ImageSpec.from_registry("base", pin_digest=False)
        with pytest.raises(ValueError, match="Invalid copy_from_image image digest"):
            base.copy_from_image(
                "ghcr.io/acme/tools:1.0@sha256:no", "/bin/tool", "/usr/local/bin/tool"
            )

    def test_copy_from_image_rejects_bad_inputs(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for build, match in (
            (
                lambda: base.copy_from_image("img\nUSER root", "/a", "/b"),
                "Invalid copy_from_image image",
            ),
            (
                lambda: base.copy_from_image("img:latest", "/a\nUSER root", "/b"),
                "Invalid copy_from_image src",
            ),
            (
                lambda: base.copy_from_image("img:latest", "/a", "/b", chown="root; evil"),
                "Invalid copy_from_image chown",
            ),
        ):
            with pytest.raises(ValueError, match=match):
                build()

    @pytest.mark.parametrize("dest", ["/app/", "./"], ids=["absolute", "workdir-relative"])
    def test_multi_source_copy_with_directory_destination_renders(self, dest: str) -> None:
        spec = ImageSpec(
            base="base",
            pin_digest=False,
            layers=(Copy(src=("a.txt", "b.txt"), dest=dest),),
        )
        assert f"COPY a.txt b.txt {dest}" in spec.to_dockerfile()

    def test_copy_chown_and_multi_source(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).copy(
            ["pyproject.toml", "uv.lock"],
            "/app/",
            content_hash="sha256:abc",
            chown="1000:1000",
        )
        df = spec.to_dockerfile()
        assert "COPY --chown=1000:1000 pyproject.toml uv.lock /app/" in df

    def test_copy_from_stage_chown_and_multi_source(self) -> None:
        builder = ImageSpec.from_registry("node:22", pin_digest=False).with_stage("builder")
        spec = ImageSpec.from_registry("nginx:alpine", pin_digest=False).copy_from_stage(
            builder, ["/app/dist", "/app/public"], "/srv/", chown="nginx:nginx"
        )
        df = spec.to_dockerfile()
        assert "COPY --from=builder --chown=nginx:nginx /app/dist /app/public /srv/" in df

    def test_copy_chown_rejects_invalid_specs(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for bad_chown in ("", "1000:1000; evil", "a:b:c", ":1000", "1000:", "-bad", "u\nUSER root"):
            with pytest.raises(ValueError, match=r"copy chown"):
                base.copy("a.py", "/app/", content_hash="sha256:abc", chown=bad_chown)

    def test_switch_user_emits_bare_user_directive(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).switch_user("cennan")
        df = spec.to_dockerfile()
        assert "USER cennan" in df
        assert "useradd" not in df
        assert "groupadd" not in df

    def test_switch_user_rejects_invalid_spec(self) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for bad_user in ("", "root; id", "app\nRUN evil", "a:b:c"):
            with pytest.raises(ValueError, match=r"switch_user user"):
                base.switch_user(bad_user)

    def test_named_final_stage(self) -> None:
        spec = ImageSpec.from_registry(
            "python:3.12-slim", pin_digest=False, stage_name="runtime"
        ).workdir("/app")
        df = spec.to_dockerfile()
        assert "FROM python:3.12-slim AS runtime\n" in df

    def test_named_final_stage_rejects_invalid_name(self) -> None:
        with pytest.raises(ValueError, match="Invalid stage name"):
            ImageSpec.from_registry("base", pin_digest=False, stage_name="bad\nUSER root")


class TestStopsignalAndShellRendering:
    def test_renders_a_signal_name_with_its_comment(self) -> None:
        df = ImageSpec.from_registry("base", pin_digest=False).stopsignal("SIGQUIT").to_dockerfile()

        assert '# stopsignal("SIGQUIT")\nSTOPSIGNAL SIGQUIT\n' in df

    def test_renders_a_numeric_signal_verbatim(self) -> None:
        df = ImageSpec.from_registry("base", pin_digest=False).stopsignal(9).to_dockerfile()

        assert '# stopsignal("9")\nSTOPSIGNAL 9\n' in df

    def test_renders_shell_as_a_json_array(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-euo", "pipefail", "-c"])
            .to_dockerfile()
        )

        assert (
            '# shell(["/bin/bash", "-euo", "pipefail", "-c"])\n'
            'SHELL ["/bin/bash", "-euo", "pipefail", "-c"]\n'
        ) in df


class TestPosixLayerInsulationFromCustomShell:
    """Built-in POSIX shell-form layers keep running under ``/bin/sh``.

    A custom ``SHELL`` applies to later shell-form instructions, so these layers
    switch to an explicit ``/bin/sh -c`` exec form once one is active while
    keeping their legacy shell form byte-for-byte when it is not.
    """

    def test_user_layer_runs_under_posix_sh_when_a_custom_shell_is_active(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["cmd.exe", "/S", "/C"])
            .user(uid=1000, gid=1000, name="app")
            .to_dockerfile()
        )

        argv = _single_run(df)
        assert argv[:2] == ["/bin/sh", "-c"]
        assert "groupadd -g 1000 app" in argv[2]
        assert "useradd -u 1000 -g 1000" in argv[2]

    def test_user_layer_keeps_shell_form_without_a_custom_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app")
            .to_dockerfile()
        )

        assert "RUN if ! (while IFS=: read -r n" in df
        assert "useradd -u 1000 -g 1000" in df
        assert 'RUN ["/bin/sh"' not in df

    def test_system_user_layer_runs_under_posix_sh_when_a_custom_shell_is_active(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-euo", "pipefail", "-c"])
            .user(uid=999, gid=999, name="app", system=True)
            .to_dockerfile()
        )

        argv = _single_run(df)
        assert argv[:2] == ["/bin/sh", "-c"]
        assert "groupadd -r -g 999 app" in argv[2]
        assert "useradd -r" in argv[2]
        assert "\nUSER 999:999\n" in df

    def test_system_user_layer_keeps_shell_form_without_a_custom_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=999, gid=999, name="app", system=True)
            .to_dockerfile()
        )

        assert "RUN if ! (while IFS=: read -r n" in df
        assert "groupadd -r -g 999 app" in df
        assert 'RUN ["/bin/sh"' not in df

    def test_reuse_user_layer_runs_under_posix_sh_when_a_custom_shell_is_active(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["python3", "-c"])
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .to_dockerfile()
        )

        argv = _single_run(df)
        assert argv[:2] == ["/bin/sh", "-c"]
        assert "/etc/group" in argv[2]
        assert "/etc/passwd" in argv[2]
        assert "\nUSER 1000:1000\n" in df
        assert "\nENV HOME=/home/app\n" in df

    def test_reuse_user_layer_keeps_shell_form_without_a_custom_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .user(uid=1000, gid=1000, name="app", on_conflict="reuse")
            .to_dockerfile()
        )

        run_lines = [line for line in df.splitlines() if line.startswith("RUN ")]
        assert len(run_lines) == 1
        assert not run_lines[0].startswith("RUN [")
        assert "/etc/passwd" in run_lines[0]
        assert 'RUN ["/bin/sh"' not in df

    def test_chown_layer_runs_under_posix_sh_when_a_custom_shell_is_active(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("2000:2000")
            .shell(["cmd.exe", "/S", "/C"])
            .chown("/data")
            .to_dockerfile()
        )

        assert (
            'USER root\nRUN ["/bin/sh", "-c", "mkdir -p /data && chown -R 2000:2000 /data"]\n'
            "USER 2000:2000"
        ) in df

    def test_chown_layer_keeps_shell_form_without_a_custom_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .switch_user("2000:2000")
            .chown("/data")
            .to_dockerfile()
        )

        assert "RUN mkdir -p /data && chown -R 2000:2000 /data" in df
        assert 'RUN ["/bin/sh"' not in df

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_add_python_runs_every_shell_form_step_under_posix_sh(self, buildkit: bool) -> None:
        df = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .shell(["/bin/false"])
            .add_python("3.12")
            .to_dockerfile(buildkit=buildkit)
        )

        run_argvs = [_exec_run_argv(line) for line in df.splitlines() if line.startswith("RUN ")]
        # BuildKit only runs the shared venv step; portable mode also downloads uv.
        assert len(run_argvs) == (1 if buildkit else 2)
        for argv in run_argvs:
            assert argv[:2] == ["/bin/sh", "-c"]
            assert argv[2].strip()

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_add_python_keeps_shell_form_without_a_custom_shell(self, buildkit: bool) -> None:
        df = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .to_dockerfile(buildkit=buildkit)
        )

        assert "RUN uv python install 3.12 && uv venv --python 3.12 /opt/venv" in df
        assert 'RUN ["/bin/sh"' not in df

    def test_non_root_portable_add_python_install_is_insulated(self) -> None:
        df = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False, distro="debian")
            .shell(["/bin/false"])
            .user(uid=1000, gid=1000, name="app")
            .add_python("3.12")
            .to_dockerfile(buildkit=False)
        )

        run_argvs = [_exec_run_argv(line) for line in df.splitlines() if line.startswith("RUN ")]
        # User creation, the portable uv download into the non-root bin directory,
        # and the shared venv step.
        assert len(run_argvs) == 3
        for argv in run_argvs:
            assert argv[:2] == ["/bin/sh", "-c"]
        assert "/home/app/.local/bin" in run_argvs[1][2]

    def test_run_commands_still_honors_the_custom_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .shell(["/bin/bash", "-ec"])
            .run_commands("echo $0")
            .to_dockerfile()
        )

        assert "RUN echo $0" in df
        assert 'RUN ["/bin/sh"' not in df


class TestRunScriptRendering:
    """Multiline scripts render as BuildKit heredocs or the portable equivalent."""

    def test_buildkit_renders_a_quoted_heredoc(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script("set -eu\necho one\necho two\n")
            .to_dockerfile()
        )

        assert "# run_script()\nRUN <<'EOF'\nset -eu\necho one\necho two\nEOF\n" in df

    def test_heredoc_body_keeps_comments_and_indentation_verbatim(self) -> None:
        script = "#!/usr/bin/env python3\n  # indented comment\n\tprint('two spaces above')\n"

        df = ImageSpec.from_registry("base", pin_digest=False).run_script(script).to_dockerfile()

        assert f"RUN <<'EOF'\n{script}EOF\n" in df

    def test_trailing_newline_is_added_once(self) -> None:
        without_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi")
        with_newline = ImageSpec.from_registry("base", pin_digest=False).run_script("echo hi\n")

        expected = "# run_script()\nRUN <<'EOF'\necho hi\nEOF\n"
        assert expected in without_newline.to_dockerfile()
        assert without_newline.to_dockerfile() == with_newline.to_dockerfile()

    def test_portable_renders_the_script_as_the_active_shell_argument(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script("echo one\necho two")
            .to_dockerfile(buildkit=False)
        )

        assert _single_run(df) == ["/bin/sh", "-c", "echo one\necho two\n"]

    def test_buildkit_renders_an_explicit_shell_after_the_delimiter(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)  # noqa: S604  # interpreter argv, not a subprocess shell
            .run_script("import sys\n", shell=["python3", "-u"])
            .to_dockerfile()
        )

        assert '# run_script(shell=["python3", "-u"])\n' in df
        assert "RUN <<'EOF' python3 -u\nimport sys\nEOF\n" in df

    def test_string_shell_is_a_one_argument_argv(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)  # noqa: S604  # interpreter argv, not a subprocess shell
            .run_script("print(1)\n", shell="python3")
            .to_dockerfile()
        )

        assert "# run_script(shell=[\"python3\"])\nRUN <<'EOF' python3\nprint(1)\nEOF\n" in df

    def test_portable_renders_an_explicit_shell_as_a_shell_heredoc(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)  # noqa: S604  # interpreter argv, not a subprocess shell
            .run_script("print(1)\n", shell=["/usr/bin/env", "python3"])
            .to_dockerfile(buildkit=False)
        )

        assert _single_run(df) == [
            "/bin/sh",
            "-c",
            "<<'EOF' /usr/bin/env python3\nprint(1)\nEOF",
        ]

    @pytest.mark.parametrize(
        ("script", "delimiter"),
        [
            pytest.param("echo one\nEOF\necho two\n", "EOF_1", id="plain-delimiter"),
            pytest.param("EOF\nEOF_1\nEOF_2\n", "EOF_3", id="suffixed-delimiters"),
            pytest.param("echo one\n  EOF\n", "EOF_1", id="indented-delimiter"),
        ],
    )
    def test_delimiter_never_collides_with_a_script_line(self, script: str, delimiter: str) -> None:
        df = ImageSpec.from_registry("base", pin_digest=False).run_script(script).to_dockerfile()

        assert f"RUN <<'{delimiter}'\n{script}{delimiter}\n" in df

    def test_never_echoes_the_script_body_in_the_comment(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script("echo super-secret-token\n")
            .to_dockerfile()
        )

        comments = [line for line in df.splitlines() if line.startswith("# run_script")]
        assert comments == ["# run_script()"]

    def test_mounts_render_in_caller_order_before_the_heredoc(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script(
                "make\n",
                mounts=[
                    CacheMount("/var/cache/app", id="team/app"),
                    SecretMount("build_token", required=True),
                ],
            )
            .to_dockerfile()
        )

        assert (
            "RUN --mount=type=cache,target=/var/cache/app,sharing=locked,id=team/app "
            "--mount=type=secret,id=build_token,required=true <<'EOF'\nmake\nEOF\n"
        ) in df

    def test_portable_omits_cache_mounts(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script("make\n", mounts=[CacheMount("/var/cache/app")])
            .to_dockerfile(buildkit=False)
        )

        assert "--mount" not in df
        assert _single_run(df) == ["/bin/sh", "-c", "make\n"]

    def test_portable_rejects_secret_mounts(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "make\n", mounts=[SecretMount("build_token")]
        )

        with pytest.raises(
            ValueError, match=r"run_script\(mounts=\[SecretMount.*requires BuildKit"
        ):
            spec.to_dockerfile(buildkit=False)

    def test_portable_rejects_a_shebang_script(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).run_script(
            "#!/usr/bin/env python3\nprint('hi')\n"
        )

        with pytest.raises(ValueError, match="shebang requires BuildKit"):
            spec.to_dockerfile(buildkit=False)

    def test_portable_accepts_a_shebang_script_with_an_explicit_shell(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)  # noqa: S604  # interpreter argv, not a subprocess shell
            .run_script("#!/usr/bin/env python3\nprint('hi')\n", shell="python3")
            .to_dockerfile(buildkit=False)
        )

        assert _single_run(df) == [
            "/bin/sh",
            "-c",
            "<<'EOF' python3\n#!/usr/bin/env python3\nprint('hi')\nEOF",
        ]

    def test_syntax_none_still_renders_the_buildkit_heredoc(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .run_script("echo hi\n")
            .to_dockerfile(syntax=None)
        )

        assert "# syntax=" not in df
        assert "RUN <<'EOF'\necho hi\nEOF\n" in df


class TestHealthcheckRendering:
    def test_healthcheck_none(self) -> None:
        df = ImageSpec.from_registry("base", pin_digest=False).healthcheck(None).to_dockerfile()
        assert "# healthcheck(None)\nHEALTHCHECK NONE\n" in df

    def test_healthcheck_shell_form_without_options(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .healthcheck("curl -f http://localhost:8000/health || exit 1")
            .to_dockerfile()
        )
        assert "HEALTHCHECK CMD curl -f http://localhost:8000/health || exit 1\n" in df

    def test_healthcheck_exec_form_with_all_options_in_canonical_order(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .healthcheck(
                ["curl", "-f", "http://localhost:8000/health"],
                retries=5,
                start_interval="500ms",
                start_period="1m30s",
                timeout="10s",
                interval="2h",
            )
            .to_dockerfile()
        )
        assert (
            "HEALTHCHECK --interval=2h --timeout=10s --start-period=1m30s "
            "--start-interval=500ms --retries=5 "
            'CMD ["curl", "-f", "http://localhost:8000/health"]\n'
        ) in df

    @pytest.mark.parametrize(
        "duration",
        ["10ns", "25us", "50µs", "500ms", "10s", "1m30s", "2h15m30s500ms"],
    )
    def test_healthcheck_valid_duration_units(self, duration: str) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .healthcheck(["true"], interval=duration)
            .to_dockerfile()
        )
        assert f"HEALTHCHECK --interval={duration} CMD " in df

    @pytest.mark.parametrize(
        "bad_duration",
        [
            "",
            "10",
            "10d",
            "-5s",
            "1.5s",
            " 10s",
            "10s ",
            "10 s",
            "10s\n",
            "10s\nUSER root",
            "10s; touch /pwned",
            "10s && id",
        ],
    )
    def test_healthcheck_rejects_invalid_durations(self, bad_duration: str) -> None:
        base = ImageSpec.from_registry("base", pin_digest=False)
        for kw in ("interval", "timeout", "start_period", "start_interval"):
            with pytest.raises(ValueError, match=rf"healthcheck {kw}"):
                base.healthcheck(["true"], **{kw: bad_duration})  # type: ignore[arg-type]  # runtime type boundary

    @pytest.mark.parametrize(
        ("bad_retries", "match"),
        [
            (0, "must be >= 1"),
            (-1, "must be >= 1"),
            (True, "must be an int"),
            (False, "must be an int"),
            ("3", "must be an int"),
        ],
    )
    def test_healthcheck_rejects_invalid_retries(self, bad_retries: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            ImageSpec.from_registry("base", pin_digest=False).healthcheck(
                ["true"],
                retries=bad_retries,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        ("bad_cmd", "match"),
        [
            ("curl http://localhost/\nRUN touch /pwned", "control characters"),
            ("curl http://localhost/\rUSER root", "control characters"),
            ("curl\thttp://localhost/", "control characters"),
            ("curl http://localhost/\x00", "control characters"),
            ("curl http://localhost/\x7f", "control characters"),
            ("curl http://localhost/ \\", "trailing backslash"),
        ],
    )
    def test_healthcheck_shell_cmd_rejects_control_chars_and_continuation(
        self, bad_cmd: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ImageSpec.from_registry("base", pin_digest=False).healthcheck(bad_cmd)

    def test_healthcheck_exec_cmd_escapes_newline_in_comment(self) -> None:
        df = (
            ImageSpec.from_registry("base", pin_digest=False)
            .healthcheck(["sh", "-c", "x\nRUN touch /pwned #"])
            .to_dockerfile()
        )
        assert "\nRUN" not in df
        assert 'HEALTHCHECK CMD ["sh", "-c", "x\\nRUN touch /pwned #"]\n' in df

    def test_direct_healthcheck_none_with_options_rejected_eagerly(self) -> None:
        with pytest.raises(ValueError, match="does not accept timing/retry options"):
            Healthcheck(cmd=None, interval="10s")


class TestLabelRendering:
    def test_label_renders_sorted_always_quoted_directives(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).label(
            {
                "org.opencontainers.image.version": "1.2.3",
                "app.kubernetes.io/name": "assay",
                "a": "",
                "com.example.note": 'say "hi" $USER \\x café 日本語 don\'t',
            }
        )
        df = spec.to_dockerfile()
        lines = df.splitlines()
        label_lines = [line for line in lines if line.startswith("LABEL ")]
        assert label_lines == [
            'LABEL a=""',
            'LABEL app.kubernetes.io/name="assay"',
            'LABEL com.example.note="say \\"hi\\" \\$USER \\\\x café 日本語 don\'t"',
            'LABEL org.opencontainers.image.version="1.2.3"',
        ]
        assert '# label({"a": "", "app.kubernetes.io/name": "assay",' in df

    def test_multiple_label_calls_render_in_layer_order(self) -> None:
        spec = (
            ImageSpec.from_registry("base", pin_digest=False)
            .label({"org.opencontainers.image.title": "first"})
            .workdir("/app")
            .label({"org.opencontainers.image.version": "2.0.0"})
        )
        df = spec.to_dockerfile()
        first_idx = df.index('LABEL org.opencontainers.image.title="first"')
        workdir_idx = df.index("WORKDIR /app")
        second_idx = df.index('LABEL org.opencontainers.image.version="2.0.0"')
        assert first_idx < workdir_idx < second_idx

    def test_label_expand_leaves_dollar_references_unescaped(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).label(
            {
                "org.opencontainers.image.revision": "$GIT_SHA",
                "org.opencontainers.image.version": "${BUILD_VERSION}-dev",
            },
            expand=True,
        )
        label_lines = [
            line for line in spec.to_dockerfile().splitlines() if line.startswith("LABEL ")
        ]
        assert label_lines == [
            'LABEL org.opencontainers.image.revision="$GIT_SHA"',
            'LABEL org.opencontainers.image.version="${BUILD_VERSION}-dev"',
        ]

    def test_label_expand_still_quotes_and_escapes_backslashes_and_quotes(self) -> None:
        spec = ImageSpec.from_registry("base", pin_digest=False).label(
            {"com.example.note": 'say "hi" \\x $USER'},
            expand=True,
        )
        label_lines = [
            line for line in spec.to_dockerfile().splitlines() if line.startswith("LABEL ")
        ]
        assert label_lines == ['LABEL com.example.note="say \\"hi\\" \\\\x $USER"']


class TestSyntaxDirective:
    """``to_dockerfile(syntax=...)`` controls the ``# syntax=`` parser directive."""

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_default_syntax_directive_is_emitted_once_in_buildkit_and_omitted_in_portable_mode(
        self, buildkit: bool
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")
        df = spec.to_dockerfile(buildkit=buildkit)

        if buildkit:
            assert df.startswith("# syntax=docker/dockerfile:1.7\nFROM alpine:3.20\n")
            assert df.count("# syntax=") == 1
        else:
            assert df.startswith("FROM alpine:3.20\n")
            assert "# syntax=" not in df

    def test_syntax_none_omits_header_while_retaining_buildkit_features(self) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile(syntax=None)

        assert df.startswith("FROM python:3.12-slim\n")
        assert "# syntax=" not in df
        # Dropping the parser directive must not silently drop BuildKit features
        # that BuildKit's built-in frontend already supports without it.
        assert "--mount=type=cache,target=/root/.cache/uv,sharing=locked" in df
        assert "COPY --from=ghcr.io/astral-sh/uv:" in df

    def test_copy_parents_promotes_an_omitted_syntax_directive(self) -> None:
        """``COPY --parents`` is stable from ``docker/dockerfile:1.20`` onwards."""
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        df = spec.to_dockerfile()

        assert df.startswith("# syntax=docker/dockerfile:1.20\nFROM alpine:3.20\n")
        assert df.count("# syntax=") == 1

    @pytest.mark.parametrize(
        "syntax",
        ["docker/dockerfile:1.7", None],
        ids=["explicit-default", "omitted-directive"],
    )
    def test_an_explicit_syntax_is_never_promoted_for_copy_parents(
        self, syntax: str | None
    ) -> None:
        """Choosing the frontend stays the caller's decision."""
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).copy(
            "packages/a/pyproject.toml", "/app/", content_hash="sha256:abc", parents=True
        )

        df = spec.to_dockerfile(syntax=syntax)

        if syntax is None:
            assert "# syntax=" not in df
            assert df.startswith("FROM alpine:3.20\n")
        else:
            assert df.startswith(f"# syntax={syntax}\nFROM alpine:3.20\n")

    @pytest.mark.parametrize(
        "syntax",
        [
            "docker/dockerfile:1.10",
            f"docker/dockerfile:1.7@{_sha256_digest('ab')}",
        ],
        ids=["custom-version", "digest-pinned"],
    )
    def test_custom_syntax_emitted_exactly_once_at_the_top(self, syntax: str) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")
        df = spec.to_dockerfile(syntax=syntax)

        assert df.startswith(f"# syntax={syntax}\nFROM alpine:3.20\n")
        assert df.count("# syntax=") == 1

    def test_syntax_identity_follows_the_syntax_passed_to_hash_and_tag(self) -> None:
        """A syntax override is part of identity only when hash/tag are asked to use it."""
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .uv_pip_install("httpx")
        )
        default_hash = spec.content_hash(client=None)
        default_tag = spec.tag("app", client=None)

        for syntax in (
            None,
            "docker/dockerfile:1.10",
            f"docker/dockerfile:1.7@{_sha256_digest('ab')}",
        ):
            assert spec.content_hash(client=None, syntax=syntax) != default_hash
            assert spec.tag("app", client=None, syntax=syntax) != default_tag
            # Rendering still defaults to its own syntax argument; a Dockerfile
            # rendered with an override does not silently change an unrelated hash.
            spec.to_dockerfile(syntax=syntax)
            assert spec.content_hash(client=None) == default_hash
            assert spec.tag("app", client=None) == default_tag

    @pytest.mark.parametrize("syntax", [None, "docker/dockerfile:1.10"], ids=["none", "custom"])
    def test_buildkit_false_is_the_master_portable_switch_and_omits_the_header(
        self, syntax: str | None
    ) -> None:
        spec = (
            ImageSpec.from_registry("python:3.12-slim", pin_digest=False)
            .add_python("3.12")
            .uv_pip_install("httpx")
        )
        df = spec.to_dockerfile(buildkit=False, syntax=syntax)

        assert df.startswith("FROM python:3.12-slim\n")
        assert "# syntax=" not in df
        assert "--mount=type=cache" not in df

    @pytest.mark.parametrize(
        "syntax",
        [
            7,
            "",
            "   ",
            "docker/dockerfile:1.7\nUSER root",
            "# syntax=docker/dockerfile:1.7",
            "docker/dockerfile:1.7;rm -rf /",
            "docker/dockerfile:1.7@sha256:ab",
        ],
        ids=[
            "non-str",
            "empty",
            "whitespace",
            "newline-injection",
            "directive-prefix",
            "shell-metacharacters",
            "malformed-digest",
        ],
    )
    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_invalid_syntax_is_rejected_in_both_buildkit_modes(
        self, syntax: object, buildkit: bool
    ) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False)

        with pytest.raises(ValueError, match="syntax"):
            spec.to_dockerfile(
                buildkit=buildkit,
                syntax=syntax,  # type: ignore[arg-type]  # runtime type boundary
            )


class TestDockerfileHeaderPresentation:
    """``header=`` prepends documentary comment lines without touching the body."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("alpine:3.20", pin_digest=False).run_commands("echo hi")

    def test_header_is_placed_after_the_syntax_directive_with_a_blank_line(self) -> None:
        df = self._spec().to_dockerfile(header=["DO NOT EDIT — generated", "Owner: platform"])

        assert df.startswith(
            "# syntax=docker/dockerfile:1.7\n"
            "# DO NOT EDIT — generated\n"
            "# Owner: platform\n"
            "\n"
            "FROM alpine:3.20\n"
        )
        assert df.count("# Owner: platform") == 1

    @pytest.mark.parametrize(
        ("buildkit", "syntax"),
        [
            pytest.param(True, None, id="no-syntax-directive"),
            pytest.param(False, None, id="portable"),
        ],
    )
    def test_header_starts_the_file_when_no_syntax_directive_is_emitted(
        self, buildkit: bool, syntax: str | None
    ) -> None:
        df = self._spec().to_dockerfile(buildkit=buildkit, syntax=syntax, header="DO NOT EDIT")

        assert df.startswith("# DO NOT EDIT\n\nFROM alpine:3.20\n")
        assert "# syntax=" not in df

    def test_header_lines_are_normalized_into_comments(self) -> None:
        df = self._spec().to_dockerfile(header=["owner: platform", "  ", "## note"])

        assert "# owner: platform\n#\n## note\n\nFROM alpine:3.20\n" in df

    def test_omitting_the_header_adds_no_bytes_or_blank_lines(self) -> None:
        spec = self._spec()

        assert spec.to_dockerfile() == spec.to_dockerfile(header=None)
        assert spec.to_dockerfile(comments=True) == spec.to_dockerfile()


class TestGlobalArgPrelude:
    """File-global ``ARG`` declarations render once before the first ``FROM``."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("alpine:3.20", pin_digest=False).global_arg("APP", "app1")

    def test_prelude_follows_the_syntax_directive_and_precedes_the_stage(self) -> None:
        assert (
            self._spec()
            .to_dockerfile()
            .startswith("# syntax=docker/dockerfile:1.7\nARG APP=app1\n\nFROM alpine:3.20\n")
        )

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_prelude_renders_in_both_rendering_modes(self, buildkit: bool) -> None:
        df = self._spec().run_commands("echo hi").to_dockerfile(buildkit=buildkit)

        assert df.count("ARG APP=app1") == 1
        assert df.index("ARG APP=app1") < df.index("FROM alpine:3.20")
        if not buildkit:
            assert df.startswith("ARG APP=app1\n\nFROM alpine:3.20\n")

    def test_header_precedes_the_prelude_with_one_blank_line_each(self) -> None:
        df = self._spec().to_dockerfile(header=["Owner: platform"])

        assert df.startswith(
            "# syntax=docker/dockerfile:1.7\n"
            "# Owner: platform\n"
            "\n"
            "ARG APP=app1\n"
            "\n"
            "FROM alpine:3.20\n"
        )

    def test_prelude_keeps_declaration_order_and_collapses_exact_duplicates(self) -> None:
        spec = (
            self._spec()
            .global_arg("TIER", "web")
            .global_arg("APP", "app1")
            .global_arg("REGION", "eu")
        )

        lines = spec.to_dockerfile().splitlines()
        prelude = [line for line in lines if line.startswith("ARG ")]

        assert prelude == ["ARG APP=app1", "ARG TIER=web", "ARG REGION=eu"]

    def test_prelude_has_no_generated_annotation_and_survives_comment_suppression(self) -> None:
        df = self._spec().global_arg("NO_DEFAULT").to_dockerfile(comments=False)

        assert "ARG APP=app1" in df
        assert "ARG NO_DEFAULT\n" in df
        assert "# arg(" not in df

    def test_prelude_values_use_the_in_stage_arg_quoting_and_expansion_rules(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False)
            .global_arg("LITERAL", "abc$def")
            .global_arg("SUB", "$BASE/app", expand=True)
            .global_arg("WITH_SPACES", "hello world")
        )

        df = spec.to_dockerfile()

        assert 'ARG LITERAL="abc\\$def"\n' in df
        assert "ARG SUB=$BASE/app\n" in df
        assert 'ARG WITH_SPACES="hello world"\n' in df

    def test_multistage_prelude_is_emitted_once_before_the_first_stage(self) -> None:
        base = ImageSpec.from_registry("alpine:3.20", pin_digest=False).global_arg("APP", "app1")
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .global_arg("TIER", "web")
            .copy_from_stage(base.with_stage("base"), "/app", "/app")
        )

        df = runtime.to_dockerfile()

        assert df.count("ARG APP=app1") == 1
        assert df.count("ARG TIER=web") == 1
        assert df.startswith(
            "# syntax=docker/dockerfile:1.7\nARG APP=app1\nARG TIER=web\n\nFROM alpine:3.20 AS base\n"
        )

    def test_global_arg_is_not_injected_into_a_stage_scope(self) -> None:
        stage = self._spec().with_stage("base")
        runtime = ImageSpec.from_stage(stage).run_commands('echo "$APP"')

        runtime_body = runtime.to_dockerfile().split("FROM base\n", 1)[1]

        assert "ARG APP" not in runtime_body

        explicit = runtime.arg("APP").to_dockerfile().split("FROM base\n", 1)[1]
        assert "ARG APP\n" in explicit

    def test_expandable_copy_redeclares_the_global_arg_in_the_consuming_stage(self) -> None:
        builder = self._spec().arg("APP").with_stage("builder")
        runtime = (
            ImageSpec.from_registry("nginx:alpine", pin_digest=False)
            .arg("APP")
            .copy_from_stage(builder, "/out/$APP", "/srv/", expand=True)
        )

        dockerfile = runtime.to_dockerfile(comments=False)
        runtime_body = dockerfile.split("FROM nginx:alpine\n", 1)[1]

        assert dockerfile.count("ARG APP=app1") == 1
        assert "ARG APP\n\nCOPY --from=builder /out/$APP /srv/" in runtime_body


class TestLayerCommentSuppression:
    """``comments=False`` drops only generated annotations, never directives or bodies."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("alpine:3.20", pin_digest=False)

    def test_generated_annotations_are_dropped_and_directives_kept(self) -> None:
        spec = self._spec().stopsignal("SIGTERM").run_commands("echo hi")

        df = spec.to_dockerfile(comments=False)

        assert "# stopsignal" not in df
        assert "# run_commands" not in df
        assert "STOPSIGNAL SIGTERM\n" in df
        assert "RUN echo hi\n" in df

    def test_comment_only_layers_leave_no_blank_separators(self) -> None:
        df = (
            self._spec()
            .entrypoint(None)
            .cmd(None)
            .env({})
            .run_commands("echo hi")
            .env({})
            .to_dockerfile(comments=False)
        )

        assert df == "# syntax=docker/dockerfile:1.7\nFROM alpine:3.20\n\nRUN echo hi\n"

    def test_suppression_keeps_the_directive_header_and_heredoc_body_comments(self) -> None:
        script = "#!/bin/sh\n# keep me inside the body\nprintf 'hi\\n'\n"

        df = self._spec().run_script(script).to_dockerfile(header="DO NOT EDIT", comments=False)

        assert df.startswith("# syntax=docker/dockerfile:1.7\n# DO NOT EDIT\n\nFROM alpine:3.20\n")
        assert f"RUN <<'EOF'\n{script}EOF\n" in df
        assert "# run_script" not in df

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_empty_annotation_layers_add_no_lines_in_either_mode(self, buildkit: bool) -> None:
        df = (
            self._spec()
            .healthcheck(None)
            .entrypoint(None)
            .run_commands("echo hi")
            .to_dockerfile(buildkit=buildkit, comments=False)
        )

        assert "# healthcheck" not in df
        assert "# entrypoint" not in df
        assert "HEALTHCHECK NONE\n" in df
        assert df.endswith("RUN echo hi\n")


class TestStageAndInstructionComments:
    """Rationale comments render next to their instruction and never reach identity."""

    @staticmethod
    def _spec() -> ImageSpec:
        return ImageSpec.from_registry("alpine:3.20", pin_digest=False)

    def test_instruction_comments_render_each_slot_and_a_trailing_comment(self) -> None:
        spec = (
            self._spec()
            .comment("Build tooling only.")
            .run_commands("echo build")
            .comment("Runtime rationale.")
            .comment("Second line of it.")
            .cmd(["echo", "run"])
            .comment("Trailing note.")
        )

        assert spec.to_dockerfile(comments=False).endswith(
            "FROM alpine:3.20\n"
            "\n"
            "# Build tooling only.\n"
            "RUN echo build\n"
            "\n"
            "# Runtime rationale.\n"
            "# Second line of it.\n"
            'CMD ["echo", "run"]\n'
            "\n"
            "# Trailing note.\n"
        )

    def test_comments_survive_annotation_suppression_only_as_user_lines(self) -> None:
        spec = self._spec().comment("Why this step.").run_commands("echo hi")

        assert spec.to_dockerfile() == (
            "# syntax=docker/dockerfile:1.7\n"
            "FROM alpine:3.20\n"
            "\n"
            "# Why this step.\n"
            '# run_commands("echo hi")\n'
            "RUN echo hi\n"
        )
        assert spec.to_dockerfile(comments=False) == (
            "# syntax=docker/dockerfile:1.7\nFROM alpine:3.20\n\n# Why this step.\nRUN echo hi\n"
        )

    @pytest.mark.parametrize("buildkit", [True, False], ids=["buildkit", "portable"])
    def test_stage_comment_renders_directly_above_from(self, buildkit: bool) -> None:
        spec = ImageSpec.from_registry(
            "alpine:3.20", pin_digest=False, comment=["Toolchain stage.", "Dropped later."]
        ).run_commands("echo hi")

        df = spec.to_dockerfile(buildkit=buildkit)

        assert "# Toolchain stage.\n# Dropped later.\nFROM alpine:3.20\n" in df
        assert df.split("FROM alpine:3.20\n", 1)[1] == '\n# run_commands("echo hi")\nRUN echo hi\n'

    def test_stage_comment_starts_line_one_without_a_prelude(self) -> None:
        spec = ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="Air-gapped build.")

        assert spec.to_dockerfile(buildkit=False, syntax=None) == (
            "# Air-gapped build.\nFROM alpine:3.20\n"
        )

    def test_stage_comment_follows_the_header_and_global_arg_prelude(self) -> None:
        spec = (
            ImageSpec.from_registry("alpine:3.20", pin_digest=False, comment="Stage rationale.")
            .global_arg("APP", "app1")
            .comment("One step.")
            .run_commands("echo hi")
        )

        assert spec.to_dockerfile(header="Owner: platform") == (
            "# syntax=docker/dockerfile:1.7\n"
            "# Owner: platform\n"
            "\n"
            "ARG APP=app1\n"
            "\n"
            "# Stage rationale.\n"
            "FROM alpine:3.20\n"
            "\n"
            "# One step.\n"
            '# run_commands("echo hi")\n'
            "RUN echo hi\n"
        )

    def test_a_comment_cannot_declare_a_parser_directive(self) -> None:
        with pytest.raises(SpecValidationError, match="parser directive"):
            ImageSpec.from_registry(
                "alpine:3.20", pin_digest=False, comment="syntax=docker/dockerfile:1.10"
            )
        with pytest.raises(SpecValidationError, match="parser directive"):
            ImageSpec.from_registry("alpine:3.20", pin_digest=False).comment("# escape=\\")

    def test_a_comment_requires_text_to_render(self) -> None:
        with pytest.raises(SpecValidationError, match="comment cannot be None"):
            self._spec().comment(None)  # type: ignore[arg-type]  # runtime type boundary
        with pytest.raises(SpecValidationError, match="comment cannot be empty"):
            self._spec().comment("   ")

    @pytest.mark.parametrize(
        "layer_comments",
        [
            pytest.param(((2, ("# beyond the last layer",)),), id="slot-past-the-last-layer"),
            pytest.param(((0, ("# first",)), (0, ("# second",))), id="repeated-slot"),
            pytest.param(((0, ("RUN evil",)),), id="line-that-is-not-a-comment"),
            pytest.param(((0, ("# first\nRUN evil",)),), id="comment-line-carrying-a-newline"),
        ],
    )
    def test_comment_metadata_invariants_are_revalidated_at_construction(
        self, layer_comments: tuple[tuple[int, tuple[str, ...]], ...]
    ) -> None:
        commented = self._spec().run_commands("echo hi").comment("Why this step.")

        with pytest.raises(SpecValidationError, match="layer comment"):
            replace(commented, _layer_comments=layer_comments)

    @pytest.mark.parametrize(
        "stage_comment",
        [
            pytest.param(("RUN evil",), id="not-a-comment"),
            pytest.param(("# syntax=docker/dockerfile:1.10",), id="parser-directive"),
            pytest.param(("# lone \ud800 surrogate",), id="lone-surrogate"),
        ],
    )
    def test_stage_comment_metadata_must_hold_normalized_comment_lines(
        self, stage_comment: tuple[str, ...]
    ) -> None:
        with pytest.raises(SpecValidationError, match="stage comment"):
            replace(self._spec(), _stage_comment=stage_comment)

    def test_instruction_comment_metadata_requires_at_least_one_line(self) -> None:
        with pytest.raises(SpecValidationError, match="layer comment"):
            replace(self._spec(), _layer_comments=((0, ()),))

    def test_a_comment_slot_stays_within_the_layers_it_was_attached_to(self) -> None:
        commented = self._spec().run_commands("echo hi").comment("Why this step.")

        with pytest.raises(SpecValidationError, match="outside the 0 instructions"):
            replace(commented, layers=())
