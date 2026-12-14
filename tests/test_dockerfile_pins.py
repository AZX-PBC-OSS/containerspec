"""Behavioural tests for reading Dockerfile digest pins into ``resolved_digests``."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType

import pytest

from containerspec import (
    SpecValidationError,
    load_dockerfile_pins,
    match_dockerfile_pin,
    parse_dockerfile_pins,
)
from containerspec._dockerfile_pins import _MAX_DOCKERFILE_BYTES, _MAX_SHELL_WORD_CHARS
from tests.conftest import _sha256_digest

_BASE = _sha256_digest("a1")
_TOOL = _sha256_digest("b2")
_CACHE = _sha256_digest("c3")
_EVIL = _sha256_digest("ff")


class TestParseDockerfilePins:
    def test_extracts_from_copy_and_mount_pins_in_first_seen_order(self) -> None:
        text = (
            "# syntax=docker/dockerfile:1.7\n"
            f"FROM python:3.12-slim@{_BASE} AS base\n"
            f"COPY --from=ghcr.io/acme/tools:1.2@{_TOOL} /bin/tool /usr/local/bin/tool\n"
            f"RUN --mount=type=cache,target=/root/.cache,from=ghcr.io/acme/cache:1@{_CACHE} true\n"
        )

        pins = parse_dockerfile_pins(text)

        assert pins == {
            "python:3.12-slim": _BASE,
            "ghcr.io/acme/tools:1.2": _TOOL,
            "ghcr.io/acme/cache:1": _CACHE,
        }
        assert list(pins) == [
            "python:3.12-slim",
            "ghcr.io/acme/tools:1.2",
            "ghcr.io/acme/cache:1",
        ]

    @pytest.mark.parametrize(
        ("reference", "expected_key"),
        [
            pytest.param(f"python@{_BASE}", "python", id="repository-without-tag"),
            pytest.param(f"python:3.12-slim@{_BASE}", "python:3.12-slim", id="tagged"),
            pytest.param(
                f"docker.io/library/python:3.12-slim@{_BASE}",
                "docker.io/library/python:3.12-slim",
                id="registry-qualified",
            ),
            pytest.param(
                f"localhost:5000/team/app:1@{_BASE}", "localhost:5000/team/app:1", id="host-port"
            ),
        ],
    )
    def test_keeps_the_reference_spelling_before_the_digest(
        self, reference: str, expected_key: str
    ) -> None:
        assert parse_dockerfile_pins(f"FROM {reference}\n") == {expected_key: _BASE}

    def test_ignores_unpinned_stage_numeric_and_variable_references(self) -> None:
        text = (
            "FROM python:3.12-slim\n"
            "FROM builder AS second\n"
            "COPY --from=0 /a /b\n"
            "COPY --from=builder /a /b\n"
            "COPY --from=${TOOLS_IMAGE} /a /b\n"
            "RUN --mount=type=bind,from=${TOOLS_IMAGE},target=/tools true\n"
            "ONBUILD COPY --from=tool:1 /a /b\n"
        )

        assert parse_dockerfile_pins(text) == {}

    @pytest.mark.parametrize(
        "flags",
        [
            pytest.param("", id="no-flags"),
            pytest.param("--platform=linux/amd64 ", id="inline-platform"),
            pytest.param("--platform linux/arm64 ", id="separate-platform-value"),
        ],
    )
    def test_reads_a_pinned_image_after_from_flags(self, flags: str) -> None:
        text = f"FROM {flags}python:3.12-slim@{_BASE} AS base\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_reads_copy_from_alongside_the_other_copy_flags(self) -> None:
        text = f"COPY --chown=1000:1000 --chmod=0755 --link --from=tool:1@{_TOOL} /a /b\n"

        assert parse_dockerfile_pins(text) == {"tool:1": _TOOL}

    @pytest.mark.parametrize(
        ("instruction", "expected"),
        [
            pytest.param(
                f"FROM -- python:3.12-slim@{_BASE}",
                {"python:3.12-slim": _BASE},
                id="from",
            ),
            pytest.param(f"COPY -- --from=tool:1@{_TOOL} /a /b", {}, id="copy"),
            pytest.param(
                f"RUN -- --mount=type=bind,from=tool:1@{_TOOL},target=/x",
                {},
                id="run",
            ),
        ],
    )
    def test_flag_sentinel_ends_option_scanning(
        self, instruction: str, expected: dict[str, str]
    ) -> None:
        assert parse_dockerfile_pins(f"{instruction}\n") == expected

    def test_reads_a_flag_value_written_as_a_separate_word(self) -> None:
        text = (
            f"COPY --from tool:1@{_TOOL} /a /b\n"
            f"RUN --mount type=bind,from=asset:1@{_CACHE},target=/x true\n"
        )

        assert parse_dockerfile_pins(text) == {"tool:1": _TOOL, "asset:1": _CACHE}

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param('FROM "tool:1@' + _TOOL + '"', id="from"),
            pytest.param('COPY --from="tool:1@' + _TOOL + '" /a /b', id="copy"),
            pytest.param(
                'RUN --mount="type=bind,from=tool:1@' + _TOOL + ',target=/x" true',
                id="run-mount",
            ),
            pytest.param(
                'RUN --mount=type=bind,from="tool:1@' + _TOOL + '",target=/x true',
                id="run-mount-from",
            ),
            pytest.param(
                'RUN --mount=type="bind",from=tool:1@' + _TOOL + ",target=/x true",
                id="run-mount-type",
            ),
            pytest.param(
                "RUN --mount=type=bind,'from=tool:1@" + _TOOL + "',target=/x true",
                id="run-mount-quoted-from-field",
            ),
            pytest.param(
                "RUN --mount='type=bind,from=tool:1@" + _TOOL + "',target=/x true",
                id="run-mount-quoted-leading-fields",
            ),
        ],
    )
    def test_reads_shell_quoted_pin_values(self, instruction: str) -> None:
        assert parse_dockerfile_pins(f"{instruction}\n") == {"tool:1": _TOOL}

    @pytest.mark.parametrize(
        "line",
        [
            pytest.param("COPY --from= /a /b", id="empty-inline-value"),
            pytest.param("COPY --from", id="missing-value"),
            pytest.param("COPY --from=a:1 --from=b:2 /a /b", id="repeated-flag"),
        ],
    )
    def test_rejects_duplicate_or_valueless_copy_from(self, line: str) -> None:
        with pytest.raises(SpecValidationError, match="--from"):
            parse_dockerfile_pins(f"{line}\n")

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param("type=bind,from={ref}", id="bind"),
            pytest.param("from={ref}", id="defaults-to-bind"),
            pytest.param("type=cache,target=/cache,from={ref}", id="cache"),
            pytest.param("type=BIND,from={ref}", id="uppercase-bind"),
            pytest.param("type=CACHE,target=/cache,from={ref}", id="uppercase-cache"),
            pytest.param("type=bind,from={ref},source=.,target=/src,rw", id="bare-rw-option"),
        ],
    )
    def test_reads_the_mount_source_for_bind_and_cache_mounts(self, options: str) -> None:
        reference = f"tool:1@{_TOOL}"

        assert parse_dockerfile_pins(f"RUN --mount={options.format(ref=reference)} true\n") == {
            "tool:1": _TOOL
        }

    @pytest.mark.parametrize("mount_type", ["secret", "ssh", "tmpfs", "unknown"])
    def test_ignores_mount_types_that_carry_no_image_source(self, mount_type: str) -> None:
        text = f"RUN --mount=type={mount_type},from=evil:1@{_EVIL},target=/x true\n"

        assert parse_dockerfile_pins(text) == {}

    def test_ignores_a_single_quoted_mount_type_field(self) -> None:
        text = f"RUN --mount='type=secret',from=evil:1@{_EVIL},target=/x true\n"

        assert parse_dockerfile_pins(text) == {}

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param("type=cache,target=/root/.cache", id="cache-without-source"),
            pytest.param("type=bind,source=.,target=/src", id="host-bind"),
        ],
    )
    def test_ignores_mounts_that_name_no_source_image(self, options: str) -> None:
        assert parse_dockerfile_pins(f"RUN --mount={options} true\n") == {}

    def test_reads_a_mount_listed_after_another_run_flag(self) -> None:
        text = f"RUN --network=host --mount=type=bind,from=tool:1@{_TOOL},target=/x true\n"

        assert parse_dockerfile_pins(text) == {"tool:1": _TOOL}

    def test_stops_scanning_flags_at_the_first_command_word(self) -> None:
        text = f"RUN echo --mount=type=bind,from=evil:1@{_EVIL},target=/x\n"

        assert parse_dockerfile_pins(text) == {}

    @pytest.mark.parametrize(
        ("options", "expected"),
        [
            pytest.param(
                f"type=cache,target=/a,target=/b,from=tool:1@{_TOOL}",
                {"tool:1": _TOOL},
                id="duplicate-target-last-wins",
            ),
            pytest.param(
                f"type=cache,type=none,from=tool:1@{_TOOL}",
                {},
                id="repeated-type-last-none-wins",
            ),
            pytest.param(
                f"type=none,type=cache,from=tool:1@{_TOOL}",
                {"tool:1": _TOOL},
                id="repeated-type-last-cache-wins",
            ),
            pytest.param(
                f"type=bind,from=tool:1@{_TOOL},from=tool:1@{_TOOL},target=/x",
                {"tool:1": _TOOL},
                id="repeated-identical-pinned-from",
            ),
            pytest.param(
                "type=bind,from=stage1,from=stage2,target=/x",
                {},
                id="repeated-unpinned-from",
            ),
            pytest.param("type=cache,from=,target=/x", {}, id="empty-from"),
            pytest.param('type=bind,from="",target=/x', {}, id="quoted-empty-from"),
        ],
    )
    def test_follows_buildkit_mount_option_semantics(
        self, options: str, expected: dict[str, str]
    ) -> None:
        assert parse_dockerfile_pins(f"RUN --mount={options} true\n") == expected

    @pytest.mark.parametrize(
        ("options", "problem"),
        [
            pytest.param(
                f"type=bind,from=tool:1@{_TOOL},from=tool:2@{_CACHE},target=/x",
                "repeats 'from'",
                id="conflicting-pinned-from",
            ),
            pytest.param(
                f"type=bind,from=tool:1@{_TOOL},from=builder,target=/x",
                "repeats 'from'",
                id="conflicting-pinned-and-stage-from",
            ),
            pytest.param(
                f"type=bind,from=tool:1@{_TOOL},from=,target=/x",
                "repeats 'from'",
                id="conflicting-pinned-and-empty-from",
            ),
            pytest.param("type=cache,,target=/x", "empty name", id="empty-option"),
            pytest.param('"type=cache"x,target=/x', "malformed option list", id="bad-csv"),
        ],
    )
    def test_rejects_malformed_mount_options(self, options: str, problem: str) -> None:
        with pytest.raises(SpecValidationError, match=problem):
            parse_dockerfile_pins(f"RUN --mount={options} true\n")

    def test_rejects_a_mount_flag_without_its_specification(self) -> None:
        with pytest.raises(SpecValidationError, match="missing its mount options"):
            parse_dockerfile_pins("RUN --mount\n")

    @pytest.mark.parametrize("marker", ["<<EOF", "0<<EOF", "3<<EOF", "3<<-EOF", "<<-EOF", "<< EOF"])
    def test_skips_heredoc_bodies_instead_of_reading_them_as_instructions(
        self, marker: str
    ) -> None:
        text = f"RUN cat {marker}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_skips_multiple_heredocs_and_tab_stripped_terminators(self) -> None:
        text = (
            "RUN <<-FIRST cat <<SECOND\n"
            f"FROM evil:1@{_EVIL}\n"
            "\tFIRST\n"
            "body\n"
            "SECOND\n"
            f"FROM python:3.12-slim@{_BASE}\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "marker",
        [
            pytest.param("<<'EOF'", id="single-quoted"),
            pytest.param('<<"EOF"', id="double-quoted"),
            pytest.param("<<EO'F'", id="partially-single-quoted"),
            pytest.param('<<E"OF"', id="partially-double-quoted"),
            pytest.param("<<\\EOF", id="escaped"),
        ],
    )
    def test_reads_quoted_and_escaped_heredoc_delimiters(self, marker: str) -> None:
        text = f"RUN cat {marker}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("echo $((1 << 2))", id="unspaced-dollar-arithmetic"),
            pytest.param("x=$(( 1 << 4 )) && echo $x", id="spaced-assignment"),
            pytest.param("echo $(( 1<<2 ))", id="spaced-shift-alone"),
            pytest.param("echo $(( (1 + 1) << 2 ))", id="nested-parentheses"),
            pytest.param("echo $(( $(echo 1) << 2 ))", id="command-substitution"),
            pytest.param("echo $(( ${x:-(} + 1 << 2 ))", id="parameter-open-parenthesis"),
            pytest.param("echo $(( ${x:-)} + 1 << 2 ))", id="parameter-close-parenthesis"),
            pytest.param("echo ${x:-$((1 << 2))}", id="arithmetic-inside-parameter"),
            pytest.param("(( x = 1 << 4 )) && echo $x", id="statement-arithmetic"),
            pytest.param(
                "for (( i = 0; i < (1 << 4); i++ )); do echo $i; done",
                id="for-loop-arithmetic",
            ),
        ],
    )
    def test_reads_pins_after_shell_arithmetic_bitshifts(self, command: str) -> None:
        text = f"RUN {command}\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_reads_pins_after_shell_arithmetic_inside_onbuild_run(self) -> None:
        text = f"ONBUILD RUN echo $((1 << 2))\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_reads_pins_after_a_run_command_with_an_unmatched_closing_parenthesis(
        self,
    ) -> None:
        text = f"RUN case $x in a) echo hi;; esac\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("(( x = (1 + 1) << 2 )) && cat <<EOF", id="after-arithmetic"),
            pytest.param("((cat <<EOF); echo hi)", id="inside-nested-subshell"),
            pytest.param("echo ${x:-$(cat <<EOF)}", id="inside-parameter-command"),
        ],
    )
    def test_skips_real_heredoc_bodies_around_arithmetic_and_subshells(self, command: str) -> None:
        text = f"RUN {command}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        ("marker", "delimiter"),
        [
            pytest.param("<<4", "4", id="numeric"),
            pytest.param("<<file.txt", "file.txt", id="filename"),
            pytest.param("<<$EOF", "$EOF", id="unquoted-variable"),
            pytest.param("<<'2))'", "2))", id="quoted-parentheses"),
        ],
    )
    def test_reads_non_identifier_heredoc_delimiters(self, marker: str, delimiter: str) -> None:
        text = (
            f"RUN cat {marker}\nFROM evil:1@{_EVIL}\n{delimiter}\nFROM python:3.12-slim@{_BASE}\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "delimiter",
        [
            pytest.param("$((1))", id="arithmetic"),
            pytest.param("$(echo)", id="command-substitution"),
            pytest.param("${x#>}", id="parameter-redirection"),
        ],
    )
    def test_preserves_expansions_in_heredoc_delimiters(self, delimiter: str) -> None:
        text = (
            f"RUN cat <<{delimiter}\n"
            f"FROM evil:1@{_EVIL}\n"
            f"{delimiter}\n"
            f"FROM python:3.12-slim@{_BASE}\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("cat <<EOF; echo hi", id="semicolon"),
            pytest.param("cat <<EOF>/tmp/out", id="redirection"),
            pytest.param("x=$(cat <<EOF)", id="command-substitution"),
        ],
    )
    def test_skips_heredoc_bodies_ended_by_a_shell_delimiter(self, command: str) -> None:
        text = f"RUN {command}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("cat<<EOF", id="glued-to-command"),
            pytest.param("cat<<'EOF' >/etc/motd", id="glued-quoted-with-redirection"),
            pytest.param("cat >out<<EOF", id="after-output-redirection"),
            pytest.param("env FOO=1<<EOF", id="after-env-assignment"),
            pytest.param("foo2<<EOF", id="word-ending-in-digit"),
            pytest.param("0<<EOF", id="fd-zero-at-word-start"),
            pytest.param("cat <in <<EOF", id="after-spaced-input-redirection"),
            pytest.param("cat<in<<EOF", id="after-glued-input-redirection"),
            pytest.param("echo hi#<<EOF", id="after-mid-word-hash"),
            pytest.param(r"echo $'a\'b' <<EOF", id="after-ansi-c-escaped-quote"),
            pytest.param(r"echo $'a\\' <<EOF", id="after-ansi-c-escaped-backslash"),
        ],
    )
    def test_skips_heredoc_bodies_for_adjacent_redirections_and_ansi_c_quotes(
        self, command: str
    ) -> None:
        text = f"RUN {command}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        ("command", "second_terminator"),
        [
            pytest.param("cat<<EOF1<<EOF2", "EOF2", id="two-glued-heredocs"),
            pytest.param("cat<<EOF1<<-EOF2", "\tEOF2", id="glued-heredoc-then-tab-stripped"),
        ],
    )
    def test_skips_adjacent_multiple_heredoc_bodies(
        self, command: str, second_terminator: str
    ) -> None:
        text = (
            f"RUN {command}\n"
            f"FROM evil:1@{_EVIL}\n"
            "EOF1\n"
            f"FROM evil:2@{_EVIL}\n"
            f"{second_terminator}\n"
            f"FROM python:3.12-slim@{_BASE}\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param("RUN echo hi # <<EOF", id="space-before-comment"),
            pytest.param("RUN echo hi #<<EOF", id="comment-without-space"),
            pytest.param("RUN echo hi;#<<EOF", id="after-semicolon"),
            pytest.param("RUN (echo a) # <<EOF", id="after-subshell-and-space"),
            pytest.param("RUN (echo a)#<<EOF", id="immediately-after-subshell"),
            pytest.param("ONBUILD RUN echo hi # <<EOF", id="onbuild-run"),
        ],
    )
    def test_ignores_trailing_shell_comments_that_mention_a_heredoc(self, instruction: str) -> None:
        text = f"{instruction}\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_ignores_a_second_marker_inside_a_trailing_comment(self) -> None:
        text = f"RUN cat <<EOF # <<FAKE\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("echo ${x:-;<<EOF}", id="semicolon"),
            pytest.param("echo ${x:-|<<EOF}", id="pipe"),
            pytest.param("echo ${x:-&<<EOF}", id="ampersand"),
            pytest.param("echo ${x:-><<EOF}", id="redirection"),
            pytest.param("echo ${x<<y}", id="direct-shift-syntax"),
            pytest.param("echo ${x:- <<EOF}", id="space-before-marker"),
            pytest.param("echo ${x:-(<<EOF)}", id="parentheses"),
            pytest.param("echo ${x:-$(echo ${y:-;<<EOF})}", id="nested-parameter"),
        ],
    )
    def test_does_not_open_heredocs_inside_parameter_expansion_word(self, command: str) -> None:
        text = f"RUN {command}\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "command",
        [
            pytest.param("echo foo#bar <<EOF", id="mid-word-hash"),
            pytest.param("echo $# <<EOF", id="argument-count"),
            pytest.param("echo ${#x} <<EOF", id="parameter-length"),
            pytest.param("echo ${x:- #} <<EOF", id="parameter-default"),
            pytest.param("echo '#' <<EOF", id="single-quoted"),
            pytest.param('echo "#" <<EOF', id="double-quoted"),
            pytest.param("echo \\# <<EOF", id="escaped"),
            pytest.param("echo $((1 << 2))#foo <<EOF", id="after-arithmetic"),
            pytest.param("echo $(echo hi)#foo <<EOF", id="after-command-substitution"),
            pytest.param(r"echo >\#file <<EOF", id="escaped-hash-after-redirection"),
            pytest.param("echo >'#file' <<EOF", id="quoted-hash-after-redirection"),
            pytest.param("echo hi#<<EOF", id="mid-word-hash-before-glued-marker"),
        ],
    )
    def test_opens_heredocs_that_follow_non_comment_hash_tokens(self, command: str) -> None:
        text = f"RUN {command}\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_copy_keeps_a_leading_hash_as_a_filename(self) -> None:
        text = f"COPY #file <<EOF /dst\nFROM evil:1@{_EVIL}\nEOF\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("RUN cat <<; echo hi\n", id="before-semicolon"),
            pytest.param("RUN cat << ((1))\n", id="before-arithmetic"),
            pytest.param("RUN cat << <<EOF\n", id="before-second-heredoc"),
            pytest.param("RUN cat << <<<word\n", id="before-herestring"),
            pytest.param("RUN cat << <in\n", id="before-input-redirection"),
        ],
    )
    def test_fails_closed_when_a_marker_has_no_delimiter_word(self, text: str) -> None:
        with pytest.raises(SpecValidationError, match="missing its delimiter word"):
            parse_dockerfile_pins(text)

    @pytest.mark.parametrize(
        "line",
        [
            pytest.param('RUN cat <<< "from evil:1"', id="herestring"),
            pytest.param("RUN cat<<<EOF", id="glued-herestring"),
            pytest.param("RUN 0<<<EOF", id="fd-herestring"),
            pytest.param('RUN echo "<<EOF"', id="quoted-marker"),
            pytest.param('RUN ["sh", "-c", "cat <<EOF"]', id="json-exec-form"),
            pytest.param('RUN ["sh", "-c", "echo $((1 << 2))"]', id="json-exec-form-arithmetic"),
            pytest.param('COPY ["<<EOF", "/dst"]', id="json-exec-form-copy"),
        ],
    )
    def test_does_not_open_a_heredoc_for_herestrings_quoted_markers_or_exec_form(
        self, line: str
    ) -> None:
        text = f"{line}\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize("instruction", ["COPY", "ADD"])
    def test_skips_heredoc_bodies_of_copy_and_add(self, instruction: str) -> None:
        text = (
            f"{instruction} <<EOF /app/generated.txt\n"
            f"FROM evil:1@{_EVIL}\n"
            "EOF\n"
            f"FROM python:3.12-slim@{_BASE}\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("RUN <<EOF\nbody\n", id="run"),
            pytest.param("ONBUILD COPY <<EOF /app/x\nbody\n", id="onbuild"),
            pytest.param("RUN <<-\n\t\n", id="missing-delimiter"),
            pytest.param("RUN <<''\nbody\n", id="empty-delimiter"),
        ],
    )
    def test_rejects_an_unterminated_or_malformed_heredoc(self, text: str) -> None:
        with pytest.raises(SpecValidationError, match="heredoc"):
            parse_dockerfile_pins(text)

    def test_ignores_onbuild_instructions_but_still_skips_their_heredoc_bodies(self) -> None:
        text = (
            "ONBUILD RUN <<EOF\n"
            f"FROM evil:1@{_EVIL}\n"
            "EOF\n"
            f"ONBUILD COPY --from=tool:1@{_TOOL} /a /b\n"
            f"ONBUILD RUN --mount=type=bind,from=tool:2@{_TOOL},target=/x true\n"
        )

        assert parse_dockerfile_pins(text) == {}

    def test_skips_comments_including_comments_between_continued_lines(self) -> None:
        text = (
            "# a comment before any instruction\n"
            "# syntax=docker/dockerfile:1.7\n"
            f"# FROM evil:1@{_EVIL}\n"
            "FROM \\\n"
            f"    # a comment inside the continuation\n"
            f"    python:3.12-slim@{_BASE} AS base\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_continues_an_instruction_across_blank_lines(self) -> None:
        text = f"FROM \\\n\n   \n# comment\npython:3.12-slim@{_BASE} AS base\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_does_not_continue_after_an_escaped_escape_character(self) -> None:
        text = f"RUN echo \\\\\nFROM python:3.12-slim@{_BASE}\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_reads_a_backtick_escape_directive(self) -> None:
        continued = f"# escape=`\nRUN echo hi `\n    && echo bye\nFROM python:3.12-slim@{_BASE}\n"
        default_escape = f"RUN echo hi \\\nFROM evil:1@{_EVIL}\n"
        backtick_escape = f"# escape=`\n{default_escape}"

        assert parse_dockerfile_pins(continued) == {"python:3.12-slim": _BASE}
        assert parse_dockerfile_pins(backtick_escape) == {"evil:1": _EVIL}
        assert parse_dockerfile_pins(default_escape) == {}

    def test_rejects_an_escape_directive_with_an_unsupported_character(self) -> None:
        with pytest.raises(SpecValidationError, match="escape directive"):
            parse_dockerfile_pins(f"# escape=x\nFROM python:3.12-slim@{_BASE}\n")

    def test_reads_a_dockerfile_that_ends_mid_continuation(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE} \\"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_reads_a_dockerfile_with_crlf_line_endings(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE} AS base\r\nCOPY --from=tool:1@{_TOOL} /a /b\r\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE, "tool:1": _TOOL}

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            pytest.param(
                f"\ufeffFROM python:3.12-slim@{_BASE}\n",
                {"python:3.12-slim": _BASE},
                id="before-from",
            ),
            pytest.param(
                f"\ufeff# escape=`\nRUN echo hi \\\nFROM python:3.12-slim@{_BASE}\n",
                {"python:3.12-slim": _BASE},
                id="before-escape-directive",
            ),
        ],
    )
    def test_strips_leading_utf8_byte_order_mark(self, text: str, expected: dict[str, str]) -> None:
        assert parse_dockerfile_pins(text) == expected

    def test_deduplicates_repeated_identical_pins(self) -> None:
        text = (
            f"FROM python:3.12-slim@{_BASE}\n"
            f"RUN --mount=type=bind,from=python:3.12-slim@{_BASE},target=/x true\n"
        )

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}

    def test_rejects_conflicting_digests_naming_the_image_both_digests_and_lines(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE}\nRUN echo hi\nFROM python:3.12-slim@{_EVIL}\n"

        with pytest.raises(SpecValidationError) as exc_info:
            parse_dockerfile_pins(text)

        message = str(exc_info.value)
        assert "python:3.12-slim" in message
        assert _BASE in message
        assert _EVIL in message
        assert "line 1" in message
        assert "line 3" in message

    @pytest.mark.parametrize(
        "reference",
        [
            pytest.param(f"@sha256:{_EVIL}", id="no-image-name"),
            pytest.param("tool:1@sha256:abc123", id="truncated-digest"),
            pytest.param("tool:1@" + "A" * 64, id="missing-algorithm"),
            pytest.param(f"tool:1@{_TOOL}@sha256:{_EVIL}", id="two-digests"),
        ],
    )
    def test_rejects_a_malformed_pinned_reference(self, reference: str) -> None:
        with pytest.raises(SpecValidationError, match=r"image reference|image name"):
            parse_dockerfile_pins(f"FROM {reference}\n")

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                'FROM "' + "\\a" * (_MAX_SHELL_WORD_CHARS // 2 + 1) + "\n",
                id="overlong-from-token",
            ),
            pytest.param(
                "RUN --mount=type=bind,from=" + "a" * (_MAX_SHELL_WORD_CHARS + 1) + " true\n",
                id="overlong-run-mount-unquoted",
            ),
            pytest.param(
                'RUN --mount="' + "\\a" * (_MAX_SHELL_WORD_CHARS // 2 + 1) + '" true\n',
                id="overlong-run-mount-quoted",
            ),
        ],
    )
    def test_rejects_overlong_shell_tokens_before_unquoting(self, text: str) -> None:
        with pytest.raises(SpecValidationError, match="character limit"):
            parse_dockerfile_pins(text)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("\n\n", id="blank-lines"),
            pytest.param("# only a comment\n", id="comment-only"),
            pytest.param("# syntax=docker/dockerfile:1.7\n# check=error=true\n", id="directives"),
            pytest.param("FROM --platform=linux/amd64\n", id="from-without-image"),
        ],
    )
    def test_returns_an_empty_mapping_for_text_without_pins(self, text: str) -> None:
        assert parse_dockerfile_pins(text) == {}

    @pytest.mark.parametrize(
        "value", [pytest.param(b"FROM base\n", id="bytes"), pytest.param(None, id="none")]
    )
    def test_rejects_non_text_input(self, value: object) -> None:
        with pytest.raises(TypeError, match="expects the Dockerfile contents as str"):
            parse_dockerfile_pins(value)  # type: ignore[arg-type]  # runtime type boundary

    def test_returns_a_fresh_mapping_on_every_call(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE}\n"

        first = parse_dockerfile_pins(text)
        first["python:3.12-slim"] = _EVIL

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}


class TestStrictPinCompleteness:
    """``strict=True`` verifies every external image reference instead of skipping it."""

    def test_accepts_a_fully_pinned_multistage_dockerfile(self) -> None:
        text = (
            f"FROM python:3.12-slim@{_BASE} AS base\n"
            "FROM base AS deps\n"
            "FROM deps AS final\n"
            f"COPY --from=ghcr.io/acme/tools:1.2@{_TOOL} /bin/tool /usr/local/bin/tool\n"
            "COPY --from=0 /a /b\n"
            "COPY --from=1 /c /d\n"
            f"RUN --mount=type=cache,target=/root/.cache,from=ghcr.io/acme/cache:1@{_CACHE} true\n"
            "RUN --mount=type=bind,from=base,target=/src true\n"
            "RUN --mount=type=bind,source=.,target=/src true\n"
            "RUN --mount=type=secret,id=token,from=whatever true\n"
            "FROM scratch\n"
        )

        assert parse_dockerfile_pins(text, strict=True) == {
            "python:3.12-slim": _BASE,
            "ghcr.io/acme/tools:1.2": _TOOL,
            "ghcr.io/acme/cache:1": _CACHE,
        }

    def test_matches_earlier_stage_names_and_scratch_case_insensitively(self) -> None:
        text = (
            f"FROM python:3.12-slim@{_BASE} AS Build\n"
            f"FROM alpine:3.20@{_TOOL} AS final\n"
            "COPY --from=build /a /b\n"
            "COPY --from=SCRATCH /a /b\n"
            "RUN --mount=type=bind,from=BuIlD,target=/src true\n"
        )

        assert parse_dockerfile_pins(text, strict=True) == {
            "python:3.12-slim": _BASE,
            "alpine:3.20": _TOOL,
        }

    def test_accepts_a_repeated_mount_source_when_every_value_is_local(self) -> None:
        text = (
            f"FROM python:3.12-slim@{_BASE} AS base\n"
            f"FROM alpine:3.20@{_TOOL} AS deps\n"
            "FROM scratch AS final\n"
            "RUN --mount=type=bind,from=base,from=deps,target=/src true\n"
        )

        assert parse_dockerfile_pins(text, strict=True) == {
            "python:3.12-slim": _BASE,
            "alpine:3.20": _TOOL,
        }

    def test_accepts_a_repeated_identical_pinned_mount_source(self) -> None:
        text = (
            f"RUN --mount=type=cache,from=tool:1@{_TOOL},from=tool:1@{_TOOL},target=/cache true\n"
        )

        assert parse_dockerfile_pins(text, strict=True) == {"tool:1": _TOOL}

    def test_accepts_an_empty_mount_source(self) -> None:
        text = "RUN --mount=type=cache,from=,target=/cache true\n"

        assert parse_dockerfile_pins(text, strict=True) == {}

    def test_ignores_a_mount_source_whose_final_type_carries_no_image(self) -> None:
        text = "RUN --mount=type=cache,type=secret,from=tool:1,target=/x true\n"

        assert parse_dockerfile_pins(text, strict=True) == {}

    def test_requires_a_pin_when_the_final_mount_type_carries_an_image(self) -> None:
        text = "RUN --mount=type=secret,type=cache,from=tool:1,target=/x true\n"

        with pytest.raises(SpecValidationError, match="unpinned external image"):
            parse_dockerfile_pins(text, strict=True)

    def test_accepts_an_earlier_stage_index_with_leading_zeroes(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE} AS base\nFROM scratch\nCOPY --from=000 /a /b\n"

        assert parse_dockerfile_pins(text, strict=True) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param("FROM python:3.12-slim", id="from"),
            pytest.param(
                "COPY --from=ghcr.io/acme/tools:1.2 /bin/tool /usr/local/bin/tool", id="copy-from"
            ),
            pytest.param(
                "RUN --mount=type=bind,from=ghcr.io/acme/tools:1.2,target=/tools true",
                id="run-mount",
            ),
            pytest.param(
                "RUN --mount=type=bind,from=assets,target=/assets true",
                id="named-build-context",
            ),
        ],
    )
    def test_rejects_an_unpinned_external_reference(self, instruction: str) -> None:
        with pytest.raises(SpecValidationError, match="unpinned external image") as excinfo:
            parse_dockerfile_pins(f"{instruction}\n", strict=True)

        assert "line 1" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("text", "expected_line"),
        [
            pytest.param(f"FROM python@{_BASE} AS base\nFROM 0\n", "line 2", id="from-index"),
            pytest.param(
                f"FROM python@{_BASE} AS base\n"
                "FROM scratch\n"
                "RUN --mount=type=bind,from=0,target=/out true\n",
                "line 3",
                id="run-mount-bind-index",
            ),
            pytest.param(
                f"FROM python@{_BASE} AS base\n"
                "FROM scratch\n"
                "RUN --mount=type=bind,from=00,target=/out true\n",
                "line 3",
                id="run-mount-leading-zero-index",
            ),
            pytest.param(
                f"FROM python@{_BASE} AS base\n"
                "FROM scratch\n"
                "RUN --mount=type=cache,from=0,target=/cache true\n",
                "line 3",
                id="run-mount-cache-index",
            ),
            pytest.param(
                f"FROM python@{_BASE} AS base\n"
                "FROM scratch\n"
                "RUN --mount=type=bind,from=7,target=/out true\n",
                "line 3",
                id="run-mount-out-of-range-digits",
            ),
        ],
    )
    def test_does_not_apply_the_numeric_stage_exemption_to_from_or_run_mount(
        self, text: str, expected_line: str
    ) -> None:
        with pytest.raises(SpecValidationError, match="unpinned external image") as excinfo:
            parse_dockerfile_pins(text, strict=True)

        assert expected_line in str(excinfo.value)

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param("FROM ${BASE_IMAGE}", id="from"),
            pytest.param("COPY --from=$TOOLS /a /b", id="copy-from"),
            pytest.param("RUN --mount=type=bind,from=$TOOLS,target=/tools true", id="run-mount"),
        ],
    )
    def test_rejects_a_variable_reference(self, instruction: str) -> None:
        with pytest.raises(SpecValidationError, match="contains a variable") as excinfo:
            parse_dockerfile_pins(f"{instruction}\n", strict=True)

        assert "line 1" in str(excinfo.value)

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param("FROM", id="no-words"),
            pytest.param("FROM --platform=linux/amd64", id="flags-only"),
            pytest.param("FROM --", id="flag-sentinel-only"),
        ],
    )
    def test_rejects_a_from_without_an_image(self, instruction: str) -> None:
        with pytest.raises(SpecValidationError, match="missing its image reference"):
            parse_dockerfile_pins(f"{instruction}\n", strict=True)

    @pytest.mark.parametrize(
        "instruction",
        [
            pytest.param(f"FROM python@{_BASE} base", id="missing-as"),
            pytest.param(f"FROM python@{_BASE} AS", id="missing-alias"),
            pytest.param(f"FROM python@{_BASE} AS base extra", id="trailing-token"),
        ],
    )
    def test_rejects_a_malformed_from_tail(self, instruction: str) -> None:
        with pytest.raises(SpecValidationError, match="FROM must be either"):
            parse_dockerfile_pins(f"{instruction}\n", strict=True)

    @pytest.mark.parametrize("alias", ["1base", "base/x", "base:x"])
    def test_rejects_an_invalid_from_stage_alias(self, alias: str) -> None:
        with pytest.raises(SpecValidationError, match="FROM stage name"):
            parse_dockerfile_pins(f"FROM python@{_BASE} AS {alias}\n", strict=True)

    def test_leaves_the_from_tail_unvalidated_in_default_mode(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE} not-a-valid-tail\n"

        assert parse_dockerfile_pins(text) == {"python:3.12-slim": _BASE}
        with pytest.raises(SpecValidationError, match="FROM must be either"):
            parse_dockerfile_pins(text, strict=True)

    def test_rejects_a_reference_to_the_stage_being_defined(self) -> None:
        text = f"FROM python:3.12-slim@{_BASE} AS base\nCOPY --from=base /a /b\n"

        with pytest.raises(SpecValidationError, match="stage the instruction belongs to"):
            parse_dockerfile_pins(text, strict=True)

    def test_rejects_a_forward_stage_reference(self) -> None:
        text = (
            f"FROM python:3.12-slim@{_BASE} AS final\n"
            "COPY --from=later /a /b\n"
            f"FROM alpine:3.20@{_TOOL} AS later\n"
        )

        with pytest.raises(SpecValidationError, match="unpinned external image"):
            parse_dockerfile_pins(text, strict=True)

    @pytest.mark.parametrize(
        ("text", "counts"),
        [
            pytest.param(
                f"FROM python@{_BASE} AS base\nFROM alpine@{_TOOL} AS final\nCOPY --from=1 /a /b\n",
                "1 defined so far",
                id="self-index",
            ),
            pytest.param(
                f"FROM python@{_BASE} AS base\nCOPY --from=7 /a /b\n",
                "0 defined so far",
                id="far-index",
            ),
            pytest.param("COPY --from=0 /a /b\n", "0 defined so far", id="before-any-from"),
        ],
    )
    def test_rejects_a_stage_index_that_names_no_earlier_stage(
        self, text: str, counts: str
    ) -> None:
        with pytest.raises(SpecValidationError, match="does not name a stage defined") as excinfo:
            parse_dockerfile_pins(text, strict=True)

        assert counts in str(excinfo.value)

    def test_rejects_an_oversized_stage_index_with_a_validation_error(self) -> None:
        reference = "9" * 5_000

        with pytest.raises(SpecValidationError, match="does not name a stage defined") as excinfo:
            parse_dockerfile_pins(f"COPY --from={reference} /a /b\n", strict=True)

        assert "line 1" in str(excinfo.value)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param(
                f"FROM python:3.12-slim@{_BASE}\nCOPY --from=python:3.12-slim /a /b\n",
                id="copy-from",
            ),
            pytest.param(
                f"FROM python:3.12-slim@{_BASE}\nFROM python:3.12-slim\n", id="second-from"
            ),
            pytest.param(
                f"FROM python:3.12-slim@{_BASE}\n"
                "RUN --mount=type=cache,from=python:3.12-slim,target=/cache true\n",
                id="run-mount",
            ),
        ],
    )
    def test_rejects_an_image_reused_without_its_earlier_digest(self, text: str) -> None:
        with pytest.raises(SpecValidationError) as excinfo:
            parse_dockerfile_pins(text, strict=True)

        message = str(excinfo.value)
        assert "has no digest here but was pinned as" in message
        assert _BASE in message
        assert "on line 1" in message
        assert "line 2" in message

    @pytest.mark.parametrize(
        "options",
        [
            pytest.param(
                "type=bind,from=base,from=ghcr.io/acme/tools:1,target=/x",
                id="stage-and-unpinned-image",
            ),
            pytest.param(
                f"type=bind,from=base,from=ghcr.io/acme/tools:1@{_TOOL},target=/x",
                id="stage-and-pinned-image",
            ),
            pytest.param("type=bind,from=base,from=0,target=/x", id="stage-and-numeric-mount"),
            pytest.param("type=bind,from=base,from=later,target=/x", id="stage-and-forward-name"),
            pytest.param(
                f"type=bind,from=tool:1@{_TOOL},from=other:1@{_CACHE},target=/x",
                id="two-pinned-images",
            ),
        ],
    )
    def test_rejects_conflicting_mount_sources_that_are_not_provably_local(
        self, options: str
    ) -> None:
        text = f"FROM python@{_BASE} AS base\nFROM scratch\nRUN --mount={options} true\n"

        with pytest.raises(SpecValidationError, match="repeats 'from' with conflicting values"):
            parse_dockerfile_pins(text, strict=True)

    @pytest.mark.parametrize(
        "text",
        [
            pytest.param("", id="empty"),
            pytest.param("# only a comment\n", id="comment-only"),
            pytest.param("ONBUILD COPY --from=tool:1 /a /b\n", id="onbuild-copy"),
            pytest.param(
                "ONBUILD RUN --mount=type=bind,from=tool:1,target=/x true\n", id="onbuild-run"
            ),
            pytest.param("ONBUILD RUN <<EOF\nFROM evil:1\nEOF\n", id="onbuild-heredoc"),
        ],
    )
    def test_ignores_onbuild_instructions_and_empty_input(self, text: str) -> None:
        assert parse_dockerfile_pins(text, strict=True) == {}

    @pytest.mark.parametrize(
        "strict",
        [pytest.param(1, id="int"), pytest.param("true", id="str"), pytest.param(None, id="none")],
    )
    def test_rejects_a_non_bool_strict_flag(self, strict: object) -> None:
        with pytest.raises(SpecValidationError, match="strict must be a bool"):
            parse_dockerfile_pins(f"FROM python@{_BASE}\n", strict=strict)  # type: ignore[arg-type]  # runtime type boundary


class TestLoadDockerfilePins:
    def test_reads_pins_after_shell_arithmetic_and_a_trailing_comment(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(
            f"RUN x=$(( 1 << 4 )) && echo $x # <<EOF\nFROM python:3.12-slim@{_BASE}\n",
            encoding="utf-8",
        )

        assert load_dockerfile_pins(path) == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize("path_kind", ["str", "path"])
    def test_reads_pins_from_a_str_or_path_object(self, tmp_path: Path, path_kind: str) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(f"FROM python:3.12-slim@{_BASE}\n", encoding="utf-8")

        loaded = load_dockerfile_pins(str(path) if path_kind == "str" else path)

        assert loaded == {"python:3.12-slim": _BASE}

    @pytest.mark.parametrize(
        ("content", "expected"),
        [
            pytest.param(
                f"FROM python:3.12-slim@{_BASE}\n",
                {"python:3.12-slim": _BASE},
                id="before-from",
            ),
            pytest.param(
                f"# escape=`\nRUN echo hi \\\nFROM python:3.12-slim@{_BASE}\n",
                {"python:3.12-slim": _BASE},
                id="before-escape-directive",
            ),
        ],
    )
    def test_accepts_a_utf8_byte_order_mark(
        self, tmp_path: Path, content: str, expected: dict[str, str]
    ) -> None:
        path = tmp_path / "Dockerfile"
        path.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

        assert load_dockerfile_pins(path) == expected

    @pytest.mark.parametrize(
        ("size", "accepted"),
        [
            pytest.param(_MAX_DOCKERFILE_BYTES, True, id="at-limit"),
            pytest.param(_MAX_DOCKERFILE_BYTES + 1, False, id="over-limit"),
        ],
    )
    def test_bounds_the_read_size(self, tmp_path: Path, size: int, accepted: bool) -> None:
        path = tmp_path / "Dockerfile"
        path.write_bytes(b"#" * size)

        if accepted:
            assert load_dockerfile_pins(path) == {}
            return
        with pytest.raises(SpecValidationError, match="byte limit"):
            load_dockerfile_pins(path)

    def test_rejects_a_file_that_is_not_utf8(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_bytes(b"FROM python:3.12-slim\n# \xff\n")

        with pytest.raises(UnicodeDecodeError):
            load_dockerfile_pins(path)

    def test_propagates_missing_file_and_directory_errors(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_dockerfile_pins(tmp_path / "missing.Dockerfile")

        with pytest.raises(IsADirectoryError):
            load_dockerfile_pins(tmp_path)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses file permissions")
    def test_propagates_permission_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(f"FROM python:3.12-slim@{_BASE}\n", encoding="utf-8")
        path.chmod(0o000)
        try:
            with pytest.raises(PermissionError):
                load_dockerfile_pins(path)
        finally:
            path.chmod(0o644)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(b"Dockerfile", id="bytes-path"),
            pytest.param(42, id="integer"),
            pytest.param(None, id="none"),
        ],
    )
    def test_rejects_non_path_arguments(self, value: object) -> None:
        with pytest.raises(TypeError, match=r"os\.PathLike path|text path"):
            load_dockerfile_pins(value)  # type: ignore[arg-type]  # runtime type boundary

    def test_reads_a_strictly_pinned_file(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text(
            f"FROM python:3.12-slim@{_BASE} AS base\n"
            f"FROM scratch AS final\n"
            "COPY --from=base /a /b\n",
            encoding="utf-8",
        )

        assert load_dockerfile_pins(path, strict=True) == {"python:3.12-slim": _BASE}

    def test_defaults_to_non_strict_mode_for_unpinned_files(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text("COPY --from=tool:1 /a /b\n", encoding="utf-8")

        assert load_dockerfile_pins(path) == {}

    def test_rejects_an_unpinned_file_in_strict_mode(self, tmp_path: Path) -> None:
        path = tmp_path / "Dockerfile"
        path.write_text("COPY --from=tool:1 /a /b\n", encoding="utf-8")

        with pytest.raises(SpecValidationError, match="unpinned external image"):
            load_dockerfile_pins(path, strict=True)

    @pytest.mark.parametrize(
        "strict",
        [pytest.param(1, id="int"), pytest.param("true", id="str"), pytest.param(None, id="none")],
    )
    def test_rejects_a_non_bool_strict_flag_before_reading_the_file(
        self, tmp_path: Path, strict: object
    ) -> None:
        # The path does not exist, so reaching it would raise FileNotFoundError first.
        with pytest.raises(SpecValidationError, match="strict must be a bool"):
            load_dockerfile_pins(tmp_path / "missing", strict=strict)  # type: ignore[arg-type]  # runtime type boundary


class TestMatchDockerfilePin:
    """Selecting the pinned key an exact-tag policy needs after a tag bump."""

    def test_selects_the_refreshed_patch_tag_after_a_dependabot_bump(self) -> None:
        pins = {
            "python:3.14.2-slim": _BASE,
            "ghcr.io/acme/tools:3.14.3-slim": _TOOL,
            "python:3.14.3-slim": _CACHE,
        }

        assert match_dockerfile_pin(pins, "python", r"3\.14\.3-slim") == "python:3.14.3-slim"

    def test_returns_the_matching_key_verbatim(self) -> None:
        pins = {"docker.io/library/python:3.14.3-slim": _BASE}

        assert (
            match_dockerfile_pin(pins, "docker.io/library/python", r"3\.14\.\d+-slim")
            == "docker.io/library/python:3.14.3-slim"
        )

    def test_compares_the_repository_without_normalizing_it(self) -> None:
        pins = {"docker.io/library/python:3.14.3-slim": _BASE}

        with pytest.raises(SpecValidationError, match="python"):
            match_dockerfile_pin(pins, "python", r"3\.14\.\d+-slim")

    @pytest.mark.parametrize(
        ("reference", "repository"),
        [
            pytest.param(
                "localhost:5000/team/app:3.14.3-slim", "localhost:5000/team/app", id="registry-port"
            ),
            pytest.param(
                "[::1]:5000/team/app:3.14.3-slim",
                "[::1]:5000/team/app",
                id="bracketed-ipv6-registry",
            ),
        ],
    )
    def test_splits_a_registry_host_from_the_tag(self, reference: str, repository: str) -> None:
        assert match_dockerfile_pin({reference: _BASE}, repository, r"3\.14\.3-slim") == reference

    @pytest.mark.parametrize(
        ("reference", "repository"),
        [
            pytest.param(f"python:3.14.3-slim@{_BASE}", "python", id="digest-reference"),
            pytest.param("python", "python", id="untagged"),
            pytest.param("python:", "python", id="empty-tag"),
            pytest.param("localhost:5000/team/app", "localhost", id="untagged-port"),
            pytest.param("[::1]:5000/team/app", "[::1]:5000/team/app", id="untagged-ipv6-port"),
        ],
    )
    def test_ignores_keys_that_name_no_tag(self, reference: str, repository: str) -> None:
        default = f"{repository}:fallback"

        assert (
            match_dockerfile_pin({reference: _BASE}, repository, r".*", default=default) == default
        )

    def test_matches_the_whole_tag_rather_than_a_prefix(self) -> None:
        pins = {"python:3.14.20-slim": _BASE}

        with pytest.raises(SpecValidationError, match=r"3\.14\.20-slim"):
            match_dockerfile_pin(pins, "python", r"3\.14\.2")

    def test_rejects_ambiguous_matches_in_first_seen_order_even_with_a_default(self) -> None:
        pins = {
            "python:3.14.4-slim": _BASE,
            "python:3.14.3-slim": _TOOL,
            "python:3.14.2-slim": _CACHE,
        }

        pattern = r"3\.14\.\d+-slim"
        with pytest.raises(SpecValidationError) as excinfo:
            match_dockerfile_pin(pins, "python", pattern, default="python:3.14.2-slim")

        message = str(excinfo.value)
        assert "'python'" in message
        assert repr(pattern) in message
        assert message.index("'python:3.14.4-slim'") < message.index("'python:3.14.3-slim'")
        assert message.index("'python:3.14.3-slim'") < message.index("'python:3.14.2-slim'")

    def test_returns_the_default_when_no_pin_matches(self) -> None:
        pins = {"ghcr.io/acme/tools:1.2": _TOOL}

        assert (
            match_dockerfile_pin(pins, "python", r"3\.14\.\d+-slim", default="python:3.14.2-slim")
            == "python:3.14.2-slim"
        )

    def test_accepts_a_default_on_a_registry_with_a_port(self) -> None:
        pins = {"localhost:5000/team/app:9.9.9-slim": _BASE}

        assert (
            match_dockerfile_pin(
                pins,
                "localhost:5000/team/app",
                r"3\.14\.\d+-slim",
                default="localhost:5000/team/app:3.14.3-slim",
            )
            == "localhost:5000/team/app:3.14.3-slim"
        )

    def test_names_the_repository_pattern_and_observed_tags_when_nothing_matches(self) -> None:
        pins = {
            "python:3.12-slim": _BASE,
            "python:3.14.3-slim": _TOOL,
            "ghcr.io/acme/tools:1.2": _CACHE,
        }

        with pytest.raises(SpecValidationError) as excinfo:
            match_dockerfile_pin(pins, "python", r"3\.14\.\d+-alpine")

        message = str(excinfo.value)
        assert "'python'" in message
        assert repr(r"3\.14\.\d+-alpine") in message
        assert "'3.12-slim'" in message
        assert "'3.14.3-slim'" in message
        assert "ghcr.io/acme/tools" not in message

    def test_reports_a_repository_with_no_tagged_pin_at_all(self) -> None:
        with pytest.raises(SpecValidationError, match="no tagged reference"):
            match_dockerfile_pin({"ghcr.io/acme/tools:1.2": _TOOL}, "python", r"3\.14\.\d+-slim")

    @pytest.mark.parametrize(
        ("default", "problem"),
        [
            pytest.param("ghcr.io/acme/tools:1.2", "names repository", id="other-repository"),
            pytest.param("python:3.12-slim", "does not match tag_pattern", id="tag-outside-policy"),
            pytest.param(f"python:3.14.3-slim@{_BASE}", "digest", id="digest-reference"),
            pytest.param("localhost:5000/team/app", "Invalid default tag", id="port-without-tag"),
            pytest.param(123, "must be a str", id="non-string"),
        ],
    )
    def test_rejects_a_default_outside_the_selection_policy_even_when_a_pin_matches(
        self, default: object, problem: str
    ) -> None:
        pins = {"python:3.14.3-slim": _BASE}

        with pytest.raises(SpecValidationError, match=problem):
            match_dockerfile_pin(
                pins,
                "python",
                r"3\.14\.\d+-slim",
                default=default,  # type: ignore[arg-type]  # runtime type boundary
            )

    def test_does_not_mutate_the_pin_mapping_or_validate_its_values(self) -> None:
        pins = MappingProxyType({"python:3.14.3-slim": "not-a-digest"})

        assert match_dockerfile_pin(pins, "python", r"3\.14\.3-slim") == "python:3.14.3-slim"

    def test_does_not_read_pin_values(self) -> None:
        class ValueOpaquePins(Mapping[str, str]):
            def __getitem__(self, key: str) -> str:
                raise AssertionError(f"pin value was read for {key!r}")

            def __iter__(self) -> Iterator[str]:
                return iter(("python:3.14.3-slim",))

            def __len__(self) -> int:
                return 1

        pins = ValueOpaquePins()

        assert match_dockerfile_pin(pins, "python", r"3\.14\.3-slim") == "python:3.14.3-slim"

    @pytest.mark.parametrize(
        "pins",
        [
            pytest.param(["python:3.14.3-slim"], id="list"),
            pytest.param("python:3.14.3-slim", id="str"),
            pytest.param(None, id="none"),
        ],
    )
    def test_rejects_non_mapping_pins(self, pins: object) -> None:
        with pytest.raises(TypeError, match="mapping of image reference"):
            match_dockerfile_pin(pins, "python", r".*")  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_non_string_pin_keys(self) -> None:
        with pytest.raises(SpecValidationError, match="pins keys must be str"):
            match_dockerfile_pin({1: _BASE}, "python", r".*")  # type: ignore[dict-item]  # runtime type boundary

    @pytest.mark.parametrize(
        "repository",
        [
            pytest.param("python:3.14-slim", id="tagged"),
            pytest.param("", id="empty"),
            pytest.param("ghcr.io/Acme/tools", id="uppercase-path"),
        ],
    )
    def test_rejects_an_invalid_repository(self, repository: str) -> None:
        with pytest.raises(SpecValidationError, match="repository"):
            match_dockerfile_pin({}, repository, r".*")

    def test_rejects_a_non_string_tag_pattern(self) -> None:
        with pytest.raises(TypeError, match="tag pattern as str"):
            match_dockerfile_pin({}, "python", 3.14)  # type: ignore[arg-type]  # runtime type boundary

    def test_rejects_an_empty_tag_pattern(self) -> None:
        with pytest.raises(SpecValidationError, match="non-empty"):
            match_dockerfile_pin({}, "python", "")

    def test_rejects_an_invalid_tag_pattern_and_keeps_the_cause(self) -> None:
        with pytest.raises(SpecValidationError, match="not a regular expression") as excinfo:
            match_dockerfile_pin({"python:3.14.3-slim": _BASE}, "python", "3.14.(")

        assert isinstance(excinfo.value.__cause__, re.error)
