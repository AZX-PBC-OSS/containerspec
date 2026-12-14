"""Read image digest pins out of a Dockerfile into a ``resolved_digests`` mapping.

A Dockerfile with maintained digest pins names the exact manifest digest of
every base and tool image. Reading those pins back lets an :class:`ImageSpec`
rendered from the same references hash and build without contacting a registry.

The reader follows Docker's own lexical rules for the instruction forms that
carry an external image reference (``FROM``, ``COPY --from=``, and
``RUN --mount=...,from=``) and skips everything else, including build content
that only looks like an instruction: comments, continued lines, and BuildKit
heredoc bodies. Keys keep the caller's spelling before the ``@`` because that is
the spelling rendering looks up in ``resolved_digests``. Calling
:func:`match_dockerfile_pin` selects the key a repository and tag pattern name,
which is what a policy pinning exact tags needs after a tag bump.

Both loaders read pins by default and, with ``strict=True``, additionally
verify that every one of those three sites is pinned or provably local, so a
release pipeline can fail closed on an unpinned image instead of silently
skipping it.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shlex
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final

from containerspec.validation import (
    SpecValidationError,
    validate_bool,
    validate_image_ref,
    validate_repo_name,
    validate_stage_name,
    validate_tagged_image_ref,
)

_MAX_DOCKERFILE_BYTES: Final[int] = 16 * 1024 * 1024
# Bound single tokens passed to shlex/CSV parsing so malformed inputs cannot
# trigger quadratic scanning inside stdlib shlex.
_MAX_SHELL_WORD_CHARS: Final[int] = 65_536

# BuildKit reads ``syntax=``, ``escape=``, and ``check=`` from the leading comment
# block only; any other first line closes that block. ``escape`` is the only
# directive that changes how the rest of the file is tokenized.
_PARSER_DIRECTIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"#\s*(?P<name>syntax|escape|check)\s*=\s*(?P<value>\S.*?)\s*$", re.IGNORECASE
)
_ESCAPE_CHARACTERS: Final[frozenset[str]] = frozenset({"\\", "`"})

# ``[fd]<<[-][ \t]*word``: an optional file descriptor, the marker, an optional
# ``-`` for tab stripping, then the delimiter word (which may be quoted).
_HEREDOC_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"\d*<<(?P<chomp>-?)(?P<word>.*)")

# Instructions that may be followed by a heredoc body instead of (or as well as)
# ordinary arguments. ``ONBUILD`` is unwrapped in ``_heredocs`` so a nested
# ``RUN``/``COPY``/``ADD`` body is skipped rather than misread as instructions.
_HEREDOC_INSTRUCTIONS: Final[frozenset[str]] = frozenset({"RUN", "COPY", "ADD"})

# BuildKit mount types whose ``from=`` names an image or stage to copy from.
# ``secret``, ``ssh``, and ``tmpfs`` mounts carry no external image reference.
_MOUNT_TYPES_WITH_SOURCE: Final[frozenset[str]] = frozenset({"bind", "cache"})

# Shell metacharacters that end a word and begin a fresh token position: after
# them an unquoted ``#`` begins a comment, except after a ``)`` that closes a
# ``$(...)`` command substitution (which sits inside a word).
_SHELL_OPERATORS: Final[frozenset[str]] = frozenset({";", "&", "|", "(", ")", "<", ">"})

# A stage referred to by position in ``COPY --from=`` uses ASCII digits only;
# ``str.isdigit`` would also accept non-ASCII digits, which Docker never reads
# as a stage index. ``RUN --mount ...,from=`` does not accept numeric stage
# indices (BuildKit resolves them as external images).
_STAGE_INDEX_RE: Final[re.Pattern[str]] = re.compile(r"[0-9]+", re.ASCII)


def parse_dockerfile_pins(text: str, *, strict: bool = False) -> dict[str, str]:
    """Extract the digest pins from Dockerfile text into a ``resolved_digests`` mapping.

    Reads ``@<digest>`` pins from ``FROM``, ``COPY --from=<image>``, and
    ``RUN --mount=...,from=<image>`` instructions. Each key is the image
    reference exactly as written before the ``@`` (no ``docker.io/`` or
    ``:latest`` normalization), which is the spelling rendering looks up in
    ``resolved_digests``, so the result can be passed straight to
    :meth:`ImageSpec.to_dockerfile`, :meth:`ImageSpec.content_hash`, and
    :meth:`ImageSpec.build`.

    The text is tokenized the way Docker tokenizes it: a leading UTF-8
    byte-order mark (``\\ufeff``) is stripped, top-of-file ``# escape=``,
    ``# syntax=``, and ``# check=`` directives are honoured, comments
    (including comments interleaved between continued lines) are skipped, and
    BuildKit heredoc bodies are skipped instead of being read as instructions.
    ``ONBUILD`` instructions are ignored by contract (their heredoc bodies are
    still skipped). Unpinned references, stage and numeric aliases, and
    references containing ``$`` are ignored.

    Dependabot refreshes ``FROM`` pins natively, with ``COPY --from`` support
    tracked upstream, but does not update ``RUN --mount=...,from=``.
    This loader therefore reads a superset of the locations Dependabot rewrites.
    A team that needs Dependabot to keep a tool image fresh should give that
    image a named stage (``FROM tool:1.2@sha256:... AS tool``) and copy from the
    stage rather than mounting the image directly.

    Named build contexts supplied with ``--build-context`` and references built
    from an ``$ARG`` or environment variable depend on build-time caller inputs
    that the file alone cannot resolve, so ``strict=True`` fails closed on them
    instead of guessing a digest. ``ONBUILD`` instructions are ignored by
    contract, so ``strict=True`` does not validate image references nested
    inside ``ONBUILD`` triggers deferred to child builds.

    Args:
        text: Dockerfile contents.
        strict: Verify that every external image reference is digest-pinned
            instead of skipping the ones that are not. ``False`` (the default)
            reads whatever pins the file holds. ``True`` requires a digest on
            every ``FROM`` image, ``COPY --from=`` source, and
            ``RUN --mount=type=bind|cache`` source, and exempts only ``scratch``
            and stages defined strictly earlier in the file: by name,
            case-insensitively, or on ``COPY --from`` only by an ASCII stage
            index below the number of earlier stages. ``FROM`` and
            ``RUN --mount`` take no numeric exemption because BuildKit resolves
            digits there as external images rather than stage indices.

    Returns:
        Image reference to OCI digest, in the order the pins first appear.

    Raises:
        TypeError: If ``text`` is not a :class:`str`.
        SpecValidationError: If ``strict`` is not a :class:`bool`, the text pins
            one image to two different digests, names a malformed or nameless
            pinned reference, repeats or leaves a ``COPY --from`` value empty,
            leaves a ``RUN --mount`` specification empty or malformed, repeats
            ``RUN --mount`` ``from=`` with conflicting values involving a pinned
            reference, or opens a heredoc it never closes. With
            ``strict=True``, also when an external image reference is unpinned
            or variable-interpolated, a ``COPY --from`` or ``RUN --mount``
            source is not provably an earlier stage or ``scratch``, a ``FROM``
            tail is malformed or names an invalid stage alias, or an image
            pinned earlier in the file is used again without its digest.

    Example:
        Pins read from a committed, Dependabot-maintained Dockerfile hash the
        same image a registry lookup would::

            spec = ImageSpec.from_registry("python:3.12-slim")
            pins = parse_dockerfile_pins(Path("Dockerfile").read_text())
            print(spec.to_dockerfile(resolved_digests=pins))
    """
    text = _require_text(
        text,
        function="parse_dockerfile_pins",
        expected="the Dockerfile contents as str",
    )
    strict = validate_bool(strict, field="strict")
    pins: dict[str, _Pin] = {}
    stages = _StageState() if strict else None
    for instruction in _iter_instructions(_physical_lines(text)):
        _collect_pins(instruction, pins, stages)
    return {reference: pin.digest for reference, pin in pins.items()}


def load_dockerfile_pins(path: str | os.PathLike[str], *, strict: bool = False) -> dict[str, str]:
    """Read a Dockerfile file and return its digest pins as ``resolved_digests``.

    Parses exactly like :func:`parse_dockerfile_pins`, with the file handling a
    build needs: the file is read as bytes and rejected once it exceeds 16 MiB
    (a real Dockerfile is far smaller, so an oversized file is refused instead of
    buffered), and a UTF-8 byte-order mark is accepted.

    Args:
        path: Path to the Dockerfile.
        strict: Verify pin completeness across ``FROM``, ``COPY --from=``, and
            ``RUN --mount=type=bind|cache,from=`` as described in
            :func:`parse_dockerfile_pins`.

    Returns:
        Image reference to OCI digest, in the order the pins first appear.

    Raises:
        TypeError: If ``path`` is neither a :class:`str` nor an
            :class:`os.PathLike` producing a text path.
        SpecValidationError: If ``strict`` is not a :class:`bool` (rejected
            before the file is opened), the file exceeds 16 MiB, or it violates
            the parsing contract of :func:`parse_dockerfile_pins`.
        UnicodeDecodeError: If the file is not valid UTF-8.
        OSError: ``FileNotFoundError``, ``IsADirectoryError``, and
            ``PermissionError`` from opening or reading the file propagate
            unchanged.

    Example:
        Feed the pins into a build without any registry lookup::

            pins = load_dockerfile_pins("Dockerfile")
            await spec.build("app", resolved_digests=pins)
    """
    strict = validate_bool(strict, field="strict")
    try:
        resolved = os.fspath(path)
    except TypeError as error:
        raise TypeError(
            f"load_dockerfile_pins() expects a str or os.PathLike path, got {type(path).__name__}"
        ) from error
    file_path = _require_text(resolved, function="load_dockerfile_pins", expected="a text path")
    with Path(file_path).open("rb") as handle:
        contents = handle.read(_MAX_DOCKERFILE_BYTES + 1)
    if len(contents) > _MAX_DOCKERFILE_BYTES:
        raise SpecValidationError(
            f"Dockerfile {file_path} is larger than the {_MAX_DOCKERFILE_BYTES} byte limit"
        )
    return parse_dockerfile_pins(contents.decode("utf-8-sig"), strict=strict)


def match_dockerfile_pin(
    pins: Mapping[str, str],
    repository: str,
    tag_pattern: str,
    *,
    default: str | None = None,
) -> str:
    """Select the pinned reference ``pins`` holds for a repository and tag pattern.

    :func:`parse_dockerfile_pins` and :func:`load_dockerfile_pins` key every pin by
    the image reference it was read from, including its tag when it has one,
    because that exact spelling is what rendering looks up in
    ``resolved_digests``. A digest is therefore never applied to a tag it was not
    pinned for.

    Dependabot keeps such a file fresh in one of two ways, and only one of them
    changes the key:

    * A minor-floating, digest-pinned tag (``python:3.14-slim@sha256:...``) keeps
      the same key when the digest is refreshed, so the loader output can be
      passed straight to ``resolved_digests=`` with no lookup. Prefer this shape
      when the base image's patch level is not part of the specification.
    * An exact patch tag (``python:3.14.2-slim@sha256:...`` bumped to
      ``python:3.14.3-slim@sha256:...``) changes the key. A spec still naming the
      previous patch tag then finds no digest and fails closed with the
      missing-reference error instead of silently reusing an older manifest,
      so select the refreshed key from ``pins`` with this helper before
      constructing the spec.

    Args:
        pins: Mapping returned by a Dockerfile pin loader, image reference to
            OCI digest. Its values are never read here; digest validation stays
            with the renderer.
        repository: Untagged repository to select, such as ``python`` or
            ``ghcr.io/acme/tools``, including a registry host with a port such
            as ``localhost:5000/team/app``. Compared verbatim, without registry
            domain or ``:latest`` normalization.
        tag_pattern: Regular expression matched against the whole tag with
            :meth:`re.Pattern.fullmatch`, such as ``r"3\\.14\\.\\d+-slim"``.
        default: Reference returned when no pin matches. It is validated
            immediately, even when a pin does match, and must name the same
            repository with a tag this pattern matches, so a typo cannot fall
            through to a reference outside the intended policy.

    Returns:
        The matching pin key exactly as it appears in ``pins``, or ``default``
        when nothing matches.

    Raises:
        TypeError: If ``pins`` is not a :class:`~collections.abc.Mapping` or
            ``tag_pattern`` is not a :class:`str`.
        SpecValidationError: If a pin key is not a :class:`str`, ``repository``
            or ``default`` is not a valid reference, ``tag_pattern`` is empty
            or not a valid regular expression, ``default`` names another
            repository or a tag the pattern rejects, more than one pin matches,
            or nothing matches and no ``default`` is given.

    Example:
        An exact patch-tag policy follows a Dependabot bump without moving a
        digest onto another tag::

            pins = load_dockerfile_pins("Dockerfile")
            base = match_dockerfile_pin(
                pins, "python", r"3\\.14\\.\\d+-slim", default="python:3.14.2-slim"
            )
            spec = ImageSpec.from_registry(base)
            print(spec.to_dockerfile(resolved_digests=pins))
    """
    supplied_pins: object = pins
    if not isinstance(  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime type boundary
        supplied_pins, Mapping
    ):
        raise TypeError(
            "match_dockerfile_pin() expects pins as a mapping of image reference to digest, "
            f"got {type(supplied_pins).__name__}"
        )
    references: list[str] = []
    for key in supplied_pins:
        if not isinstance(key, str):  # pyright: ignore[reportUnnecessaryIsInstance]  # runtime type boundary
            raise SpecValidationError(
                f"pins keys must be str image references, got {type(key).__name__}: {key!r}"
            )
        references.append(key)

    validated_repository = validate_repo_name(repository, field="repository")
    pattern_text = _require_text(
        tag_pattern, function="match_dockerfile_pin", expected="the tag pattern as str"
    )
    if not pattern_text:
        raise SpecValidationError("tag_pattern must be a non-empty regular expression")
    try:
        pattern = re.compile(pattern_text)
    except re.error as error:
        raise SpecValidationError(
            f"Invalid tag_pattern: {pattern_text!r} is not a regular expression: {error}"
        ) from error
    if default is not None:
        _validate_pin_default(default, validated_repository, pattern, pattern_text)

    matched: list[str] = []
    observed_tags: list[str] = []
    for reference in references:
        tagged = _split_repository_and_tag(reference)
        if tagged is None:
            continue
        reference_repository, reference_tag = tagged
        if reference_repository != validated_repository:
            continue
        observed_tags.append(reference_tag)
        if pattern.fullmatch(reference_tag) is not None:
            matched.append(reference)

    if len(matched) > 1:
        raise SpecValidationError(
            f"tag_pattern {pattern_text!r} matches more than one pinned reference for "
            f"repository {validated_repository!r}: "
            f"{', '.join(repr(reference) for reference in matched)}; "
            "narrow the pattern to select one tag"
        )
    if matched:
        return matched[0]
    if default is not None:
        return default
    if observed_tags:
        raise SpecValidationError(
            f"No pinned reference for repository {validated_repository!r} matches "
            f"tag_pattern {pattern_text!r}; observed tags: "
            f"{', '.join(repr(tag) for tag in observed_tags)}"
        )
    raise SpecValidationError(
        f"No pinned reference for repository {validated_repository!r} matches "
        f"tag_pattern {pattern_text!r}; the pins hold no tagged reference for that "
        "repository"
    )


def _split_repository_and_tag(reference: str) -> tuple[str, str] | None:
    """Split a ``<repository>:<tag>`` reference at its tag separator, if it has one.

    The separator is the last ``:``, and only when it follows the last ``/``, so
    a registry port is never mistaken for a tag: ``localhost:5000/team/app:1``
    splits into its repository and ``1``, while ``localhost:5000/team/app`` and
    ``[::1]:5000/team/app`` have no tag at all. Digest references and references
    whose trailing tag is empty are not tag-separated references either.
    """
    if "@" in reference:
        return None
    separator = reference.rfind(":")
    if separator <= reference.rfind("/"):
        return None
    tag = reference[separator + 1 :]
    if not tag:
        return None
    return reference[:separator], tag


def _validate_pin_default(
    default: object,
    repository: str,
    pattern: re.Pattern[str],
    tag_pattern: str,
) -> None:
    """Validate a ``match_dockerfile_pin()`` fallback against the selection policy."""
    validated = validate_tagged_image_ref(default, field="default")
    # A validated tag cannot contain ``/``, so the last ``:`` is the tag separator
    # even when the repository carries a registry port.
    default_repository, _, default_tag = validated.rpartition(":")
    if default_repository != repository:
        raise SpecValidationError(
            f"Invalid default: {validated!r} names repository {default_repository!r}, "
            f"not {repository!r}"
        )
    if pattern.fullmatch(default_tag) is None:
        raise SpecValidationError(
            f"Invalid default: tag {default_tag!r} of {validated!r} does not match "
            f"tag_pattern {tag_pattern!r}"
        )


@dataclass(frozen=True, slots=True)
class _Pin:
    """One accepted digest pin, with the line it was first seen on."""

    digest: str
    line: int


@dataclass(slots=True)
class _StageState:
    """The build stages a strict parse can prove exist before the current line.

    Only a stage closed by a later ``FROM`` counts as earlier, so a reference to
    the stage the instruction belongs to, or to a stage further down the file,
    is never exempt from needing a digest.
    """

    prior_names: set[str] = field(default_factory=set[str])
    prior_count: int = 0
    has_current: bool = False
    current_name: str | None = None

    def finalize_current(self) -> None:
        """Move the stage the previous ``FROM`` opened into the earlier stages."""
        if not self.has_current:
            return
        self.prior_count += 1
        if self.current_name is not None:
            self.prior_names.add(self.current_name.lower())
        self.has_current = False
        self.current_name = None

    def begin_current(self, alias: str | None) -> None:
        """Record the stage a validated ``FROM`` opens."""
        self.has_current = True
        self.current_name = alias


@dataclass(frozen=True, slots=True)
class _Instruction:
    """One logical Dockerfile instruction: keyword, arguments, and first line."""

    keyword: str
    args: str
    line: int


@dataclass(frozen=True, slots=True)
class _Heredoc:
    """A heredoc opened by an instruction: its delimiter and tab-stripping mode."""

    delimiter: str
    tab_stripped: bool


def _require_text(value: object, *, function: str, expected: str) -> str:
    """Reject a wrong runtime type at a public entry point with a clear TypeError.

    Public entry points annotate text arguments, but untyped callers pass bytes,
    integers, or ``None``; failing here beats an ``AttributeError`` from deeper
    parsing or matching. It also rejects the bytes paths ``os.fspath`` accepts,
    because a bytes path cannot name a Dockerfile this function can read.
    """
    if not isinstance(value, str):
        raise TypeError(f"{function}() expects {expected}, got {type(value).__name__}")
    return value


def _physical_lines(text: str) -> list[str]:
    """Strip one leading UTF-8 BOM and split on LF, dropping CR from CRLF."""
    return [line.removesuffix("\r") for line in text.removeprefix("\ufeff").split("\n")]


def _line_error(line: int, message: str) -> SpecValidationError:
    """Build the error type every rejected Dockerfile raises, naming its line."""
    return SpecValidationError(f"Dockerfile line {line}: {message}")


def _parser_directives(lines: Sequence[str]) -> tuple[str, int]:
    """Return the active escape character and the first line after the directive block.

    Only a directive recognised by BuildKit continues the block; any other
    comment, blank line, or instruction ends it, so a later directive spelling
    stays an ordinary comment.
    """
    escape = "\\"
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        match = _PARSER_DIRECTIVE_RE.match(stripped)
        if match is None:
            break
        if match.group("name").lower() == "escape":
            value = match.group("value")
            if value not in _ESCAPE_CHARACTERS:
                raise _line_error(
                    index + 1,
                    f"the escape directive must be a backslash or a backtick, got {value!r}",
                )
            escape = value
        index += 1
    return escape, index


def _iter_instructions(lines: Sequence[str]) -> Iterator[_Instruction]:
    """Yield each instruction in Dockerfile order, consuming its heredoc bodies."""
    escape, index = _parser_directives(lines)
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        line = index + 1
        text, index = _logical_line(lines, index, escape)
        parts = text.split(None, 1)
        if not parts:
            continue
        instruction = _Instruction(
            keyword=parts[0].upper(),
            args=parts[1] if len(parts) > 1 else "",
            line=line,
        )
        index = _skip_heredoc_bodies(lines, index, _heredocs(instruction), instruction.line)
        yield instruction


def _logical_line(lines: Sequence[str], index: int, escape: str) -> tuple[str, int]:
    """Join a continued instruction and return it with the next unconsumed line index.

    Docker drops comment and blank lines that sit between continued lines, so
    neither one ends the logical instruction.
    """
    pieces: list[str] = []
    current = lines[index]
    index += 1
    while True:
        continued, piece = _split_continuation(current, escape)
        pieces.append(piece)
        if not continued:
            return "".join(pieces), index
        while index < len(lines):
            stripped = lines[index].strip()
            if stripped and not stripped.startswith("#"):
                break
            index += 1
        if index >= len(lines):
            return "".join(pieces), index
        current = lines[index]
        index += 1


def _split_continuation(line: str, escape: str) -> tuple[bool, str]:
    """Whether ``line`` continues onto the next line, and the line without its marker.

    Docker permits spaces or tabs after the escape character and drops both, so a
    trailing-whitespace edit cannot silently turn one instruction into two. An
    escape character preceded by another escape is literal, not a continuation.
    """
    trimmed = line.rstrip(" \t")
    if not trimmed.endswith(escape) or (len(trimmed) > 1 and trimmed[-2] == escape):
        return False, line
    return True, trimmed[: -len(escape)]


def _heredocs(instruction: _Instruction) -> tuple[_Heredoc, ...]:
    """Return the heredocs the instruction opens, honouring the heredoc-capable forms.

    Only shell-form ``RUN``, ``COPY``, ``ADD``, and an ``ONBUILD`` wrapper around
    one of those can open a heredoc; a JSON exec-form array is argument data, so
    a ``"<<EOF"`` element inside it never starts one.
    """
    keyword, args = instruction.keyword, instruction.args
    if keyword == "ONBUILD":
        nested = args.split(None, 1) or [""]
        keyword = nested[0].upper()
        args = nested[1] if len(nested) > 1 else ""
    if keyword not in _HEREDOC_INSTRUCTIONS or _is_json_exec_form(args):
        return ()
    words = _run_heredoc_words(args) if keyword == "RUN" else _shell_words(args)
    return _heredoc_markers(words, instruction.line)


def _is_json_exec_form(args: str) -> bool:
    """Whether Docker reads the arguments as a JSON exec-form array.

    Docker tries to JSON-decode the arguments and falls back to shell form when
    that fails, so ``RUN [ -f /x ]`` stays shell form while ``RUN ["sh"]`` does
    not. Leading ``--flag`` tokens are skipped first because flags precede the
    command in either form.
    """
    index = 0
    length = len(args)
    while True:
        while index < length and args[index].isspace():
            index += 1
        if not args.startswith("--", index):
            break
        while index < length and not args[index].isspace():
            index += 1
    if index >= length or args[index] != "[":
        return False
    try:
        parsed: object = json.loads(args[index:])
    except ValueError:
        return False
    return isinstance(parsed, list)


def _heredoc_markers(words: Sequence[str], line: int) -> tuple[_Heredoc, ...]:
    """Find heredoc markers among the instruction's shell words.

    ``<<<`` is a herestring and ``"<<EOF"`` is a quoted argument, so neither
    opens a heredoc, matching how Docker reads them.
    """
    markers: list[_Heredoc] = []
    index = 0
    while index < len(words):
        match = _HEREDOC_MARKER_RE.match(words[index])
        if match is None:
            index += 1
            continue
        word = match.group("word")
        if word.startswith("<"):
            index += 1
            continue
        if not word:
            index += 1
            if index >= len(words) or not words[index]:
                raise _line_error(line, "a heredoc marker is missing its delimiter word")
            word = words[index]
        delimiter = _unquote_shell_word(word, line, "a heredoc delimiter")
        if not delimiter:
            raise _line_error(line, "a heredoc delimiter cannot be empty")
        markers.append(_Heredoc(delimiter=delimiter, tab_stripped=match.group("chomp") == "-"))
        index += 1
    return tuple(markers)


def _unquote_shell_word(word: str, line: int, description: str) -> str:
    """Remove shell quoting and escapes from one token without expanding it."""
    if not word:
        return ""
    if len(word) > _MAX_SHELL_WORD_CHARS:
        raise _line_error(
            line,
            f"{description} exceeds the {_MAX_SHELL_WORD_CHARS} character limit",
        )
    try:
        words = shlex.split(word, comments=False, posix=True)
    except ValueError as error:
        raise _line_error(line, f"{description} has unmatched quoting") from error
    if len(words) != 1:
        raise _line_error(line, f"{description} is not one shell word")
    return words[0]


def _skip_heredoc_bodies(
    lines: Sequence[str], index: int, heredocs: Sequence[_Heredoc], line: int
) -> int:
    """Consume every heredoc body and return the index after the last delimiter.

    Bodies are read in the order the markers appear, and a missing closing line
    fails closed: treating the rest of the file as instruction text could invent
    pins that Docker would never pull.
    """
    for heredoc in heredocs:
        while True:
            if index >= len(lines):
                raise _line_error(
                    line,
                    f"unterminated heredoc; expected a line containing only {heredoc.delimiter!r}",
                )
            candidate = lines[index]
            index += 1
            if heredoc.tab_stripped:
                candidate = candidate.lstrip("\t")
            if candidate == heredoc.delimiter:
                break
    return index


def _collect_pins(
    instruction: _Instruction, pins: dict[str, _Pin], stages: _StageState | None
) -> None:
    """Record every pinned image reference the instruction names.

    A ``stages`` tracker (strict mode) validates each reference before its pin is
    recorded and is advanced by ``FROM``, which is what makes an earlier stage
    exempt from needing a digest.
    """
    match instruction.keyword:
        case "FROM":
            _collect_from(instruction, pins, stages)
        case "COPY":
            source = _copy_source(instruction)
            if source is not None:
                _record_reference(source, instruction.line, pins, stages, allow_stage_index=True)
        case "RUN":
            _collect_mount_sources(instruction, pins, stages)
        case _:
            pass


def _collect_from(
    instruction: _Instruction, pins: dict[str, _Pin], stages: _StageState | None
) -> None:
    """Record the ``FROM`` image pin and, in strict mode, track the stage it opens."""
    words = _from_words(instruction)
    if stages is None:
        if words:
            reference = _unquote_shell_word(words[0], instruction.line, "the FROM image")
            _record_reference(reference, instruction.line, pins, None, allow_stage_index=False)
        return
    stages.finalize_current()
    if not words:
        raise _line_error(instruction.line, "FROM is missing its image reference")
    alias = _from_alias(words, instruction.line)
    reference = _unquote_shell_word(words[0], instruction.line, "the FROM image")
    _record_reference(reference, instruction.line, pins, stages, allow_stage_index=False)
    # A stage only becomes exempt once its own FROM has validated, so a
    # self-reference is reported instead of being accepted.
    stages.begin_current(alias)


def _from_words(instruction: _Instruction) -> list[str]:
    """Return the words after a ``FROM`` line's leading flags.

    Flags precede the image, and ``--platform`` may carry its value as a separate
    word, so a value-less flag skips that word too.
    """
    words = _shell_words(instruction.args)
    index = 0
    while index < len(words) and words[index].startswith("--"):
        if words[index] == "--":
            index += 1
            break
        index += 1 if "=" in words[index] else 2
    return words[index:]


def _from_alias(words: Sequence[str], line: int) -> str | None:
    """Validate the strict ``FROM`` tail in ``words`` and return its stage alias."""
    if len(words) == 1:
        return None
    if len(words) != 3 or words[1].upper() != "AS":
        raise _line_error(line, "FROM must be either '<image>' or '<image> AS <stage name>'")
    alias = _unquote_shell_word(words[2], line, "the FROM stage name")
    try:
        return validate_stage_name(alias, field="FROM stage name")
    except SpecValidationError as error:
        raise _line_error(line, str(error)) from error


def _record_reference(
    reference: str,
    line: int,
    pins: dict[str, _Pin],
    stages: _StageState | None,
    *,
    allow_stage_index: bool,
) -> None:
    """Enforce the mode's rules for one external image reference and record its pin."""
    if stages is None:
        pinned = _pinned_reference(reference)
    else:
        pinned = _validate_strict_reference(
            reference, line, stages, pins, allow_stage_index=allow_stage_index
        )
    if pinned is not None:
        _record_pin(pins, pinned, line)


def _validate_strict_reference(
    reference: str,
    line: int,
    stages: _StageState,
    pins: Mapping[str, _Pin],
    *,
    allow_stage_index: bool,
) -> str | None:
    """Return the digest-pinned reference to record, or ``None`` when it is exempt.

    ``scratch`` and a stage defined strictly earlier are the only exemptions.
    Everything else must carry an ``@<digest>`` pin: a ``$`` variable cannot be
    verified statically, a numeric index only names a stage the build already
    produced, and a name pinned earlier without its digest here would let an
    unpinned image in.
    """
    if "$" in reference:
        raise _line_error(
            line, f"{reference!r} contains a variable, so its digest cannot be verified"
        )
    if "@" in reference:
        return reference
    if _is_prior_stage(reference, stages, allow_stage_index=allow_stage_index):
        return None
    index = _stage_index(reference) if allow_stage_index else None
    if index is not None:
        raise _line_error(
            line,
            f"stage index {reference} does not name a stage defined before this line "
            f"({stages.prior_count} defined so far)",
        )
    if stages.current_name is not None and reference.lower() == stages.current_name.lower():
        raise _line_error(line, f"{reference!r} refers to the stage the instruction belongs to")
    earlier = pins.get(reference)
    if earlier is not None:
        raise _line_error(
            line,
            f"{reference!r} has no digest here but was pinned as {earlier.digest} "
            f"on line {earlier.line}",
        )
    raise _line_error(
        line,
        f"{reference!r} is an unpinned external image; add an @<digest> pin, or name "
        "an earlier stage or 'scratch'",
    )


def _stage_index(reference: str) -> str | None:
    """Return the canonical decimal stage index, or ``None`` for another reference."""
    if _STAGE_INDEX_RE.fullmatch(reference) is None:
        return None
    return reference.lstrip("0") or "0"


def _is_prior_stage(reference: str, stages: _StageState, *, allow_stage_index: bool) -> bool:
    """Whether ``reference`` provably names ``scratch`` or an earlier stage."""
    folded = reference.lower()
    if folded == "scratch" or folded in stages.prior_names:
        return True
    index = _stage_index(reference) if allow_stage_index else None
    if index is None:
        return False
    # Lexical comparison avoids Python's integer-string conversion limit on invalid input.
    prior_count = str(stages.prior_count)
    return len(index) < len(prior_count) or (len(index) == len(prior_count) and index < prior_count)


def _copy_source(instruction: _Instruction) -> str | None:
    """Return the source a ``COPY --from=`` selects, or ``None`` without the flag.

    Docker's other ``COPY`` flags (``--chown``, ``--chmod``, ``--link``, and so
    on) are skipped. A repeated or empty ``--from`` fails closed: silently using
    either value could pin the wrong image in the produced mapping.
    """
    words = _shell_words(instruction.args)
    source: str | None = None
    index = 0
    while index < len(words) and words[index].startswith("--"):
        word = words[index]
        if word == "--":
            break
        if word == "--from" or word.startswith("--from="):
            if source is not None:
                raise _line_error(instruction.line, "COPY has more than one --from flag")
            if word == "--from":
                index += 1
                if index >= len(words) or words[index].startswith("--"):
                    source = ""
                else:
                    source = words[index]
            else:
                source = word[len("--from=") :]
            source = _unquote_shell_word(source, instruction.line, "the COPY --from value")
            if not source:
                raise _line_error(instruction.line, "COPY --from is missing its source reference")
        index += 1
    return source


def _collect_mount_sources(
    instruction: _Instruction, pins: dict[str, _Pin], stages: _StageState | None
) -> None:
    """Resolve the source of every leading ``RUN --mount`` that copies from an image."""
    for values in _run_mount_sources(instruction):
        if _has_conflicting_sources(values, stages):
            raise _line_error(
                instruction.line, "RUN --mount repeats 'from' with conflicting values"
            )
        source = values[-1]
        if source:
            _record_reference(source, instruction.line, pins, stages, allow_stage_index=False)


def _has_conflicting_sources(values: Sequence[str], stages: _StageState | None) -> bool:
    """Whether one mount's repeated ``from=`` names two different sources.

    BuildKit applies last-wins semantics to a repeated ``from``, so a repeat is
    harmless only when every value names the same source or one the build can
    already produce. Default mode rejects a repeat involving a pinned image,
    since that is the only value it records; strict mode rejects any repeat it
    cannot prove local to the file.
    """
    distinct = tuple(dict.fromkeys(values))
    if len(distinct) < 2:
        return False
    if stages is None:
        return any(_pinned_reference(value) is not None for value in distinct)
    return any(
        value and not _is_prior_stage(value, stages, allow_stage_index=False) for value in distinct
    )


def _run_mount_sources(instruction: _Instruction) -> Iterator[tuple[str, ...]]:
    """Yield the ``from=`` values of each leading ``RUN --mount`` with a source.

    Only leading ``--mount`` flags are read, so a command that merely mentions a
    mount later (``RUN echo --mount=...``) can never be misread as a directive.
    """
    words = _shell_words(instruction.args)
    index = 0
    while index < len(words) and words[index].startswith("--"):
        word = words[index]
        if word == "--":
            break
        if word == "--mount" or word.startswith("--mount="):
            if word == "--mount":
                index += 1
                specification = (
                    "" if index >= len(words) or words[index].startswith("--") else words[index]
                )
            else:
                specification = word[len("--mount=") :]
            values = _mount_source_values(specification, instruction.line)
            if values is not None:
                yield values
        index += 1


def _strip_single_shell_quotes(specification: str, line: int) -> str:
    """Remove shell single-quoted spans before the mount's CSV parse.

    Double quotes belong to the CSV grammar too, so they and backslash-escaped
    characters stay verbatim. Single quotes inside a double-quoted span are
    ordinary characters and likewise stay untouched.
    """
    unquoted: list[str] = []
    index = 0
    double_quoted = False
    while index < len(specification):
        character = specification[index]
        if character == "\\" and index + 1 < len(specification):
            unquoted.append(specification[index : index + 2])
            index += 2
            continue
        if character == '"':
            double_quoted = not double_quoted
            unquoted.append(character)
            index += 1
            continue
        if character == "'" and not double_quoted:
            closing = specification.find("'", index + 1)
            if closing < 0:
                raise _line_error(line, "the RUN --mount value has unmatched quoting")
            unquoted.append(specification[index + 1 : closing])
            index = closing + 1
            continue
        unquoted.append(character)
        index += 1
    return "".join(unquoted)


def _mount_source_values(specification: str, line: int) -> tuple[str, ...] | None:
    """Return every ``from=`` value one mount specification names, if it has a source."""
    if len(specification) > _MAX_SHELL_WORD_CHARS:
        raise _line_error(
            line,
            f"the RUN --mount value exceeds the {_MAX_SHELL_WORD_CHARS} character limit",
        )
    specification = _strip_single_shell_quotes(specification, line)
    if (
        len(specification) >= 2
        and specification[0] in "'\""
        and specification[-1] == specification[0]
    ):
        specification = _unquote_shell_word(specification, line, "the RUN --mount value")
    options, from_values = _mount_options(specification, line)
    mount_type = _unquote_shell_word(options.get("type", "bind"), line, "the mount type")
    if mount_type.lower() not in _MOUNT_TYPES_WITH_SOURCE:
        return None
    if not from_values:
        return None
    return tuple(_unquote_shell_word(raw, line, "the mount 'from' value") for raw in from_values)


def _mount_options(specification: str, line: int) -> tuple[dict[str, str], tuple[str, ...]]:
    """Parse one ``RUN --mount`` CSV record into last-wins options and all ``from`` values.

    BuildKit accepts bare boolean options (``rw``, ``ro``) next to ``key=value``
    pairs and applies last-wins semantics for repeated keys. Every ``from``
    value is still returned in order so conflicting repeated pinned ``from=``
    options can fail closed. The shared ``parse_buildx_csv_fields`` helper is
    not used here because it requires ``=`` on every field, which would reject
    the bare ``rw`` this package's own ``to_dockerfile()`` emits for a writable
    bind mount.
    """
    try:
        records = list(csv.reader([specification], strict=True))
    except csv.Error as error:
        raise _line_error(line, "RUN --mount has a malformed option list") from error
    if len(records) != 1 or not records[0]:
        raise _line_error(line, "RUN --mount is missing its mount options")
    options: dict[str, str] = {}
    from_values: list[str] = []
    for option in records[0]:
        key, separator, value = option.partition("=")
        name = key.lower()
        if not name:
            raise _line_error(line, "RUN --mount has an option with an empty name")
        option_value = value if separator else ""
        options[name] = option_value
        if name == "from":
            from_values.append(option_value)
    return options, tuple(from_values)


def _pinned_reference(reference: str) -> str | None:
    """Return ``reference`` when it is a pinned external image, else ``None``.

    A reference without ``@`` is a floating tag that this loader cannot pin, and
    one containing ``$`` is a build argument that only the builder can expand.
    """
    if "@" not in reference or "$" in reference:
        return None
    return reference


def _record_pin(pins: dict[str, _Pin], reference: str, line: int) -> None:
    """Validate one pinned reference and record it, rejecting a conflicting digest."""
    name, _, digest = reference.partition("@")
    if not name:
        raise _line_error(line, f"pinned reference {reference!r} has no image name")
    try:
        validate_image_ref(reference, field="image reference")
    except SpecValidationError as error:
        raise _line_error(line, f"invalid pinned image reference {reference!r}: {error}") from error
    existing = pins.get(name)
    if existing is None:
        pins[name] = _Pin(digest=digest, line=line)
        return
    if existing.digest != digest:
        raise _line_error(
            line,
            f"conflicting digest pins for {name!r}: {existing.digest} on line "
            f"{existing.line} and {digest} on line {line}",
        )


def _run_heredoc_words(text: str) -> list[str]:
    """Split shell-form ``RUN`` arguments into words the way the shell reads them.

    Unlike :func:`_shell_words`, this tokenizer understands the shell grammar
    that surrounds a heredoc marker: it elides shell arithmetic so a bitshift
    ``<<`` never looks like a marker, tokenizes ``<`` / ``<<`` / ``<<-`` /
    ``<<<`` and other shell operators so glued markers such as ``cat<<EOF``
    split cleanly, honours ANSI-C ``$'...'`` quoting escapes, and stops at a
    token-start ``#`` so a trailing comment cannot open a heredoc. An elided
    arithmetic block keeps its original text between its neighbours, so
    ``$((1))#`` stays one word and a delimiter containing an arithmetic
    expansion still matches its closing line literally. Balanced command
    substitutions also stay intact in a delimiter, but are scanned elsewhere so
    heredocs nested in them remain visible. Hashes, whitespace, and shell
    operators inside a parameter expansion stay word content, while command
    substitutions nested in that expansion are still scanned for heredocs.
    """
    matches, command_substitution_closes = _match_shell_parens(text)
    words: list[str] = []
    current: list[str] = []
    index = 0
    length = len(text)
    at_word_start = True
    expecting_heredoc_delimiter = False
    parameter_depth = 0
    # (Parameter depth, closing index) for command substitutions in expansions.
    parameter_commands: list[tuple[int, int]] = []

    def flush_word() -> None:
        nonlocal expecting_heredoc_delimiter
        if current:
            words.append("".join(current))
            current.clear()
            expecting_heredoc_delimiter = False

    while index < length:
        character = text[index]
        in_parameter_command = bool(
            parameter_commands and parameter_commands[-1][0] == parameter_depth
        )
        in_parameter_word = parameter_depth > 0 and not in_parameter_command
        if character in " \t":
            if in_parameter_word:
                current.append(character)
                at_word_start = False
            else:
                flush_word()
                at_word_start = True
            index += 1
            continue
        if at_word_start and character == "#" and parameter_depth == 0:
            break
        if character == "$" and text.startswith("{", index + 1):
            parameter_depth += 1
            current.append("${")
            index += 2
            at_word_start = False
            continue
        if character == "}" and parameter_depth > 0:
            parameter_depth -= 1
            while parameter_commands and parameter_commands[-1][0] > parameter_depth:
                parameter_commands.pop()
            current.append(character)
            index += 1
            at_word_start = False
            continue
        if character == "$" and text.startswith("$", index + 1):
            current.append("$$")
            index += 2
            at_word_start = False
            continue
        if character == "$" and text.startswith("'", index + 1):
            end = _skip_quoted(text, index + 1, escape_single=True)
            current.append(text[index:end])
            index = end
            at_word_start = False
            continue
        if character == "$" and text.startswith("((", index + 1):
            end = _arithmetic_end(matches, index + 1)
            if end is not None:
                current.append(text[index:end])
                index = end
                at_word_start = False
                continue
        if character == "$" and text.startswith("(", index + 1):
            close = matches.get(index + 1)
            if expecting_heredoc_delimiter and close is not None:
                current.append(text[index : close + 1])
                index = close + 1
                at_word_start = False
                continue
            if parameter_depth > 0:
                # An unmatched substitution stays in command context so malformed
                # input cannot hide a later marker inside the parameter expansion.
                parameter_commands.append((parameter_depth, close if close is not None else -1))
        if (
            at_word_start
            and not in_parameter_word
            and character == "("
            and text.startswith("((", index)
        ):
            end = _arithmetic_end(matches, index)
            if end is not None:
                flush_word()
                words.append("")
                expecting_heredoc_delimiter = False
                index = end
                at_word_start = True
                continue
        if character in "'\"":
            end = _skip_quoted(text, index)
            current.append(text[index:end])
            index = end
            at_word_start = False
            continue
        if character == "\\":
            end = min(index + 2, length)
            current.append(text[index:end])
            index = end
            at_word_start = False
            continue
        if character == "<":
            if in_parameter_word:
                current.append(character)
                at_word_start = False
                index += 1
                continue
            flush_word()
            if text.startswith("<<<", index):
                words.append("")
                expecting_heredoc_delimiter = False
                index += 3
            elif text.startswith("<<", index):
                if expecting_heredoc_delimiter:
                    words.append("")
                if text.startswith("<<-", index):
                    words.append("<<-")
                    index += 3
                else:
                    words.append("<<")
                    index += 2
                expecting_heredoc_delimiter = True
            else:
                words.append("")
                expecting_heredoc_delimiter = False
                index += 1
            at_word_start = True
            continue
        if character in _SHELL_OPERATORS:
            if in_parameter_word:
                current.append(character)
                at_word_start = False
            else:
                flush_word()
                words.append("")
                expecting_heredoc_delimiter = False
                at_word_start = not (character == ")" and index in command_substitution_closes)
            if character == ")" and in_parameter_command and index == parameter_commands[-1][1]:
                parameter_commands.pop()
            index += 1
            continue
        current.append(character)
        at_word_start = False
        index += 1
    flush_word()
    return words


def _match_shell_parens(text: str) -> tuple[dict[int, int], set[int]]:
    """Map structural shell parentheses to the indexes that close them.

    Also returns the closing-parenthesis indexes that end a ``$(...)`` command
    substitution so the word tokenizer knows a following ``#`` stays inside the
    current word rather than starting a comment.

    Quotes (including ANSI-C ``$'...'``), escapes, shell comments, and literal
    parameter-expansion text are skipped so their parentheses never pair.
    Parentheses that open command or arithmetic groups inside a parameter
    expansion still match. An unmatched ``)`` (as in ``case a)``) is ignored
    instead of ending the scan.
    """
    matches: dict[int, int] = {}
    command_substitution_closes: set[int] = set()
    # (Opening index, whether it opened a $(...) command substitution)
    open_parens: list[tuple[int, bool]] = []
    index = 0
    length = len(text)
    at_comment_start = True
    parameter_depth = 0
    # (Parameter depth, opening index) for structural groups in expansions.
    parameter_parens: list[tuple[int, int]] = []
    while index < length:
        character = text[index]
        if character == "$" and text.startswith("{", index + 1):
            parameter_depth += 1
            at_comment_start = False
            index += 2
        elif character == "}" and parameter_depth > 0:
            parameter_depth -= 1
            while parameter_parens and parameter_parens[-1][0] > parameter_depth:
                parameter_parens.pop()
            at_comment_start = False
            index += 1
        elif character == "$" and text.startswith("$", index + 1):
            at_comment_start = False
            index += 2
        elif character == "$" and text.startswith("'", index + 1):
            index = _skip_quoted(text, index + 1, escape_single=True)
            at_comment_start = False
        elif character == "$" and text.startswith("(", index + 1):
            open_index = index + 1
            open_parens.append((open_index, True))
            if parameter_depth > 0:
                parameter_parens.append((parameter_depth, open_index))
            at_comment_start = True
            index += 2
        elif character in "'\"":
            index = _skip_quoted(text, index)
            at_comment_start = False
        elif character == "\\":
            index = min(index + 2, length)
            at_comment_start = False
        elif at_comment_start and character == "#" and parameter_depth == 0:
            break
        elif character == "(":
            if parameter_depth == 0:
                open_parens.append((index, False))
            else:
                in_parameter_group = bool(
                    parameter_parens and parameter_parens[-1][0] == parameter_depth
                )
                if in_parameter_group:
                    open_parens.append((index, False))
                    parameter_parens.append((parameter_depth, index))
            at_comment_start = True
            index += 1
        elif character == ")":
            closes_command_substitution = False
            if parameter_depth == 0:
                if open_parens:
                    open_index, closes_command_substitution = open_parens.pop()
                    matches[open_index] = index
            elif parameter_parens and parameter_parens[-1][0] == parameter_depth:
                _, expected_open = parameter_parens[-1]
                if open_parens and open_parens[-1][0] == expected_open:
                    open_index, closes_command_substitution = open_parens.pop()
                    parameter_parens.pop()
                    matches[open_index] = index
            if closes_command_substitution:
                command_substitution_closes.add(index)
            at_comment_start = not closes_command_substitution
            index += 1
        else:
            at_comment_start = character in " \t" or character in _SHELL_OPERATORS
            index += 1
    return matches, command_substitution_closes


def _arithmetic_end(matches: dict[int, int], open_outer: int) -> int | None:
    """Return the index after a balanced ``((...))`` block, or ``None`` if it is not one.

    ``$((...))`` and a statement-start ``((...))`` are arithmetic only when the
    two opening parentheses are adjacent and so are their closing parentheses.
    A nested subshell such as ``((cat <<EOF); echo hi)`` reuses the double
    parenthesis but closes the two levels separately, so the ``<<EOF`` in it
    stays a real heredoc marker.
    """
    open_inner = open_outer + 1
    outer_close = matches.get(open_outer)
    inner_close = matches.get(open_inner)
    if outer_close is None or inner_close is None or outer_close != inner_close + 1:
        return None
    return outer_close + 1


def _shell_words(text: str) -> list[str]:
    """Split ``text`` into shell-like words, keeping quotes and escapes as written.

    Quoted spans stay inside their word, so a quoted ``"<<EOF"`` is one word that
    cannot be mistaken for a heredoc marker. This tokenizer only needs word
    boundaries; interpreting the words is the caller's job. It also serves
    ``COPY`` and ``ADD``, whose arguments are filenames rather than shell code.
    """
    words: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        if text[index] in " \t":
            index += 1
            continue
        start = index
        while index < length and text[index] not in " \t":
            character = text[index]
            if character in "'\"":
                index = _skip_quoted(text, index)
            elif character == "\\":
                index = min(index + 2, length)
            else:
                index += 1
        words.append(text[start:index])
    return words


def _skip_quoted(text: str, index: int, *, escape_single: bool = False) -> int:
    """Return the index just past the quoted span that starts at ``index``."""
    quote = text[index]
    allows_escapes = quote == '"' or (quote == "'" and escape_single)
    index += 1
    while index < len(text) and text[index] != quote:
        index += 2 if allows_escapes and text[index] == "\\" else 1
    return min(index + 1, len(text))
