"""Allowlist validators for user-controlled fields that reach the Dockerfile.

Package names, user/stage names, tool versions, filesystem paths, env vars, and
image references are interpolated into shell-form ``RUN`` lines and Dockerfile
directives, so a spec built from untrusted input could otherwise inject commands
or directives at build time. Each field kind has a narrow allowlist; unsafe
input is rejected with a :class:`SpecValidationError` (a ``ValueError``) rather
than silently quoted.

Layers and specs call these validators from ``__post_init__``, so invalid state
is rejected at construction instead of at render time. Wrong container shapes
(as opposed to wrong field values) raise ``TypeError``.

A ``COPY`` source that names a real file is escaped by
:func:`escape_copy_literal` so Docker's glob parser reads it as a literal name.
"""

from __future__ import annotations

import csv
import os
import posixpath
import re
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final, cast
from urllib.parse import urlsplit

# Keep numeric user/group identifiers within the signed 32-bit range accepted
# consistently by the supported Dockerfile and user-management tooling.
MAX_UID_GID: Final[int] = 2_147_483_647

# The canonical-label key every target writes. ``_process`` derives its argv
# redaction prefixes from this constant so the literal never drifts.
SPEC_LABEL: Final[str] = "containerspec.image_spec"


class SpecValidationError(ValueError):
    """Invalid caller-supplied image spec, layer, target, or build option.

    Subclasses :class:`ValueError` so existing ``except ValueError`` handlers keep
    working, while callers that must distinguish a rejected argument from a
    host/runtime failure can catch this narrower type.
    """


# Defense-in-depth: rejects whitespace, quotes, and command-chaining shell
# metacharacters (;, |, &, $, backtick, parens, braces, *, ?). PEP 508 / npm
# semver characters ([], >=, <, >, !, ~, ,, ^, #) and a leading @ (npm scoped
# packages) stay allowed because install renderers pass each package as a
# literal exec-form argument, including as positional argv to an explicit shell.
_PKG_PATTERN = re.compile(r"@?[A-Za-z0-9][A-Za-z0-9._+:=@/\[\]<>!~,^#-]*")

# Exact SemVer 2.0.0 (https://semver.org) for pinning an npm-distributed package
# manager. Numeric core and prerelease identifiers may not carry leading zeros;
# build metadata may. The pin renders as ``npm install -g <name>@<version>``, so a
# dist-tag, range, partial version, or ``v``/``=`` prefix would silently float the
# build. ``re.ASCII`` keeps Unicode digits from matching the numeric alternatives.
_NPM_VERSION_PATTERN = re.compile(
    r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
    r"(?:-(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?",
    re.ASCII,
)

# The remaining fields render into shell-form RUN lines and COPY/WORKDIR/FROM/ENV
# directives, so they must never carry shell metacharacters, whitespace, or
# newlines (which would break out of a command or inject a new directive).
# fullmatch anchors implicitly and — unlike a trailing ``$`` — does not accept a
# trailing newline. Allowlists by field kind:
#   name     — user names: strict, no slash/glob.
#   version  — tool versions: also allow ``/`` and ``@`` (nvm ``lts/hydrogen``,
#              uv ``pypy@3.10``); glob ``*`` stays out (dangerous in shell RUN).
#   path     — COPY paths: also allow leading ``.``, ``..``, and glob syntax
#              (``COPY . /app``, ``.env``, ``src/*.py``, ``src/app?.py``) — COPY is not shell.
#   fs_path  — chown/workdir paths: NO glob/tilde, since those render into a
#              shell-form RUN (or a directive) where the shell would expand them.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
# BuildKit's ``parseBuildStageName`` grammar: a letter first, then letters,
# digits, ``.``, ``_``, or ``-``. Stage names are case-insensitive for identity
# but keep the caller's casing in the emitted Dockerfile.
_STAGE_NAME_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9._-]*", re.ASCII)
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@+-]*")
_PATH_FIRST_CHARS: Final[str] = r"[A-Za-z0-9._/~*?\[\]]"
_PATH_REST_CHARS: Final[str] = r"[A-Za-z0-9._/~*?+\[\]-]"
_PATH_PATTERN = re.compile(rf"{_PATH_FIRST_CHARS}{_PATH_REST_CHARS}*")
# An opt-in expandable COPY source: the literal ``COPY`` path alphabet plus
# strict ``$NAME`` / ``${NAME}`` build-time references. Every alternative
# consumes a fixed, mutually exclusive run of characters (a ``$`` can only
# start one of the two reference forms), so matching stays linear with no
# backtracking. Shell expansion modifiers, command substitution, a lone ``$``,
# and invalid identifiers are outside the grammar by construction.
_EXPANDABLE_PATH_VAR: Final[str] = r"\$[A-Za-z_]|\$\{[A-Za-z_][A-Za-z0-9_]*\}"
_EXPANDABLE_PATH_PATTERN = re.compile(
    rf"(?:{_PATH_FIRST_CHARS}|{_EXPANDABLE_PATH_VAR})"
    rf"(?:{_PATH_REST_CHARS}|{_EXPANDABLE_PATH_VAR})*",
    re.ASCII,
)
_FS_PATH_PATTERN = re.compile(r"[A-Za-z0-9._/][A-Za-z0-9._/+-]*")
# Env var names: allow a leading underscore (``_JAVA_OPTIONS``).
_ENV_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# OCI / Docker LABEL keys: ASCII alphanumeric start/end with ``.``, ``_``, ``/``,
# or ``-`` separators (covers reverse-DNS OCI keys and Kubernetes slashed keys).
_LABEL_KEY_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._/-]*[A-Za-z0-9])?", re.ASCII)
# Image references (FROM): registry/repo:tag, optionally followed by ``@<oci-digest>``.
# The digest suffix is validated separately by :func:`validate_oci_digest` so the
# OCI digest grammar has a single source of truth.
_IMAGE_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:-]*", re.ASCII)
# OCI image tag grammar from upstream ``distribution/reference``'s ``TagRegexp``:
# an alphanumeric or underscore first character followed by up to 127 alphanumerics,
# periods, underscores, or dashes. Tags render into a Buildx ``name=`` field, so the
# grammar doubles as the delimiter check for that CSV record.
_TAG_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}", re.ASCII)
# Untagged repository names follow upstream ``distribution/reference``'s
# ``NameRegexp``: an optional registry ``domain/`` prefix followed by lowercase
# ``pathComponent`` segments. The separator allows ``.``, a single ``_``, ``__``,
# or a run of ``-`` so ``team__app`` and ``team--app`` stay valid while
# ``team___app`` and ``team..app`` do not.
_REPO_PATH_COMPONENT = r"[a-z0-9]+(?:(?:[._]|__|[-]+)[a-z0-9]+)*"
_REPO_DOMAIN_COMPONENT = r"[a-zA-Z0-9](?:[a-zA-Z0-9-]*[a-zA-Z0-9])?"
_REPO_DOMAIN = rf"{_REPO_DOMAIN_COMPONENT}(?:\.{_REPO_DOMAIN_COMPONENT})*"
_REPO_IPV6_ADDRESS = r"\[[a-fA-F0-9:]+\]"
_REPO_HOST = rf"(?:{_REPO_DOMAIN}|{_REPO_IPV6_ADDRESS})"
_REPO_DOMAIN_AND_PORT = rf"{_REPO_HOST}(?::[0-9]+)?"
_REPO_NAME_PATTERN = re.compile(
    rf"(?:{_REPO_DOMAIN_AND_PORT}/)?{_REPO_PATH_COMPONENT}(?:/{_REPO_PATH_COMPONENT})*",
    re.ASCII,
)
# Upstream ``reference.NameTotalLengthMax``.
_REPO_NAME_MAX_LENGTH: Final[int] = 255
# OCI digest: ``<algorithm>:<encoded>``. Registered algorithms are additionally
# checked against their exact payload by :func:`validate_oci_digest`.
_OCI_DIGEST_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[a-z0-9]+(?:[+._-][a-z0-9]+)*:[A-Za-z0-9=_-]+", re.ASCII
)
# The OCI Image Spec (descriptor.md) fixes the payload of each registered digest
# algorithm to its lowercase hex digest length; extension algorithms are not listed.
_OCI_DIGEST_HEX_LENGTHS: Final[Mapping[str, int]] = {
    "sha256": 64,
    "sha512": 128,
    "blake3": 64,
}
_LOWERCASE_HEX_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-f0-9]+", re.ASCII)
# RFC 6838 Section 4.2 restricted-name grammar: ``<type>/<subtype>`` with at most
# 127 characters per side. Parameters, whitespace, non-ASCII characters, and extra
# separators are outside the grammar, so one linear ``fullmatch`` rejects every
# malformed shape without a separate reject-list scan. ``re.ASCII`` documents that
# the character classes are ASCII-only.
_MEDIA_TYPE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}/[A-Za-z0-9][A-Za-z0-9!#$&^_.+-]{0,126}",
    re.ASCII,
)
# User/group specs (USER / COPY --chown): user, uid, user:group, uid:gid.
_USER_SPEC_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(?::[A-Za-z0-9_][A-Za-z0-9._-]*)?")
# Go-style duration strings (HEALTHCHECK --interval/--timeout/--start-period/--start-interval).
_DURATION_PATTERN = re.compile(r"(?:\d+(?:ns|us|µs|ms|s|m|h))+", re.ASCII)
# Explicit uv toolchain pins: a released semver tag and an optional OCI manifest
# digest. Matched with ``fullmatch`` (never a trailing-``$``), so a trailing
# newline cannot smuggle a second Dockerfile line past the allowlist, and
# ``re.ASCII`` keeps Unicode digits out of ``[0-9]``.
_UV_VERSION_PATTERN = re.compile(
    r"[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?", re.ASCII
)
_UV_DIGEST_PATTERN = re.compile(r"(?:sha256:)?([0-9A-Fa-f]{64})", re.ASCII)
_LONE_SURROGATE_RE: Final[re.Pattern[str]] = re.compile(r"[\ud800-\udfff]")
# A BuildKit parser directive. Docker reads these from the leading comment block
# and trims Unicode whitespace around the directive token, so match with Unicode
# ``\s`` (no ``re.ASCII``) on both the raw input and the emitted comment line.
_PARSER_DIRECTIVE_RE: Final[re.Pattern[str]] = re.compile(
    r"^\s*#?\s*(?:syntax|escape|check)\s*=", re.IGNORECASE
)
# Linux signal names for STOPSIGNAL, mirroring moby/sys/signal's non-MIPS
# ``SignalMap``: 34 standard names plus the 31 real-time spellings. ``UNUSED``
# is intentionally absent; the historical ``CLD``, ``IOT``, ``IO``, and ``POLL``
# aliases are included. ``RTMIN+0``/``RTMIN+16`` are absent by construction.
_STANDARD_SIGNAL_NAMES: Final[tuple[str, ...]] = (
    "ABRT",
    "ALRM",
    "BUS",
    "CHLD",
    "CLD",
    "CONT",
    "FPE",
    "HUP",
    "ILL",
    "INT",
    "IO",
    "IOT",
    "KILL",
    "PIPE",
    "POLL",
    "PROF",
    "PWR",
    "QUIT",
    "SEGV",
    "STKFLT",
    "STOP",
    "SYS",
    "TERM",
    "TRAP",
    "TSTP",
    "TTIN",
    "TTOU",
    "URG",
    "USR1",
    "USR2",
    "VTALRM",
    "WINCH",
    "XCPU",
    "XFSZ",
)
_REALTIME_SIGNAL_NAMES: Final[tuple[str, ...]] = (
    "RTMIN",
    *(f"RTMIN+{offset}" for offset in range(1, 16)),
    *(f"RTMAX-{offset}" for offset in range(14, 0, -1)),
    "RTMAX",
)
_SIGNAL_NAMES: Final[frozenset[str]] = frozenset((*_STANDARD_SIGNAL_NAMES, *_REALTIME_SIGNAL_NAMES))
# Linux real-time signals are 32..64, so 64 is the highest number STOPSIGNAL may carry.
_MAX_SIGNAL_NUMBER: Final[int] = 64
# Canonical numeric spelling: no sign, no whitespace, no leading zeros (which
# would let ``09`` and ``9`` render differently for one signal).
_SIGNAL_NUMBER_PATTERN = re.compile(r"[1-9][0-9]*", re.ASCII)

# File modes (``COPY --chmod``, BuildKit ``mode=``): three or four octal digits,
# canonicalized to the four-digit form so ``755`` and ``0755`` are one value.
# ``fullmatch`` (never a trailing-``$``) and ``re.ASCII`` keep a trailing newline
# and non-ASCII digit lookalikes out of the directive.
_OCTAL_MODE_PATTERN = re.compile(r"[0-7]{3,4}", re.ASCII)
# BuildKit mount identifiers. A cache id is path-shaped because BuildKit keys its
# persistent volume on it; a secret id names a caller-supplied ``--secret id=``
# and uses the same allowlist as a user name (``_NAME_PATTERN``).
_CACHE_MOUNT_ID_PATTERN = re.compile(r"[A-Za-z0-9/][A-Za-z0-9._/-]*", re.ASCII)
# Buildx platform selector: lowercase ``os/arch`` with an optional variant, matching
# the OCI image-index platform shape. Builders stay authoritative on whether a
# platform exists; this only rejects values that cannot be one.
_PLATFORM_PATTERN = re.compile(
    r"[a-z](?:[a-z0-9_-]*[a-z0-9])?/"
    r"[a-z0-9](?:[a-z0-9_-]*[a-z0-9])?"
    r"(?:/[a-z0-9](?:[a-z0-9_.-]*[a-z0-9])?)?",
    re.ASCII,
)
# Buildx CSV flags (external caches, attestations, output) carry one record of
# ``key=value`` options. Only the structural grammar is enforced here: provider
# semantics, required options, and reachability belong to BuildKit.
_BUILDX_CSV_KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*", re.ASCII)
_CACHE_SPEC_TYPE_PATTERN = re.compile(r"[a-z][a-z0-9_-]*", re.ASCII)
# Attestation attributes Buildx would reinterpret instead of passing through: a
# supplied ``type=`` overwrites the attestation kind it canonicalizes, and
# ``disabled=true`` would make a provenance that looks enabled behave as absent.
_REJECTED_ATTESTATION_ATTRIBUTES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "type": "Buildx would overwrite the attestation kind",
        "disabled": "disable an attestation with the Python value False instead",
    }
)

# PEP 508 / PEP 735 dependency names: a project name, dependency group, or extra
# is looked up in ``pyproject.toml`` and ``uv.lock``, so the ASCII name grammar
# keeps a value from reaching that lookup as whitespace, shell syntax, or an
# empty selector.
_PYTHON_NAME_PATTERN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?", re.ASCII)

# Package operands and Python install values both reach ``RUN`` instructions,
# image history, and the canonical spec label verbatim, so a URL that embeds
# userinfo credentials is rejected before it can be baked into a layer or label.
# A URL starts at a scheme on a token boundary; ``+`` is not a boundary, so
# ``bzr+sftp://`` is read whole rather than rescanned as ``sftp:``, while ``@``,
# ``=``, ``:``, and whitespace stay boundaries so prefixed and nested URLs
# (``pkg@https://...``, ``npm:foo@https://...``) are still found.
_URL_SCHEME_START_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9_./\\+\-])[A-Za-z][A-Za-z0-9+.\-]*:"
)
# The authority ends at the first path, query, or fragment delimiter, and
# userinfo can only appear before it. A candidate with no ``@``, ``[`` or ``]``
# before that delimiter carries no credentials and cannot make ``urlsplit``
# raise, so pure-ASCII tokens are skipped instead of re-parsing every suffix.
_URL_AUTHORITY_DELIM_RE: Final[re.Pattern[str]] = re.compile(r"[/\\?#]")
_URL_NETLOC_TRIGGER_RE: Final[re.Pattern[str]] = re.compile(r"[@\[\]]")
_SSH_URL_SCHEMES: Final[frozenset[str]] = frozenset(
    {"ssh", "git+ssh", "hg+ssh", "svn+ssh", "bzr+ssh", "bzr+sftp"}
)
_HTTP_URL_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})
_PYTHON_INDEX_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https", "file"})
# ``--find-links`` treats a value as a URL only when it carries a URI scheme.
_URI_SCHEME_PREFIX_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")
_CREDENTIALS_HINT: Final[str] = (
    "Pass credentials at build time with run_commands(..., mounts=[SecretMount(...)])"
)


def _is_http_url_scheme(scheme: str) -> bool:
    """Whether ``scheme`` is HTTP(S), including VCS compounds such as ``git+https``."""
    return scheme.rsplit("+", 1)[-1] in _HTTP_URL_SCHEMES


def _reject_url_credentials(url: str, *, field: str) -> None:
    """Reject credentials embedded in a URL found inside a validated value.

    A passwordless SSH username (``git+ssh://git@host/repo``) is allowed because
    it selects the remote account, not a secret; every other userinfo form is
    rejected, and the message never echoes the URL.
    """
    try:
        parsed = urlsplit(url.replace("\\", "/"))
        scheme = parsed.scheme.lower()
        if not parsed.netloc and (scheme in _SSH_URL_SCHEMES or _is_http_url_scheme(scheme)):
            # HTTP and SSH URLs are also written without ``//``
            # (``https:user:pass@host``) or with backslashes, so read the
            # remainder as an authority to catch userinfo those forms would
            # otherwise hide. The value itself still renders unchanged.
            parsed = urlsplit(f"{parsed.scheme}://{parsed.path.lstrip('/')}")
    except ValueError:
        raise SpecValidationError(
            f"Invalid {field}: a URL in this value could not be parsed"
        ) from None
    if parsed.scheme.lower() in _SSH_URL_SCHEMES:
        if parsed.password is not None:
            raise SpecValidationError(
                f"Invalid {field}: an SSH URL may not embed a password. {_CREDENTIALS_HINT}"
            )
        return
    if "@" in parsed.netloc or parsed.username is not None or parsed.password is not None:
        raise SpecValidationError(
            f"Invalid {field}: a URL may not embed credentials. {_CREDENTIALS_HINT}"
        )


def _reject_embedded_url_credentials(value: str, *, field: str) -> None:
    """Reject every URL inside ``value`` that embeds userinfo credentials.

    Values may prefix or nest a URL (``pkg @ https://...``, ``npm:foo@https://...``),
    so each whitespace-separated token is scanned for scheme starts. Pure-ASCII
    tokens with no userinfo trigger are skipped and every inspected candidate is
    cut at its authority delimiter, so the scan stays linear; non-ASCII tokens
    stay fail-closed through ``urlsplit`` so NFKC normalisation errors surface.
    """
    for token in value.split():
        ascii_token = token.isascii()
        if ascii_token and not _URL_NETLOC_TRIGGER_RE.search(token):
            continue
        delim_pos = 0
        trigger_pos = 0
        inspected_thru = 0
        token_len = len(token)
        for match in _URL_SCHEME_START_RE.finditer(token):
            end = match.end()
            scheme = match.group(0)[:-1].lower()
            has_authority = end + 1 < token_len and token[end] in "/\\" and token[end + 1] in "/\\"
            if (
                not has_authority
                and scheme not in _SSH_URL_SCHEMES
                and not _is_http_url_scheme(scheme)
            ):
                continue
            authority_start = end
            while authority_start < token_len and token[authority_start] in "/\\":
                authority_start += 1
            if delim_pos < authority_start:
                delim_match = _URL_AUTHORITY_DELIM_RE.search(token, authority_start)
                delim_pos = delim_match.start() if delim_match else token_len
            if trigger_pos < authority_start:
                trigger_match = _URL_NETLOC_TRIGGER_RE.search(token, authority_start)
                trigger_pos = trigger_match.start() if trigger_match else token_len
            # Skip a pure-ASCII candidate whose authority has no ``@``, ``[`` or
            # ``]``: it cannot carry credentials and cannot make ``urlsplit``
            # raise. Non-ASCII always parses so NFKC errors still surface. Once
            # a slice up to ``delim_pos`` (either a delimiter or ``token_len``
            # when none follows) has been inspected, skip later starts that stop
            # at the same ``delim_pos`` so repeated nested schemes stay linear;
            # a new delimiter advances ``delim_pos`` past ``inspected_thru``.
            if (not ascii_token or trigger_pos < delim_pos) and delim_pos > inspected_thru:
                _reject_url_credentials(token[match.start() : delim_pos], field=field)
                inspected_thru = delim_pos


def neutralize_lone_surrogates(text: str) -> str:
    """Replace each lone surrogate with U+FFFD for consistent UTF-8 boundaries."""
    if text.isascii():
        return text
    return _LONE_SURROGATE_RE.sub("\ufffd", text)


def _has_forbidden_control_character(value: str) -> bool:
    """Whether ``value`` carries a C0/C1 control or a Unicode line separator.

    Every one of these characters would corrupt or split a single Dockerfile
    directive when interpolated, so validators reject them uniformly.
    """
    return any(
        ord(character) < 0x20 or 0x7F <= ord(character) <= 0x9F or character in ("\u2028", "\u2029")
        for character in value
    )


def validate_package(name: object) -> str:
    """Validate one package operand at the trust boundary.

    Packages render verbatim into ``RUN`` instructions and into the canonical
    spec label, so only the ASCII package grammar is accepted, and a URL that
    embeds credentials is rejected outright (a passwordless SSH username names
    the remote account and stays allowed). Error messages never echo the
    rejected operand because it may itself carry a secret.
    """
    if not isinstance(name, str):
        raise SpecValidationError(f"package name must be a str, got {type(name).__name__}")
    if not name:
        raise SpecValidationError("Package name cannot be empty")
    _reject_embedded_url_credentials(name, field="package name")
    if not _PKG_PATTERN.fullmatch(name):
        raise SpecValidationError(f"Invalid package name: must match {_PKG_PATTERN.pattern}")
    return name


def validate_npm_version(value: object, *, field: str = "version") -> str:
    """Validate an exact SemVer 2.0.0 pin for a globally installed JS package manager.

    The pin renders into an exec-form ``npm install -g <name>@<version>`` argument,
    so npm stays the authority on what the version resolves to. Only an exact
    ``X.Y.Z`` release with optional prerelease and build metadata is allowed: a
    dist-tag (``latest``), a range (``^9.12.0``), a partial version (``9.12``), or a
    ``v``/``=`` prefix would float the build away from the pin the caller asked for.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not _NPM_VERSION_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be an exact SemVer 2.0.0 version such as "
            "'9.12.0' — dist-tags, ranges, partial versions, and 'v'/'=' prefixes are "
            "not allowed"
        )
    return value


def _validate_python_install_value(value: object, *, field: str) -> str:
    """Require a non-blank, single-line string and never echo the value.

    These values may carry registry tokens, so error messages name the field and
    the rule only.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise SpecValidationError(f"{field} cannot be empty or whitespace-only")
    if stripped != value:
        raise SpecValidationError(f"Invalid {field}: leading or trailing whitespace is not allowed")
    if _has_forbidden_control_character(value):
        raise SpecValidationError(
            f"Invalid {field}: control characters and Unicode line separators are not allowed"
        )
    if _LONE_SURROGATE_RE.search(value):
        raise SpecValidationError(f"Invalid {field}: lone surrogates are not allowed")
    return value


def validate_python_requirement(value: object, *, field: str = "package") -> str:
    """Validate one ``pip`` / ``uv pip`` requirement at the trust boundary.

    pip and uv stay the semantic PEP 508 parser; this rejects the shapes argv
    cannot contain safely: a leading ``-`` (read as a flag), control characters
    or Unicode line separators (which would corrupt the emitted Dockerfile), and
    credentials baked directly into a requirement URL. PEP 508 markers, local
    wheel and directory specs, URL fragments, and VCS ``@ref`` suffixes pass
    through verbatim.
    """
    requirement = _validate_python_install_value(value, field=field)
    if requirement.startswith("-"):
        raise SpecValidationError(
            f"Invalid {field}: a requirement cannot start with '-' "
            "because pip and uv would read it as a flag"
        )
    _reject_embedded_url_credentials(requirement, field=field)
    return requirement


def _validate_python_index_url_text(value: str, *, field: str) -> str:
    """Validate an already shape-checked index URL string."""
    try:
        parsed = urlsplit(value)
        hostname = parsed.hostname
        # ``port`` raises ``ValueError`` on a malformed port; read it eagerly.
        _ = parsed.port
    except ValueError:
        raise SpecValidationError(f"Invalid {field}: the value is not a valid URL") from None
    scheme = parsed.scheme.lower()
    if scheme not in _PYTHON_INDEX_SCHEMES:
        raise SpecValidationError(
            f"Invalid {field}: must be an absolute http, https, or file URL "
            "(bare paths and other schemes are not index URLs)"
        )
    # Raw delimiters matter too: urlsplit represents trailing ``?``/``#`` as
    # empty components, which are still forbidden by the index URL contract.
    if parsed.query or parsed.fragment or "?" in value or "#" in value:
        raise SpecValidationError(
            f"Invalid {field}: query strings and fragments are not allowed because "
            f"presigned tokens and SAS keys would be baked into the image. "
            f"{_CREDENTIALS_HINT}"
        )
    _reject_url_credentials(value, field=field)
    if scheme == "file":
        if parsed.netloc.lower() not in ("", "localhost"):
            raise SpecValidationError(
                f"Invalid {field}: a file URL may only name an empty or 'localhost' host"
            )
        if len(parsed.path) <= 1 or not parsed.path.startswith("/"):
            raise SpecValidationError(
                f"Invalid {field}: a file URL needs an absolute path such as "
                "'file:///opt/pypi/simple'"
            )
    elif hostname is None:
        raise SpecValidationError(f"Invalid {field}: the URL must include a host")
    elif any(character.isspace() for character in hostname):
        raise SpecValidationError(f"Invalid {field}: the URL must include a valid host")
    return value


def validate_python_index_url(value: object, *, field: str) -> str:
    """Validate an ``--index-url`` / ``--extra-index-url`` value at the boundary.

    Only absolute ``http``, ``https``, and ``file`` URLs are accepted, matching
    the transports pip and uv fetch indexes over. Credentials and query/fragment
    payloads are rejected so tokens never land in a Dockerfile, OCI label, or
    build sidecar.
    """
    index_url = _validate_python_install_value(value, field=field)
    return _validate_python_index_url_text(index_url, field=field)


def validate_python_find_links(value: object, *, field: str) -> str:
    """Validate one ``--find-links`` value at the boundary.

    pip and uv read a ``--find-links`` value as a URL when it carries a URI
    scheme and otherwise as a container-local path (absolute or relative, with
    internal spaces allowed). Scheme-prefixed values are delegated to
    :func:`validate_python_index_url`, so ``ftp:``, ``ssh:``, and VCS entries
    fail cleanly instead of being read as paths.
    """
    find_links = _validate_python_install_value(value, field=field)
    if find_links.startswith("-"):
        raise SpecValidationError(
            f"Invalid {field}: a find-links value cannot start with '-' "
            "because pip and uv would read it as a flag"
        )
    if _URI_SCHEME_PREFIX_RE.match(find_links):
        return _validate_python_index_url_text(find_links, field=field)
    return find_links


def validate_python_name(value: object, *, field: str = "python name") -> str:
    """Validate a PEP 508/735 dependency name (project, group, or extra).

    The name is matched against the ASCII grammar shared by distribution names,
    dependency groups, and extras, so a value that cannot name a lockfile entry
    fails at construction instead of surfacing as an opaque uv error mid-build.
    """
    return _validate(value, field=field, pattern=_PYTHON_NAME_PATTERN)


def validate_python_names(value: object, *, field: str) -> tuple[str, ...]:
    """Validate dependency group, extra, or workspace package names into a canonical tuple.

    ``uv sync`` treats groups, extras, and workspace package selections as sets,
    so duplicate and reordered inputs must reach one deterministic argv and one
    content hash. Caller spellings stay exact rather than PEP 503-normalized,
    matching the group and extra canonicalisation contract. Workspace package
    spellings therefore remain hash-significant even when uv resolves them to
    the same member. A bare ``str`` is a one-name list; binary and non-sequence
    containers are container-shape errors, matching the other list-shaped options.
    """
    if value is None:
        return ()
    if isinstance(value, str):
        names: tuple[object, ...] = (value,)
    else:
        names = validate_sequence(value, requirement=f"{field} must be a str or a sequence of str")
    return tuple(sorted({validate_python_name(name, field=field) for name in names}))


def validate_str(value: object, *, field: str) -> str:
    """Require a ``str`` value without constraining its content."""
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    return value


def validate_sequence(value: object, *, requirement: str) -> tuple[object, ...]:
    """Require a ``Sequence`` that is not text or binary, materialized once into a tuple.

    Every public option that takes a list of values shares this container-shape
    check, so ``"a"``, ``b"a"``, ``bytearray(b"a")``, ``memoryview(b"a")``, a
    set, a mapping, and a one-shot generator are all rejected with ``TypeError``
    instead of being iterated into per-character or per-element errors. A caller
    that intentionally accepts one text value handles it before calling here.

    ``requirement`` names the accepting caller and its shape, for example
    ``"entrypoint() expects a sequence of command arguments"``, so the message
    stays specific to the boundary. Returns a tuple so a caller's own list cannot
    mutate the value afterwards; element values are the caller's to validate.
    """
    # Captured before narrowing: pyright cannot name a narrowed ``memoryview[Unknown]``.
    value_type = type(value)
    if isinstance(value, (str, bytes, bytearray, memoryview)):
        raise TypeError(f"{requirement}, not a bare {value_type.__name__}")
    if not isinstance(value, Sequence):
        raise TypeError(f"{requirement}, got {value_type.__name__}")
    return tuple(cast(Sequence[object], value))


def validate_tuple(value: object, *, field: str) -> None:
    """Reject a non-``tuple`` container shape at the construction boundary."""
    if not isinstance(value, tuple):
        raise TypeError(f"{field} must be a tuple, got {type(value).__name__}")


def _validate(value: object, *, field: str, pattern: re.Pattern[str]) -> str:
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    if not value:
        raise SpecValidationError(f"{field} cannot be empty")
    if not pattern.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must match {pattern.pattern} "
            f"— shell metacharacters, whitespace, and newlines are not allowed"
        )
    return value


def validate_name(value: str, *, field: str) -> str:
    """Validate a user name against shell/directive injection."""
    return _validate(value, field=field, pattern=_NAME_PATTERN)


def validate_stage_name(value: object, *, field: str = "stage name") -> str:
    """Validate a stage name against BuildKit's ``parseBuildStageName`` grammar.

    A stage name reaches ``FROM ... AS`` and ``COPY --from``, so it must not
    carry shell/directive metacharacters. Caller casing is preserved for
    rendering; stage identity comparisons are case-insensitive.
    """
    return _validate(value, field=field, pattern=_STAGE_NAME_PATTERN)


def validate_version(value: str, *, field: str) -> str:
    """Validate a tool version selector against shell/directive injection."""
    return _validate(value, field=field, pattern=_VERSION_PATTERN)


def validate_path(value: object, *, field: str) -> str:
    """Validate a COPY path (globbing allowed) against shell/directive injection."""
    return _validate(value, field=field, pattern=_PATH_PATTERN)


def validate_expandable_path(value: object, *, field: str) -> str:
    """Validate an opt-in expandable COPY source against shell/directive injection.

    Accepts the literal :func:`validate_path` alphabet plus strict ``$NAME`` and
    ``${NAME}`` references to build-time variables. Anything else a shell could
    interpret is rejected: expansion modifiers such as ``${APP:-x}``, command
    substitution, a lone ``$``, invalid identifiers, quotes, backslashes,
    whitespace, newlines, and separators. The pattern is a single bounded
    alternation, so validation is linear in the length of the value.
    """
    return _validate(value, field=field, pattern=_EXPANDABLE_PATH_PATTERN)


def validate_context_dir(value: object, *, field: str = "context_dir") -> str | None:
    """Normalize an explicit COPY context root without touching the filesystem.

    Accepts ``None`` or any ``str``/``os.PathLike[str]`` and returns an absolute
    path, so a caller never has to change the process working directory instead.
    Existence, directory-ness, and symlink containment are I/O-time properties
    checked when a source is actually read. ``bytes`` paths are rejected because
    a copy source reaches a Dockerfile as text and would need an implicit decode.
    """
    if value is None:
        return None
    if not isinstance(value, str | os.PathLike):
        raise TypeError(
            f"{field} must be a str, os.PathLike[str], or None, got {type(value).__name__}"
        )
    raw: str | bytes = os.fspath(value)
    if isinstance(raw, bytes):
        raise TypeError(f"{field} must be a str or os.PathLike[str], not bytes")
    if "\x00" in raw:
        raise SpecValidationError(f"Invalid {field}: NUL characters are not allowed")
    if not raw.strip():
        raise SpecValidationError(f"Invalid {field}: cannot be empty or whitespace-only")
    return os.path.abspath(raw)


def validate_context_copy_src(
    value: str, *, field: str = "copy src", context_label: str = "copy()"
) -> None:
    """Reject a source that would resolve outside an explicit ``context_dir``.

    With a context root every source is a path inside it, so an absolute path or
    a lexical ``..`` segment would read host files the caller did not opt into.
    ``..`` is matched as a whole segment, so a name like ``src/..data`` stays valid.
    """
    if value.startswith("/"):
        raise SpecValidationError(
            f"Invalid {field}: {value!r} must be relative to {context_label} context_dir"
        )
    if ".." in value.split("/"):
        raise SpecValidationError(
            f"Invalid {field}: {value!r} must not contain a '..' segment "
            f"when {context_label} context_dir is set"
        )


def validate_parents_copy_src(value: str, *, field: str = "copy src") -> None:
    """Reject a ``COPY --parents`` source whose relative parents cannot be preserved.

    ``--parents`` places a source under ``dest`` followed by its own relative
    directory chain, so the source must name something below the build-context
    root under one unambiguous spelling. An absolute path has no
    context-relative parents, ``..`` would climb out of the context, and an
    internal ``.`` segment is a BuildKit pivot whose meaning the canonical hash
    and staged layout do not model. The context root itself has no parents to
    preserve, and BuildKit 1.20 rejects ``COPY --parents .`` outright. A leading
    ``./`` is only the conventional relative spelling and stays valid.
    """
    if value.startswith("/"):
        raise SpecValidationError(
            f"Invalid {field}: {value!r} must be relative for copy parents=True; "
            "pass context_dir= and a source relative to it"
        )
    segments = value.split("/")
    # Only leading ``.`` segments are the relative spelling; any later one is a
    # pivot. Empty segments are repeated separators, which normalize away.
    first = 0
    while first < len(segments) and segments[first] == ".":
        first += 1
    preserved = segments[first:]
    if not any(preserved):
        raise SpecValidationError(
            f"Invalid {field}: {value!r} is the context root and has no parent directories "
            "to preserve; omit parents=True to copy the root's contents"
        )
    if ".." in segments:
        raise SpecValidationError(
            f"Invalid {field}: {value!r} must not contain a '..' segment for copy parents=True"
        )
    if "." in preserved:
        raise SpecValidationError(
            f"Invalid {field}: {value!r} must not contain a '.' segment after its leading "
            "relative spelling for copy parents=True; pass context_dir= and a literal "
            "relative source"
        )


def validate_copy_dest(
    value: object, *, field: str, source_count: int, parents: bool = False
) -> None:
    """Validate a COPY destination, requiring a directory form where COPY needs one.

    ``COPY a b /dest`` treats ``/dest`` as a single file name, so classic
    ``docker build`` rejects a multi-source copy whose destination is not a
    directory. ``COPY --parents`` appends every source's relative parent
    directories to the destination, so even a single source needs a directory
    destination; without one, ``/app/pyproject.toml`` would silently become a
    directory holding ``packages/a/pyproject.toml``. A trailing slash is the
    only spelling that is unambiguously a directory (``.`` is not enough), and
    callers targeting the WORKDIR write ``./``.
    """
    validated = validate_path(value, field=field)
    if validated.endswith("/"):
        return
    if source_count > 1:
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. A COPY with {source_count} sources requires "
            f"a directory destination ending in '/' — write {validated + '/'!r}"
        )
    if parents:
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. A COPY with parents=True requires "
            f"a directory destination ending in '/'; write {validated + '/'!r}"
        )


# Docker evaluates COPY sources as Go glob patterns, and BuildKit resolves a
# literal ``*`` or ``?`` only from the backslash-escaped character-class form:
# ``[*]``/``[?]`` match on the classic builder but make BuildKit look for a path
# that does not exist. Dockerfile parsing consumes one backslash, so the emitted
# token doubles it (``[\\*]``), which both builders read as a literal
# character-class member. ``[[]`` needs no backslash and is unambiguous on both.
_COPY_LITERAL_ESCAPES = str.maketrans({"[": "[[]", "*": "[\\\\*]", "?": "[\\\\?]"})


def escape_copy_literal(path: str) -> str:
    """Escape glob metacharacters so Docker reads ``path`` as a literal COPY source.

    ``COPY artifact[1].whl /app/`` makes Docker copy whatever that pattern
    matches — ``artifact1.whl`` included — instead of the file actually named
    ``artifact[1].whl``. The pattern spellings of a literal ``[``, ``*``, and ``?``
    are ``[[]``, ``[\\*]``, and ``[\\?]``; the doubled backslash survives Dockerfile
    parsing and is understood by BuildKit and the classic builder alike.
    """
    return path.translate(_COPY_LITERAL_ESCAPES)


def validate_fs_path(value: object, *, field: str) -> str:
    """Validate a chown/workdir path — no glob/tilde (renders into shell form)."""
    return _validate(value, field=field, pattern=_FS_PATH_PATTERN)


def validate_abs_fs_path(value: object, *, field: str) -> str:
    """Validate an absolute container filesystem path.

    Wraps :func:`validate_fs_path` and additionally requires a leading ``/`` so a
    relative path (which the target resolves against the build's working
    directory) is rejected at construction. Host existence is never checked:
    the path names a location inside the image, not on the build host.
    """
    validated = validate_fs_path(value, field=field)
    if not validated.startswith("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must be an absolute path starting with '/'"
        )
    return validated


def normalize_abs_path(path: str) -> str:
    """Normalize a POSIX path, collapsing POSIX-preserved leading ``//`` to ``/``."""
    norm = posixpath.normpath(path)
    return f"/{norm.lstrip('/')}" if norm.startswith("//") else norm


def validate_octal_mode(value: object, *, field: str = "mode") -> str:
    """Validate a file mode and canonicalize it to four octal digits.

    Accepts the three- and four-digit spellings Docker accepts (``755``,
    ``0755``) and returns the four-digit form, so equal modes always render and
    hash identically. One- and two-digit values (``75``) are rejected as
    truncation typos, as are symbolic modes (``u+x``), signs, whitespace,
    ``8``/``9``, and non-ASCII digits.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not _OCTAL_MODE_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be three or four octal digits ([0-7]), "
            "for example '755' or '0755'"
        )
    return f"{int(value, 8):04o}"


def validate_mount_target(value: object, *, field: str = "mount target") -> str:
    """Validate a BuildKit mount target: an absolute container path.

    Redundant ``/`` and ``.`` segments are normalized away so equal targets
    render and hash identically. Parent ``..`` segments (which BuildKit would
    fold, hiding where the cache actually lands) and the filesystem root are
    rejected at construction.
    """
    validated = validate_abs_fs_path(value, field=field)
    if ".." in validated.split("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must not contain a '..' segment"
        )
    normalized = normalize_abs_path(validated)
    if normalized == "/":
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must name a directory below '/'"
        )
    return normalized


def validate_container_file_path(value: object, *, field: str) -> str:
    """Validate a file path inside the container image and normalize it.

    The value names one file the build reads, which a renderer passes to an
    exec-form command as a literal argument. Redundant separators and ``.``
    segments are normalized away so equivalent spellings render and hash
    identically, while a trailing separator, a ``..`` segment, a trailing ``.``
    segment, and a path that normalizes to the filesystem root or the current
    directory are rejected: each would name something other than one file.
    Host existence is never checked.
    """
    validated = validate_fs_path(value, field=field)
    if validated.endswith("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must name a file, not a directory ending in '/'"
        )
    segments = validated.split("/")
    if ".." in segments:
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must not contain a '..' segment"
        )
    if segments[-1] == ".":
        raise SpecValidationError(f"Invalid {field}: {validated!r}. Must name a file, not '.'")
    normalized = (
        normalize_abs_path(validated)
        if validated.startswith("/")
        else posixpath.normpath(validated)
    )
    if normalized in (".", "/"):
        raise SpecValidationError(f"Invalid {field}: {validated!r}. Must name a file")
    return normalized


def validate_bind_mount_target(value: object, *, field: str = "bind mount target") -> str:
    """Validate a bind mount target: an absolute or relative literal container path.

    Unlike a cache or secret mount, a bind target may be relative because the
    builder resolves it against the stage's active ``WORKDIR``. ``.`` and a plain
    file name are therefore valid, while ``..`` segments and the filesystem root
    are rejected: folding them would hide where the mount actually lands.
    """
    return _normalize_bind_path(value, field=field, allow_root=False)


def validate_bind_mount_source(value: object, *, field: str = "bind mount source") -> str:
    """Validate and normalize a bind mount source path.

    The caller decides what the normalized path means. A host source names a path
    on the build host, while a stage or image source names a path inside that
    image, so both relative and absolute spellings are accepted here. ``..``
    segments are rejected before normalization so a path can never fold into a
    different location, and a missing leading slash is preserved for the caller
    to canonicalize.
    """
    return _normalize_bind_path(value, field=field, allow_root=True)


def _normalize_bind_path(value: object, *, field: str, allow_root: bool) -> str:
    """Validate bind mount path characters, reject ``..``, then normalize."""
    validated = validate_fs_path(value, field=field)
    if ".." in validated.split("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must not contain a '..' segment"
        )
    normalized = (
        normalize_abs_path(validated)
        if validated.startswith("/")
        else posixpath.normpath(validated)
    )
    if normalized == "/" and not allow_root:
        raise SpecValidationError(f"Invalid {field}: {validated!r}. Must name a path below '/'")
    return normalized


def validate_cache_mount_id(value: object, *, field: str = "cache mount id") -> str:
    """Validate a BuildKit cache id, which never leaves the build.

    A cache id is emitted verbatim as ``id=<id>`` and is never path-normalized:
    BuildKit keys the persistent volume on the exact string, so ``a/b`` and
    ``a//b`` are distinct caches. A value that is only slashes, ends with ``/``,
    or contains a ``..`` segment is rejected as ambiguous.
    """
    validated = _validate(value, field=field, pattern=_CACHE_MOUNT_ID_PATTERN)
    if not validated.strip("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must contain a name, not only '/'"
        )
    if validated.endswith("/"):
        raise SpecValidationError(f"Invalid {field}: {validated!r}. Must not end with '/'")
    if ".." in validated.split("/"):
        raise SpecValidationError(
            f"Invalid {field}: {validated!r}. Must not contain a '..' segment"
        )
    return validated


def validate_secret_mount_id(value: object, *, field: str = "secret mount id") -> str:
    """Validate a BuildKit secret id, which matches a caller's ``--secret id=<id>``."""
    return _validate(value, field=field, pattern=_NAME_PATTERN)


def validate_env_key(value: object, *, field: str) -> str:
    """Validate an environment variable name (leading underscore allowed)."""
    return _validate(value, field=field, pattern=_ENV_KEY_PATTERN)


def validate_label_key(value: object, *, field: str = "label key") -> str:
    """Validate an OCI / Docker LABEL key and reject the reserved ``containerspec`` namespace."""
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    validated = _validate(value, field=field, pattern=_LABEL_KEY_PATTERN)
    if validated.lower().startswith("containerspec"):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. The 'containerspec' label namespace is reserved"
        )
    return validated


def validate_label_mapping(value: object, *, allow_empty: bool = False) -> dict[str, str]:
    """Validate and deterministically sort a label mapping at the runtime boundary.

    ``allow_empty`` exists for runtime-only label sets such as target metadata,
    where an empty mapping means "no runtime labels" rather than a mistake. The
    ``label()`` layer keeps the default so an empty directive is still rejected.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"label() expects a mapping of str to str, got {type(value).__name__}")
    raw_mapping = cast(Mapping[object, object], value)
    if not raw_mapping:
        if allow_empty:
            return {}
        raise SpecValidationError("label requires at least one key-value pair")
    validated_items: list[tuple[str, str]] = []
    for k, v in raw_mapping.items():
        key = validate_label_key(k, field="label key")
        val = validate_directive_value(v, field=f"label value for {key!r}")
        validated_items.append((key, val))
    validated_items.sort(key=lambda item: item[0])
    return dict(validated_items)


def frozen_mapping(vars: Mapping[str, str]) -> Mapping[str, str]:
    """Return a read-only copy of ``vars`` so a frozen layer or target cannot be mutated."""
    return MappingProxyType(dict(vars))


def validate_env_mapping(value: object) -> dict[str, str]:
    """Validate and lone-surrogate-normalize an ``ENV`` mapping, preserving order."""
    if not isinstance(value, Mapping):
        raise TypeError(f"env vars must be a mapping of str to str, got {type(value).__name__}")
    raw_mapping = cast(Mapping[object, object], value)
    validated: dict[str, str] = {}
    for key, raw_value in raw_mapping.items():
        key_name = validate_env_key(key, field="env key")
        validated[key_name] = validate_directive_value(
            raw_value, field=f"env value for {key_name!r}"
        )
    return validated


def validate_build_args(value: object) -> dict[str, str] | None:
    """Validate and normalize caller-supplied ``--build-arg`` values.

    ``None`` and an empty mapping both mean "no build arguments". Values travel
    through argv or docker-py's ``buildargs`` mapping, never into a Dockerfile
    directive, so tabs, spaces, quotes, ``$``, trailing backslashes, and empty
    strings stay valid. Only NUL, CR, and LF are rejected, because Docker would
    truncate the value there. Error messages name the key but never echo the
    value: a build argument is a common place to put a credential even though it
    is not a secret channel.
    """
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"build_args must be a mapping of str to str, got {type(value).__name__}")
    raw_mapping = cast(Mapping[object, object], value)
    if not raw_mapping:
        return None
    validated: dict[str, str] = {}
    for key, raw_value in raw_mapping.items():
        key_name = validate_env_key(key, field="build arg name")
        if not isinstance(raw_value, str):
            raise SpecValidationError(
                f"build arg {key_name!r} value must be a str, got {type(raw_value).__name__}"
            )
        if any(character in raw_value for character in "\x00\r\n"):
            raise SpecValidationError(
                f"build arg {key_name!r} value contains NUL, CR, or LF, which Docker "
                "would truncate; pass a single-line value"
            )
        validated[key_name] = neutralize_lone_surrogates(raw_value)
    return dict(sorted(validated.items()))


def validate_repo_name(value: object, *, field: str = "repository name") -> str:
    """Validate an untagged repository name against upstream ``distribution/reference``.

    Accepts an optional registry ``domain/`` prefix (DNS hostname in any case,
    ``localhost``, IPv4, bracketed IPv6, optionally with ``:port``) followed by
    one or more lowercase path components. Tags, digests, uppercase path
    components, and names longer than 255 characters are rejected. A single-label
    uppercase prefix such as ``MyRegistry/app`` is a valid registry host and is
    therefore accepted, matching upstream's ambiguity-resolving parse.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not value:
        raise SpecValidationError(f"Invalid {field}: cannot be empty")
    if len(value) > _REPO_NAME_MAX_LENGTH:
        raise SpecValidationError(
            f"Invalid {field}: {value!r} is {len(value)} characters; "
            f"repository names are limited to {_REPO_NAME_MAX_LENGTH}"
        )
    if not _REPO_NAME_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be an untagged repository name with "
            "lowercase path components and an optional registry domain; tags and "
            "digests are not allowed"
        )
    return value


def validate_image_tag(value: object, *, field: str = "tag") -> str:
    """Validate one OCI image tag and preserve it verbatim.

    The grammar is upstream ``distribution/reference``'s ``TagRegexp``: an
    alphanumeric or underscore first character followed by at most 127
    alphanumerics, periods, underscores, or dashes. Registry hosts stay
    authoritative on whether a tag exists; this only rejects values that cannot
    be a tag.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not _TAG_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be an OCI tag of at most 128 "
            "alphanumerics, '.', '_', or '-', starting with an alphanumeric or '_'"
        )
    return value


def validate_image_tags(value: object, *, field: str = "extra_tags") -> tuple[str, ...]:
    """Validate a sequence of additional OCI image tags into a frozen tuple.

    The container shape matters as much as the entries: a bare string is a
    common way to pass one tag, but iterating it would silently accept
    per-character tags as the sequence type, so text, binary, and other
    non-sequence containers are rejected with ``TypeError``. Tags are validated
    individually and deduplicated case-sensitively in first-seen caller order,
    which keeps deterministic alias application and isolates the target from a
    caller mutating its own list afterwards.
    """
    entries = validate_sequence(value, requirement=f"{field} must be a sequence of image tags")
    return tuple(
        dict.fromkeys(validate_image_tag(element, field=f"{field} entry") for element in entries)
    )


def validate_tagged_image_ref(value: object, *, field: str = "image reference") -> str:
    """Validate a repository reference that names an explicit tag, never a digest.

    Buildx's ``--output type=image,name=`` field takes ``<repository>:<tag>``. A
    digest reference would bypass tag-based pull semantics and an untagged
    repository would leave Buildx to guess, so both are rejected here instead of
    failing later against a registry.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if "@" in value:
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be a tagged repository reference such as "
            "'registry.example.com/app:v1', not a digest reference"
        )
    name, separator, tag = value.rpartition(":")
    if not separator:
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must include an explicit ':tag' after the repository"
        )
    validate_repo_name(name, field=f"{field} repository")
    validate_image_tag(tag, field=f"{field} tag")
    return value


def validate_tagged_image_refs(value: object, *, field: str = "extra_tags") -> tuple[str, ...]:
    """Validate a sequence of ``<repository>:<tag>`` references into a frozen tuple.

    Each entry carries the same tagged-reference contract as
    :func:`validate_tagged_image_ref`, so a bare repository, a digest, or an
    invalid OCI tag fails here rather than reaching a builder or registry.

    The container shape is part of the contract: a lone string is a common way
    to pass one reference, but iterating it would split the value into
    per-character references, so text, binary, and other non-sequence containers
    are rejected with ``TypeError``. References are deduplicated
    case-sensitively in first-seen caller order and returned as a tuple, which
    keeps the builder's output record deterministic and isolates the caller's
    list from later mutation.
    """
    entries = validate_sequence(
        value, requirement=f"{field} must be a sequence of tagged image references"
    )
    return tuple(
        dict.fromkeys(
            validate_tagged_image_ref(element, field=f"{field} entry") for element in entries
        )
    )


def validate_artifact_path(value: object, *, field: str = "output path") -> str:
    """Validate a filesystem path that names a build artifact.

    Artifact paths are written by the file targets and appear in sidecar and
    publication diagnostics, so non-string or blank values, embedded NUL/CR/LF
    characters, and directory spellings such as filesystem roots, ``.``, ``..``,
    a trailing separator, and a trailing ``/.`` are rejected at construction
    instead of after staging.

    ``os.path.basename`` rather than ``Path(value).name`` because ``Path``
    normalizes both of those trailing forms away (``Path("out/f.ext/").name ==
    "f.ext"``), while sidecar lookup uses the path exactly as written and would
    otherwise read a different file than publication wrote.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not value.strip():
        raise SpecValidationError(f"{field} cannot be empty or whitespace-only: {value!r}")
    if any(character in value for character in "\x00\r\n"):
        raise SpecValidationError(f"Invalid {field}: {value!r}. NUL, CR, and LF are not allowed")
    if os.path.basename(value) in ("", ".", ".."):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must name an artifact file, not a directory"
        )
    return value


def validate_image_ref(value: object, *, field: str) -> str:
    """Validate a FROM image reference against directive injection.

    Any ``@<digest>`` suffix is delegated to :func:`validate_oci_digest`, so an
    image reference inherits the strict registered-algorithm payload checks.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    name, separator, digest = value.partition("@")
    _validate(name, field=field, pattern=_IMAGE_NAME_PATTERN)
    if separator:
        validate_oci_digest(digest, field=f"{field} digest")
    return value


def validate_platform(value: object) -> str:
    """Validate a Buildx/Buildah ``--platform`` selector and preserve it verbatim.

    The grammar is lowercase ``os/arch`` with an optional variant, which is the
    OCI image-index platform shape Buildx documents (``linux/arm/v7``,
    ``linux/arm64/v8``). Aliases are not normalized and no GOOS/GOARCH database
    is maintained: the builder decides whether a platform exists. A ``..``
    segment is rejected even though the variant grammar allows dots.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"platform must be a str, got {type(value).__name__}")
    if ".." in value or not _PLATFORM_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid platform: {value!r}. Must be lowercase OS/ARCH or OS/ARCH/VARIANT, "
            "such as 'linux/amd64' or 'linux/arm64/v8'"
        )
    return value


def validate_invocation_identity(
    *,
    build_args: object,
    platform: object,
    syntax: object,
) -> tuple[dict[str, str] | None, str | None, str | None]:
    """Validate and normalize the root build-invocation inputs.

    ``content_hash()``/``tag()`` and ``build()`` must agree byte-for-byte on
    these inputs for a precomputed tag to match a built one, so both go through
    this single validator: build arguments are sorted and surrogate-free,
    platform keeps its validated spelling, and a non-``None`` ``syntax`` is
    validated in both rendering modes while ``None`` (omit the directive) stays
    valid.
    """
    validated_build_args = validate_build_args(build_args)
    validated_platform = validate_platform(platform) if platform is not None else None
    validated_syntax = validate_image_ref(syntax, field="syntax") if syntax is not None else None
    return validated_build_args, validated_platform, validated_syntax


def resolve_stage(value: object, *, field: str, available: Mapping[str, str]) -> str:
    """Validate one stage name and canonicalize it against a known stage universe.

    ``available`` maps case-folded stage names to their declared spelling. An
    unknown name raises :class:`SpecValidationError` naming every stage the spec
    offers, or noting that it defines none. This is the shared resolution step
    behind ``target_stage``, ``no_cache_filter``, and an emitted Dockerfile's
    stage lookup, so every caller rejects and reports stage names the same way.
    """
    stage_name = validate_stage_name(value, field=field)
    declared = available.get(stage_name.lower())
    if declared is not None:
        return declared
    if not available:
        raise SpecValidationError(
            f"Unknown {field} {stage_name!r}; the image spec defines no named stages"
        )
    offered = ", ".join(sorted(available.values(), key=str.lower))
    raise SpecValidationError(f"Unknown {field} {stage_name!r}; available stages: {offered}")


def validate_target_stage(value: object, *, available: Mapping[str, str] | None) -> str | None:
    """Validate a ``--target`` stage name and canonicalize it to its declared spelling.

    ``available`` maps case-folded stage names to their declared spelling, so a
    caller may select a stage in any casing while the build emits the name the
    author declared. ``None`` means no stage is selected. A name outside
    BuildKit's stage grammar or absent from the spec raises
    :class:`SpecValidationError` naming the stages that are available. Passing
    ``available=None`` checks syntax only, which is what a direct target or
    backend call does when it has no ``ImageSpec`` to resolve a stage universe
    from; the argument is required so no caller silently skips stage existence.
    """
    if value is None:
        return None
    if available is None:
        return validate_stage_name(value, field="target_stage")
    return resolve_stage(value, field="target_stage", available=available)


def validate_no_cache_filter(
    value: object, *, available: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    """Validate ``--no-cache-filter`` stage names and deduplicate them.

    Returns a tuple in first-seen order with no sorting, so the emitted flags
    match the caller's order while a stage repeated in another casing appears
    once (BuildKit stage identity is case-insensitive). ``available`` maps
    case-folded stage names to their declared spelling; when supplied, each entry
    must name a selectable stage and is canonicalized. ``available=None`` checks
    syntax only, for direct target or backend calls that have no ``ImageSpec``.

    A wrong container shape (``None``, text or binary such as a bare
    ``str``/``bytes``/``bytearray``/``memoryview``, or any non-``Sequence``) raises
    :class:`TypeError`; invalid element types or syntax and unknown stages raise
    :class:`SpecValidationError`.
    """
    entries = validate_sequence(
        value, requirement="no_cache_filter must be a sequence of stage names"
    )
    validated: list[str] = []
    seen: set[str] = set()
    for element in entries:
        stage_name = (
            validate_stage_name(element, field="no_cache_filter stage")
            if available is None
            else resolve_stage(element, field="no_cache_filter stage", available=available)
        )
        key = stage_name.lower()
        if key in seen:
            continue
        seen.add(key)
        validated.append(stage_name)
    return tuple(validated)


def validate_build_cache_controls(
    *,
    target_stage: object,
    no_cache: object,
    no_cache_filter: object,
    available: Mapping[str, str] | None,
) -> tuple[str | None, bool, tuple[str, ...]]:
    """Validate the build invocation's stage selection and cache controls together.

    ``available`` is the spec's selectable-stage mapping (case-folded name to
    declared spelling), or ``None`` to check stage syntax only at a boundary that
    has no ``ImageSpec``. Returns the canonicalized ``(target_stage, no_cache,
    no_cache_filter)`` triple. ``no_cache=True`` combined with a non-empty
    ``no_cache_filter`` is rejected: buildx treats whole-build and per-stage cache
    bypass as mutually exclusive.
    """
    validated_target = validate_target_stage(target_stage, available=available)
    validated_no_cache = validate_bool(no_cache, field="no_cache")
    validated_filter = validate_no_cache_filter(no_cache_filter, available=available)
    if validated_no_cache and validated_filter:
        raise SpecValidationError(
            "no_cache=True cannot be combined with no_cache_filter; "
            "buildx rejects whole-build and per-stage cache bypass together"
        )
    return validated_target, validated_no_cache, validated_filter


def _validate_buildx_csv_value(value: str, *, field: str) -> None:
    """Reject shapes no single Buildx CSV option record can carry safely.

    Buildx parses these values as one CSV record, so a value that is blank, keeps
    outer whitespace, or carries control characters, Unicode line separators, or
    lone surrogates cannot round-trip through argv and logging. A leading ``-``
    would be read as an adjacent flag.
    """
    if not value.strip():
        raise SpecValidationError(f"{field} cannot be empty or whitespace-only")
    if value != value.strip():
        raise SpecValidationError(f"{field} cannot start or end with whitespace")
    if _has_forbidden_control_character(value):
        raise SpecValidationError(
            f"{field} cannot contain control characters or Unicode line separators"
        )
    if _LONE_SURROGATE_RE.search(value):
        raise SpecValidationError(f"{field} cannot contain lone surrogates")
    if value.startswith("-"):
        raise SpecValidationError(f"{field} cannot start with '-'")


def parse_buildx_csv_fields(value: str) -> tuple[tuple[str, str], ...] | None:
    """Parse one Buildx CSV option record into ``(key, value)`` pairs.

    Returns ``None`` when ``value`` is malformed CSV, spans more than one
    record, has no fields, or contains any field missing ``=`` or with an empty
    key. Shared by validation and redaction so every consumer agrees on CSV
    field boundaries.
    """
    try:
        records = list(csv.reader([value], strict=True))
    except csv.Error:
        return None
    if len(records) != 1 or not records[0]:
        return None
    fields: list[tuple[str, str]] = []
    for record in records[0]:
        key, separator, option_value = record.partition("=")
        if not separator or not key:
            return None
        fields.append((key, option_value))
    return tuple(fields)


def validate_buildx_cache_spec(value: object, *, field: str) -> str:
    """Validate one ``--cache-from`` / ``--cache-to`` entry and preserve it verbatim.

    Buildx accepts a shorthand registry reference or a single CSV record of
    ``key=value`` options. This checks the structure only: every field must carry
    an ASCII key, keys must be unique, and a ``type`` must be present and name a
    lowercase cache backend. Required provider options, direction rules, and
    reachability stay BuildKit's responsibility, so future cache backends pass.
    Raw entries are never echoed because cache options may carry credentials.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    _validate_buildx_csv_value(value, field=field)

    if "=" not in value:
        try:
            return validate_image_ref(value, field=field)
        except SpecValidationError:
            raise SpecValidationError(
                f"{field} is not a valid BuildKit cache shorthand image reference"
            ) from None

    fields = parse_buildx_csv_fields(value)
    if fields is None:
        raise SpecValidationError(
            f"{field} is not a valid BuildKit cache specification: expected one CSV record of "
            "key=value pairs"
        )

    seen_keys: set[str] = set()
    has_type = False
    for key, option_value in fields:
        if not _BUILDX_CSV_KEY_PATTERN.fullmatch(key):
            raise SpecValidationError(
                f"{field} is not a valid BuildKit cache specification: every field must be "
                "a key=value pair with an ASCII key"
            )
        normalized_key = key.lower()
        if normalized_key in seen_keys:
            raise SpecValidationError(
                f"{field} is not a valid BuildKit cache specification: duplicate key "
                f"{normalized_key!r}"
            )
        seen_keys.add(normalized_key)
        if normalized_key == "type":
            if not _CACHE_SPEC_TYPE_PATTERN.fullmatch(option_value):
                raise SpecValidationError(
                    f"{field} is not a valid BuildKit cache specification: 'type' must be "
                    "a non-empty lowercase cache backend name"
                )
            has_type = True
    if not has_type:
        raise SpecValidationError(
            f"{field} is not a valid BuildKit cache specification: 'type' is required"
        )
    return value


def validate_buildx_attestation(value: object, *, field: str) -> bool | str | None:
    """Validate a Buildx ``--provenance`` / ``--sbom`` value and preserve it verbatim.

    ``None`` omits the flag and an actual ``bool`` becomes a single-token
    ``=true`` / ``=false`` argument. A string is one strict CSV record of unique
    ASCII ``key=value`` attributes, matching how Buildx parses the flag. Bare
    ``"true"`` / ``"false"`` strings are rejected so a boolean toggle has one
    canonical type, and attributes Buildx would reinterpret are rejected: a
    supplied ``type=`` could overwrite the attestation kind and ``disabled=``
    could make an enabled attestation behave as absent.

    Attribute names are not allowlisted because Buildx forwards unknown
    attributes to the generated predicate; only the shared CSV structure is
    enforced. Raw string values are never echoed because attestation attributes
    may carry builder credentials.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        raise SpecValidationError(
            f"{field} must be a bool, a Buildx attestation CSV record, or None, "
            f"got {type(value).__name__}"
        )
    _validate_buildx_csv_value(value, field=field)
    if value.lower() in ("true", "false"):
        raise SpecValidationError(
            f"{field} must be a Python bool for a boolean toggle: pass True or False "
            "instead of a string"
        )

    fields = parse_buildx_csv_fields(value)
    if fields is None:
        raise SpecValidationError(
            f"{field} is not a valid Buildx attestation: expected one CSV record of "
            "key=value attributes"
        )

    seen: set[str] = set()
    for key, option_value in fields:
        if not _BUILDX_CSV_KEY_PATTERN.fullmatch(key):
            raise SpecValidationError(
                f"{field} is not a valid Buildx attestation: every attribute name must be "
                "an ASCII key starting with a letter or digit"
            )
        normalized_key = key.lower()
        rejected_reason = _REJECTED_ATTESTATION_ATTRIBUTES.get(normalized_key)
        if rejected_reason is not None:
            raise SpecValidationError(
                f"{field} cannot set the {normalized_key!r} attribute: {rejected_reason}"
            )
        if normalized_key in seen:
            raise SpecValidationError(
                f"{field} is not a valid Buildx attestation: duplicate attribute {normalized_key!r}"
            )
        seen.add(normalized_key)
        if not option_value:
            raise SpecValidationError(
                f"{field} is not a valid Buildx attestation: attribute {normalized_key!r} "
                "needs a non-empty value"
            )
    return value


def require_single_manifest_attestations(
    *,
    oci_mediatypes: bool | None,
    provenance: bool | str | None,
    sbom: bool | str | None,
) -> None:
    """Enforce that a single-manifest export cannot carry attestations.

    ``oci-mediatypes=false`` asks Buildx for one Docker v2 manifest, which has no
    place to attach provenance or SBOM attestations; Buildx fails late instead of
    dropping them. Requiring provenance to be explicitly disabled and SBOM to be
    absent or disabled keeps that combination unrepresentable and tells the
    caller exactly how to opt in to a single manifest.
    """
    if oci_mediatypes is not False:
        return
    if provenance is False and sbom in (None, False):
        return
    raise SpecValidationError(
        "oci_mediatypes=False requests a single Docker v2 manifest, which cannot carry "
        "attestations; construct BuildKitBackend(provenance=False, sbom=False) to "
        "publish a single manifest"
    )


def validate_oci_digest(value: object, *, field: str = "digest") -> str:
    """Validate an OCI digest string (``<algorithm>:<encoded>``).

    Registered algorithms (``sha256``, ``sha512``, ``blake3``) must carry exactly
    their lowercase hex payload, as the OCI Image Spec requires. Unregistered or
    extension algorithms keep the generic OCI grammar so newer algorithms still
    pass through.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not value or not _OCI_DIGEST_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must match OCI digest grammar "
            "(<algorithm>:<encoded>, e.g. 'sha256:...')"
        )
    algorithm, _, encoded = value.partition(":")
    expected_length = _OCI_DIGEST_HEX_LENGTHS.get(algorithm)
    if expected_length is not None and (
        len(encoded) != expected_length or _LOWERCASE_HEX_PATTERN.fullmatch(encoded) is None
    ):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Algorithm {algorithm!r} requires exactly "
            f"{expected_length} lowercase hex characters ([a-f0-9])"
        )
    return value


def validate_oci_media_type(value: object, *, field: str = "media_type") -> str:
    """Validate an OCI descriptor media type and preserve its spelling verbatim.

    Every OCI descriptor media type is an RFC 6838 Section 4.2 restricted name,
    ``<type>/<subtype>``. Media types are case-insensitive, so valid casing is kept
    rather than normalized and callers that match a closed set compare case-folded.
    A MIME parameter list, whitespace, control characters, or an absent or extra
    ``/`` cannot be carried by a media type, so each is rejected here instead of at
    the registry. Messages never echo the value, because descriptor metadata read
    from a builder is untrusted and may quote registry credentials.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    if not _MEDIA_TYPE_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: must be an ASCII '<type>/<subtype>' media type with no "
            "parameters, each side 1 to 127 characters"
        )
    return value


def _validate_numeric_uid_gid(part: str, *, field: str) -> None:
    """Reject a numeric uid/gid above ``MAX_UID_GID`` without int-parsing huge strings."""
    if not part.isdigit():
        return
    significant = part.lstrip("0")
    if len(significant) > len(str(MAX_UID_GID)) or int(significant or "0") > MAX_UID_GID:
        raise SpecValidationError(f"{field} must be <= {MAX_UID_GID}, got {part!r}")


def validate_user_spec(value: str, *, field: str) -> str:
    """Validate a USER / COPY --chown user[:group] or uid[:gid] specification."""
    validated = _validate(value, field=field, pattern=_USER_SPEC_PATTERN)
    user_part, _, group_part = validated.partition(":")
    _validate_numeric_uid_gid(user_part, field=f"{field} user" if group_part else field)
    if group_part:
        _validate_numeric_uid_gid(group_part, field=f"{field} group")
    return validated


def is_root_user_part(part: str) -> bool:
    """Whether a USER value or one of its parts names root.

    Recognizes ``root``, every all-zero numeric spelling (``0``, ``00``, ...),
    and grouped forms such as ``root:1000`` and ``0:1000``.
    """
    user_part = part.partition(":")[0]
    return user_part == "root" or (user_part.isdigit() and not user_part.strip("0"))


def validate_volume_path(value: object, *, field: str) -> str:
    """Validate a ``VOLUME`` path: a non-blank string (newlines are JSON-escaped)."""
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not value.strip():
        raise SpecValidationError(f"{field} cannot be empty or whitespace-only: {value!r}")
    return value


def validate_bool(value: object, *, field: str) -> bool:
    """Require an actual ``bool`` flag, rejecting ints and other truthy values."""
    if not isinstance(value, bool):
        raise SpecValidationError(f"{field} must be a bool, got {type(value).__name__}: {value!r}")
    return value


def validate_duration(value: str, *, field: str) -> str:
    """Validate a Docker Go-style duration string (e.g. ``10s``, ``500ms``, ``1m30s``)."""
    return _validate(value, field=field, pattern=_DURATION_PATTERN)


def validate_stopsignal(value: object) -> str:
    """Validate and canonicalize a ``STOPSIGNAL`` value.

    Integers in ``1..64`` and canonical ASCII numbers stay numbers; a Linux
    signal name is matched case-insensitively against the non-MIPS signal table
    and rendered with exactly one ``SIG`` prefix. Names and numbers are never
    cross-mapped: ``9`` renders ``9`` and ``KILL`` renders ``SIGKILL``, because
    the signal table is kernel-version dependent and only the caller knows which
    spelling the runtime process expects.
    """
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise SpecValidationError(
            f"stopsignal must be a signal name or number, got {type(value).__name__}"
        )
    if isinstance(value, int):
        if not 1 <= value <= _MAX_SIGNAL_NUMBER:
            raise SpecValidationError(
                f"Invalid stopsignal: integer must be between 1 and {_MAX_SIGNAL_NUMBER}"
            )
        return str(value)
    if not value.isascii():
        raise SpecValidationError(
            f"Invalid stopsignal: {value!r}. Must be an ASCII Linux signal name or a "
            f"number between 1 and {_MAX_SIGNAL_NUMBER}"
        )
    if _SIGNAL_NUMBER_PATTERN.fullmatch(value) is not None:
        # Canonical digit strings can be compared lexically, avoiding Python's
        # integer-string conversion limit on arbitrarily large invalid input.
        max_number = str(_MAX_SIGNAL_NUMBER)
        if len(value) > len(max_number) or (len(value) == len(max_number) and value > max_number):
            raise SpecValidationError(
                f"Invalid stopsignal: number must be between 1 and {_MAX_SIGNAL_NUMBER}"
            )
        return value
    name = value.upper()
    if name.startswith("SIG"):
        name = name[3:]
    if name in _SIGNAL_NAMES:
        return f"SIG{name}"
    raise SpecValidationError(
        f"Invalid stopsignal: {value!r}. Must be a Linux signal name such as 'SIGTERM', "
        f"'term', or a number between 1 and {_MAX_SIGNAL_NUMBER}"
    )


def validate_shell_commands(value: object) -> tuple[str, ...]:
    """Validate a ``SHELL`` argv at the construction boundary.

    ``SHELL`` renders as a JSON exec-form array, so element content is inert;
    the boundary still rejects the shapes that would corrupt the Dockerfile (an
    empty argv, non-``str`` elements, a blank executable, control characters,
    Unicode line separators, and lone surrogates). A bare ``str``, binary value,
    or non-sequence container is a container-shape error rather than a
    one-argument shell.
    """
    commands = validate_sequence(value, requirement="shell commands must be a sequence of str")
    if not commands:
        raise SpecValidationError("shell requires at least one command")
    validated: list[str] = []
    for index, command in enumerate(commands):
        if not isinstance(command, str):
            raise SpecValidationError(
                f"shell commands[{index}] must be a str, got {type(command).__name__}"
            )
        if _has_forbidden_control_character(command):
            raise SpecValidationError(
                f"Invalid shell commands[{index}]: control characters and Unicode line "
                "separators are not allowed"
            )
        if _LONE_SURROGATE_RE.search(command):
            raise SpecValidationError(
                f"Invalid shell commands[{index}]: lone surrogates are not allowed"
            )
        validated.append(command)
    if not validated[0].strip():
        raise SpecValidationError("shell executable cannot be blank")
    return tuple(validated)


def _has_forbidden_script_control_character(value: str) -> bool:
    """Whether a script body carries a control character other than LF or tab.

    A script is rendered verbatim inside a heredoc, so newlines and tabs are
    content. Everything else the shared directive rule rejects (NUL, CR, other
    C0/C1 controls, and the Unicode line separators) would still split or
    corrupt the heredoc, so it stays forbidden.
    """
    return _has_forbidden_control_character(value.replace("\n", "").replace("\t", ""))


def validate_script(script: object, *, field: str = "run_script script") -> str:
    """Validate a ``run_script`` body and normalize its trailing newline.

    The body is rendered verbatim, so leading whitespace, blank lines, comments,
    and a shebang are content: nothing is stripped or dedented. LF and tab are
    allowed; NUL, CR, other C0/C1 controls, Unicode line separators, and lone
    surrogates are rejected because they would corrupt the heredoc. A trailing LF
    is added when absent, so a script written with or without its final newline
    renders and hashes identically.
    """
    if not isinstance(script, str):
        raise SpecValidationError(f"{field} must be a str, got {type(script).__name__}")
    if not script.strip():
        raise SpecValidationError(f"{field} cannot be blank")
    if _has_forbidden_script_control_character(script):
        raise SpecValidationError(
            f"Invalid {field}: control characters other than newline and tab, and "
            "Unicode line separators, are not allowed"
        )
    if _LONE_SURROGATE_RE.search(script):
        raise SpecValidationError(f"Invalid {field}: lone surrogates are not allowed")
    return script if script.endswith("\n") else f"{script}\n"


def validate_run_script_shell(value: object) -> tuple[str, ...] | None:
    """Validate and normalize an optional ``run_script`` interpreter argv.

    ``shell=`` names the argv that reads the script from stdin, so unlike a
    ``SHELL`` directive a bare ``str`` is a valid one-argument argv and is
    normalized to a tuple. The executable (``python3``, ``/bin/bash``) is
    validated as a filesystem path. Every argument is inert because rendering
    hands the argv to ``shlex.join``, but control characters and lone
    surrogates are still rejected because they would break the directive the
    argv renders into.
    """
    if value is None:
        return None
    if isinstance(value, str):
        argv = (value,)
    else:
        argv = validate_sequence(
            value, requirement="run_script shell must be a str or sequence of str"
        )
        if not argv:
            raise SpecValidationError("run_script shell requires at least one command")
    validated: list[str] = []
    for index, argument in enumerate(argv):
        if not isinstance(argument, str):
            raise SpecValidationError(
                f"run_script shell[{index}] must be a str, got {type(argument).__name__}"
            )
        if _has_forbidden_control_character(argument):
            raise SpecValidationError(
                f"Invalid run_script shell[{index}]: control characters and Unicode line "
                "separators are not allowed"
            )
        if _LONE_SURROGATE_RE.search(argument):
            raise SpecValidationError(
                f"Invalid run_script shell[{index}]: lone surrogates are not allowed"
            )
        validated.append(argument)
    validate_fs_path(validated[0], field="run_script shell executable")
    return tuple(validated)


def _validate_comment_lines(value: object, *, field: str) -> tuple[str, ...]:
    """Split, sanitize, and ``#``-prefix one presentation-only comment value.

    Shared by ``header=`` and the stage and instruction comment surfaces, so every
    documentary line reaches a rendered Dockerfile through one rule set. A
    ``str`` splits on LF (so a multi-line value is one text, with a single
    trailing LF terminating the last line rather than adding a blank comment); a
    sequence supplies one line per element and rejects an embedded LF. Blank
    lines become a bare ``#`` and lines already starting with ``#`` are kept, so
    a caller can pass a ready-made owner banner unchanged.

    Every line is rejected when it carries a forbidden control character, a
    Unicode line separator, or a lone surrogate, and when it declares a BuildKit
    parser directive. Docker reads ``syntax=``, ``escape=``, and ``check=`` from
    the leading comment block, so a comment spelling one there would change how
    the file is parsed instead of documenting it (pass ``syntax=`` to
    ``to_dockerfile()`` for the real directive).
    """
    if isinstance(value, str):
        if not value.strip():
            raise SpecValidationError(
                f"{field} cannot be empty or whitespace-only; omit the {field} instead"
            )
        raw_lines: tuple[object, ...] = tuple(
            (value[:-1] if value.endswith("\n") else value).split("\n")
        )
    else:
        raw_lines = validate_sequence(
            value, requirement=f"{field} must be a str or sequence of str"
        )
        if not raw_lines:
            raise SpecValidationError(
                f"{field} cannot be an empty sequence; omit the {field} instead"
            )
    normalized: list[str] = []
    for index, raw in enumerate(raw_lines):
        if not isinstance(raw, str):
            raise SpecValidationError(
                f"{field} line {index} must be a str, got {type(raw).__name__}"
            )
        if _has_forbidden_control_character(raw.replace("\t", "")):
            raise SpecValidationError(
                f"Invalid {field} line {index}: control characters, newlines, and Unicode "
                "line separators are not allowed"
            )
        if _LONE_SURROGATE_RE.search(raw):
            raise SpecValidationError(
                f"Invalid {field} line {index}: lone surrogates are not allowed"
            )
        stripped = raw.strip()
        if not stripped or stripped == "#":
            line = "#"
        elif raw.startswith("#"):
            line = raw
        else:
            line = f"# {raw}"
        if _PARSER_DIRECTIVE_RE.match(raw) or _PARSER_DIRECTIVE_RE.match(line):
            raise SpecValidationError(
                f"Invalid {field} line {index}: a comment line cannot declare a BuildKit parser "
                "directive (syntax=, escape=, check=); pass syntax= to to_dockerfile() instead"
            )
        normalized.append(line)
    return tuple(normalized)


def validate_dockerfile_header(header: object) -> tuple[str, ...]:
    """Validate and normalize a presentation-only Dockerfile header.

    A header is documentary text prepended to the rendered Dockerfile, so each
    line becomes a ``#`` comment and nothing about it may reach the spec, its
    hash, or a build. ``None`` means no header; every other value follows the
    rules in :func:`_validate_comment_lines`.
    """
    if header is None:
        return ()
    return _validate_comment_lines(header, field="header")


def validate_comment(value: object, *, field: str = "comment") -> tuple[str, ...]:
    """Validate and normalize one presentation-only stage or instruction comment.

    A stage comment renders above its ``FROM`` and an instruction comment above
    the layer it precedes, so each line is sanitized and ``#``-prefixed exactly
    like a Dockerfile ``header`` (see :func:`_validate_comment_lines`). ``None``
    is rejected here rather than treated as "no comment": this boundary is only
    reached by a caller that supplied text it expects to read back in the
    rendered file, so dropping it silently would lose the rationale just written.

    Parser directives are rejected on every line. A stage comment renders on line
    1 when no ``# syntax=``, ``header``, or global ``ARG`` precedes it, and
    BuildKit reads those directives from the leading comment block.
    """
    if value is None:
        raise SpecValidationError(
            f"{field} cannot be None; omit the comment instead of passing None"
        )
    return _validate_comment_lines(value, field=field)


def validate_comment_metadata(
    stage_comment: object,
    layer_comments: object,
    *,
    layer_count: int,
) -> None:
    """Reject malformed presentation-only comment metadata on a constructed spec.

    :meth:`ImageSpec.comment` and the stage constructors normalize text through
    :func:`validate_comment` before it is stored, so this guards the dataclass
    invariant instead of re-sanitizing text: a stage comment is a tuple of
    ready-made comment lines, and instruction comments are ``(slot, lines)``
    pairs whose slots strictly increase through ``0..layer_count``. A stored line
    must already be a comment, so a direct constructor call cannot smuggle an
    instruction through a presentation field.
    """
    _validate_stored_comment_lines(stage_comment, field="stage comment")
    if not isinstance(layer_comments, tuple):
        raise TypeError(f"layer comments must be a tuple, got {type(layer_comments).__name__}")
    previous = -1
    for entry in cast(tuple[object, ...], layer_comments):
        pair = cast(tuple[object, ...], entry) if isinstance(entry, tuple) else ()
        if len(pair) != 2:
            raise TypeError("layer comments must contain (slot, lines) pairs")
        slot, lines = pair
        if not isinstance(slot, int) or isinstance(slot, bool):
            raise TypeError(f"layer comment slot must be an int, got {type(slot).__name__}")
        if not 0 <= slot <= layer_count:
            raise SpecValidationError(
                f"layer comment slot {slot} is outside the {layer_count} instructions this spec has"
            )
        if slot <= previous:
            raise SpecValidationError(
                f"layer comment slot {slot} must follow slot {previous}; instruction comments keep "
                "the order they were attached in"
            )
        _validate_stored_comment_lines(lines, field=f"layer comment slot {slot}")
        if not lines:
            raise SpecValidationError(
                f"layer comment slot {slot} must contain at least one normalized comment line"
            )
        previous = slot


def _validate_stored_comment_lines(value: object, *, field: str) -> None:
    """Reject stored comment metadata that is not a tuple of normalized comment lines."""
    if not isinstance(value, tuple):
        raise TypeError(f"{field} must be a tuple of comment lines, got {type(value).__name__}")
    for index, line in enumerate(cast(tuple[object, ...], value)):
        if (
            not isinstance(line, str)
            or not line.startswith("#")
            or _has_forbidden_control_character(line.replace("\t", ""))
            or _LONE_SURROGATE_RE.search(line)
        ):
            raise SpecValidationError(
                f"{field} line {index} must be one normalized comment line starting with '#'"
            )
        if _PARSER_DIRECTIVE_RE.match(line):
            raise SpecValidationError(
                f"Invalid {field} line {index}: a comment line cannot declare a BuildKit parser "
                "directive (syntax=, escape=, check=); pass syntax= to to_dockerfile() instead"
            )


def validate_uv_version(value: object, *, field: str = "add_python uv_version") -> str:
    """Validate an explicit uv release version such as ``0.14.0`` or ``0.14.0-rc.1``.

    Only full release tags are accepted: floating tags (``latest``), ``v``
    prefixes, and partial versions are rejected because they render into the
    ``COPY --from`` image reference the build pulls.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    if not _UV_VERSION_PATTERN.fullmatch(value):
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be a full uv release version like "
            f"'0.14.0' or '0.14.0-rc.1' matching {_UV_VERSION_PATTERN.pattern}"
        )
    return value


def normalize_uv_digest(value: object, *, field: str = "add_python uv_digest") -> str:
    """Validate an OCI manifest digest and normalize it to lowercase ``sha256:<hex>``.

    Accepts a bare 64-character hex digest or the ``sha256:``-prefixed spelling in
    either hex case, so callers can paste a digest from ``docker inspect`` or a
    registry response without rewriting it.
    """
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}: {value!r}")
    match = _UV_DIGEST_PATTERN.fullmatch(value)
    if match is None:
        raise SpecValidationError(
            f"Invalid {field}: {value!r}. Must be a sha256 digest of 64 hex characters, "
            "with or without the 'sha256:' prefix"
        )
    return f"sha256:{match.group(1).lower()}"


def validate_uv_pin(uv_version: object, uv_digest: object) -> tuple[str | None, str | None]:
    """Validate and normalize an ``add_python`` uv toolchain pin.

    Returns ``(uv_version, normalized_uv_digest)``. A digest without a version is
    rejected: the digest pins a manifest, but only the version says which uv
    release the build installs, so a mismatched pair would silently run a
    different toolchain than the caller asked for.
    """
    if uv_digest is not None and uv_version is None:
        raise SpecValidationError(
            "add_python uv_digest requires an explicit uv_version — pass uv_version=... "
            "and uv_digest=... together, or omit both to use the built-in pin"
        )
    return (
        None if uv_version is None else validate_uv_version(uv_version),
        None if uv_digest is None else normalize_uv_digest(uv_digest),
    )


def require_buildkit_for_uv_version(uv_version: str | None, *, buildkit: bool) -> None:
    """Reject custom uv pins when portable rendering cannot verify their tarballs."""
    if uv_version is not None and not buildkit:
        raise SpecValidationError(
            "add_python(uv_version=...) requires BuildKit: portable (buildkit=False) "
            "rendering downloads a SHA-256-verified uv release tarball, so a custom uv "
            "version cannot be verified. Build with a BuildKit-capable backend (BuildKit "
            "or Buildah), or omit both uv_version and uv_digest to use the built-in pin."
        )


def validate_directive_value(value: object, *, field: str) -> str:
    """Validate a directive value and normalize it for strict UTF-8 rendering."""
    if not isinstance(value, str):
        raise SpecValidationError(f"{field} must be a str, got {type(value).__name__}")
    if _has_forbidden_control_character(value):
        raise SpecValidationError(
            f"Invalid {field}: control characters and Unicode line separators are not allowed"
        )
    if value.rstrip(" ").endswith("\\"):
        raise SpecValidationError(f"Invalid {field}: a trailing backslash is not allowed")
    return neutralize_lone_surrogates(value)


def validate_int(
    value: object,
    *,
    field: str,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    """Require an actual ``int`` (bool excluded) within optional inclusive bounds.

    These render into shell-form ``RUN`` lines and ``USER``/``EXPOSE``
    directives protected only by type annotations — a string smuggled in by an
    unchecked caller (e.g. JSON input) would be interpolated verbatim.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise SpecValidationError(f"{field} must be an int, got {type(value).__name__}: {value!r}")
    if min_value is not None and value < min_value:
        raise SpecValidationError(f"{field} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise SpecValidationError(f"{field} must be <= {max_value}, got {value}")
    return value
