"""Allowlist validators for user-controlled fields that reach the Dockerfile.

Package names, user/stage names, tool versions, filesystem paths, env vars, and
image references are interpolated into shell-form ``RUN`` lines and Dockerfile
directives, so a spec built from untrusted input could otherwise inject commands
or directives at build time. Each field kind has a narrow allowlist; unsafe
input is rejected with a clear ``ValueError`` rather than silently quoted.
"""

from __future__ import annotations

import re

# Defense-in-depth: rejects shell metacharacters (;, |, &, $, backtick, parens,
# braces, spaces, quotes, glob chars) that would be dangerous if ever rendered
# into shell-form RUN. PEP 508 / npm semver characters (>=, <, >, !, ~, ,, ^, #)
# and a leading @ (npm scoped packages) are allowed because install renderers
# emit exec-form RUN, which bypasses the shell entirely — arguments are passed
# as literal JSON-array strings with no shell interpretation.
_PKG_PATTERN = re.compile(r"@?[A-Za-z0-9][A-Za-z0-9._+:=@~/\[\]<>!~,^#-]*")

# The remaining fields render into shell-form RUN lines and COPY/WORKDIR/FROM/ENV
# directives, so they must never carry shell metacharacters, whitespace, or
# newlines (which would break out of a command or inject a new directive).
# fullmatch anchors implicitly and — unlike a trailing ``$`` — does not accept a
# trailing newline. Allowlists by field kind:
#   name     — user/stage names: strict, no slash/glob.
#   version  — tool versions: also allow ``/`` and ``@`` (nvm ``lts/hydrogen``,
#              uv ``pypy@3.10``); glob ``*`` stays out (dangerous in shell RUN).
#   path     — COPY paths: also allow leading ``.``, ``..``, and glob ``*``
#              (``COPY . /app``, ``.env``, ``src/*.py``) — COPY is not shell.
#   fs_path  — chown/workdir paths: NO glob/tilde, since those render into a
#              shell-form RUN (or a directive) where the shell would expand them.
_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@+-]*")
_PATH_PATTERN = re.compile(r"[A-Za-z0-9._/~*][A-Za-z0-9._/~*+-]*")
_FS_PATH_PATTERN = re.compile(r"[A-Za-z0-9._/][A-Za-z0-9._/+-]*")
# Env var names: allow a leading underscore (``_JAVA_OPTIONS``).
_ENV_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Image references (FROM): registry/repo:tag@digest — allow ``:`` and ``@``.
_IMAGE_REF_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/:@-]*")
# User/group specs (USER / COPY --chown): user, uid, user:group, uid:gid.
_USER_SPEC_PATTERN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*(?::[A-Za-z0-9_][A-Za-z0-9._-]*)?")
# Go-style duration strings (HEALTHCHECK --interval/--timeout/--start-period/--start-interval).
_DURATION_PATTERN = re.compile(r"(?:\d+(?:ns|us|µs|ms|s|m|h))+", re.ASCII)


def validate_package(name: str) -> str:
    """Validate a package name against a safe pattern to prevent shell injection."""
    if not name:
        raise ValueError("Package name cannot be empty")
    if not _PKG_PATTERN.fullmatch(name):
        raise ValueError(
            f"Invalid package name: {name!r}. Package names must match {_PKG_PATTERN.pattern}"
        )
    return name


def _validate(value: str, *, field: str, pattern: re.Pattern[str]) -> str:
    if not value:
        raise ValueError(f"{field} cannot be empty")
    if not pattern.fullmatch(value):
        raise ValueError(
            f"Invalid {field}: {value!r}. Must match {pattern.pattern} "
            f"— shell metacharacters, whitespace, and newlines are not allowed"
        )
    return value


def validate_name(value: str, *, field: str) -> str:
    """Validate a user/stage name against shell/directive injection."""
    return _validate(value, field=field, pattern=_NAME_PATTERN)


def validate_version(value: str, *, field: str) -> str:
    """Validate a tool version selector against shell/directive injection."""
    return _validate(value, field=field, pattern=_VERSION_PATTERN)


def validate_path(value: str, *, field: str) -> str:
    """Validate a COPY path (globbing allowed) against shell/directive injection."""
    return _validate(value, field=field, pattern=_PATH_PATTERN)


def validate_copy_dest(value: str, *, field: str, source_count: int) -> str:
    """Validate a COPY destination, requiring a directory form for multiple sources.

    ``COPY a b /dest`` treats ``/dest`` as a single file name, so classic
    ``docker build`` rejects a multi-source copy whose destination is not a
    directory. A trailing slash is the only spelling that is unambiguously a
    directory — ``.`` is not enough — and callers targeting the WORKDIR write
    ``./``.
    """
    validated = validate_path(value, field=field)
    if source_count > 1 and not validated.endswith("/"):
        raise ValueError(
            f"Invalid {field}: {value!r}. A COPY with {source_count} sources requires "
            f"a directory destination ending in '/' — write {value + '/'!r}"
        )
    return validated


def validate_fs_path(value: str, *, field: str) -> str:
    """Validate a chown/workdir path — no glob/tilde (renders into shell form)."""
    return _validate(value, field=field, pattern=_FS_PATH_PATTERN)


def validate_env_key(value: str, *, field: str) -> str:
    """Validate an environment variable name (leading underscore allowed)."""
    return _validate(value, field=field, pattern=_ENV_KEY_PATTERN)


def validate_image_ref(value: str, *, field: str) -> str:
    """Validate a FROM image reference against directive injection."""
    return _validate(value, field=field, pattern=_IMAGE_REF_PATTERN)


def validate_chown(value: str, *, field: str) -> str:
    """Validate a COPY --chown user[:group] / uid[:gid] specification."""
    return _validate(value, field=field, pattern=_USER_SPEC_PATTERN)


def validate_user_spec(value: str, *, field: str) -> str:
    """Validate a USER directive user[:group] / uid[:gid] specification."""
    return _validate(value, field=field, pattern=_USER_SPEC_PATTERN)


def validate_duration(value: str, *, field: str) -> str:
    """Validate a Docker Go-style duration string (e.g. ``10s``, ``500ms``, ``1m30s``)."""
    return _validate(value, field=field, pattern=_DURATION_PATTERN)


def validate_directive_value(value: object, *, field: str) -> str:
    """Validate a Dockerfile directive value against control characters and line continuation."""
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a str, got {type(value).__name__}")
    if any(ord(c) < 0x20 or ord(c) == 0x7F for c in value):
        raise ValueError(f"Invalid {field}: control characters are not allowed")
    if value.rstrip(" ").endswith("\\"):
        raise ValueError(f"Invalid {field}: a trailing backslash is not allowed")
    return value


def validate_int(value: object, *, field: str) -> int:
    """Require an actual ``int`` (bool excluded) for uid/gid/port fields.

    These render into shell-form ``RUN`` lines and ``USER``/``EXPOSE``
    directives protected only by type annotations — a string smuggled in by an
    unchecked caller (e.g. JSON input) would be interpolated verbatim.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int, got {type(value).__name__}: {value!r}")
    return value
