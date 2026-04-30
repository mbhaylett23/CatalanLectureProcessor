"""Tests for security helpers."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.security import (
    enforce_secure_cookies,
    env_flag,
    redact_secrets,
    require_storage_user,
    resolve_path_within,
    sanitize_storage_component,
    validate_runtime_security_config,
)


@pytest.fixture(autouse=True)
def _clear_runtime_security_env(monkeypatch):
    for env_var in (
        "IQS_MODE",
        "ENABLE_PUBLIC_SHARE",
        "ALLOW_INSECURE_NO_AUTH",
        "ENABLE_SELF_SIGNUP",
        "ENABLE_LOCAL_JSON_AUTH",
        "LECTURE_PROCESSOR_BIND",
        "LECTURE_OUTPUT_DIR",
        "LECTURE_LOG_DIR",
        "ALLOWED_EMAILS",
        "MIN_PASSWORD_LENGTH",
        "PASSWORD_HASH_ITERATIONS",
        "LOGIN_RATE_LIMIT_ATTEMPTS",
        "LOGIN_LOCKOUT_SECONDS",
        "SIGNUP_RATE_LIMIT_ATTEMPTS",
        "SIGNUP_LOCKOUT_SECONDS",
        "GOOGLE_GENAI_API_KEY",
        "GEMINI_API_KEY",
        "HF_TOKEN",
        "HUGGINGFACE_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(env_var, raising=False)


def test_env_flag_parses_truthy_values(monkeypatch):
    monkeypatch.setenv("SECURITY_FLAG", "YeS")
    assert env_flag("SECURITY_FLAG") is True


def test_sanitize_storage_component_removes_path_tokens():
    assert sanitize_storage_component("../alice/../../notes", fallback="user") == "alice_notes"


def test_require_storage_user_rejects_anonymous():
    with pytest.raises(PermissionError):
        require_storage_user("")


def test_require_storage_user_strips_value():
    assert require_storage_user("  alice  ") == "alice"


def test_resolve_path_within_allows_child(tmp_path):
    child = resolve_path_within(str(tmp_path), "folder", "file.txt")
    assert child.startswith(str(tmp_path))


def test_resolve_path_within_blocks_traversal(tmp_path):
    with pytest.raises(ValueError):
        resolve_path_within(str(tmp_path), "..", "secret.txt")


def test_redact_secrets_covers_external_service_patterns():
    google_key = "AIzaSy" + "A" * 33
    hf_token = "hf_" + "b" * 36
    redacted = redact_secrets(
        "Authorization: Bearer fake-jwt-xyz "
        f"api_key={google_key} hf_token={hf_token} "
        "password=hunter2 https://abc.gradio.live"
    )

    assert google_key not in redacted
    assert hf_token not in redacted
    assert "fake-jwt-xyz" not in redacted
    assert "hunter2" not in redacted
    assert "gradio.live" not in redacted


class _CookieResponse:
    def __init__(self, cookie_header: bytes):
        self.raw_headers = [(b"set-cookie", cookie_header)]


def test_enforce_secure_cookies_adds_httponly_and_samesite_on_loopback():
    response = _CookieResponse(b"access-token=abc; Path=/")

    enforce_secure_cookies(response, server_name="127.0.0.1")

    cookie = response.raw_headers[0][1].decode("latin-1").lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert "secure" not in cookie


def test_enforce_secure_cookies_adds_secure_in_iqs_mode(monkeypatch):
    monkeypatch.setenv("IQS_MODE", "1")
    response = _CookieResponse(b"access-token=abc; Path=/")

    enforce_secure_cookies(response, server_name="127.0.0.1")

    cookie = response.raw_headers[0][1].decode("latin-1").lower()
    assert "httponly" in cookie
    assert "samesite=lax" in cookie
    assert "secure" in cookie


def test_enforce_secure_cookies_adds_secure_on_non_loopback_bind():
    response = _CookieResponse(b"access-token=abc; Path=/")

    enforce_secure_cookies(response, server_name="0.0.0.0")

    cookie = response.raw_headers[0][1].decode("latin-1").lower()
    assert "secure" in cookie


def test_runtime_security_requires_auth_by_default():
    with pytest.raises(RuntimeError, match="No enabled authentication backend"):
        validate_runtime_security_config(
            auth_enabled=False,
            server_name="127.0.0.1",
            public_share=False,
        )


def test_runtime_security_allows_no_auth_on_loopback(monkeypatch):
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "1")

    validate_runtime_security_config(
        auth_enabled=False,
        server_name="127.0.0.1",
        public_share=False,
    )


def test_runtime_security_rejects_no_auth_on_lan(monkeypatch):
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "1")

    with pytest.raises(RuntimeError, match="ALLOW_INSECURE_NO_AUTH=1 requires"):
        validate_runtime_security_config(
            auth_enabled=False,
            server_name="0.0.0.0",
            public_share=False,
        )


def _set_valid_iqs_env(monkeypatch):
    monkeypatch.setenv("IQS_MODE", "1")
    monkeypatch.setenv("LECTURE_OUTPUT_DIR", r"C:\LectureProcessor\outputs")
    monkeypatch.setenv("LECTURE_LOG_DIR", r"C:\LectureProcessor\logs")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.edu")


def test_iqs_mode_accepts_locked_down_config(monkeypatch):
    _set_valid_iqs_env(monkeypatch)

    validate_runtime_security_config(
        auth_enabled=True,
        server_name="127.0.0.1",
        public_share=False,
    )


@pytest.mark.parametrize(
    ("env_var", "match"),
    (
        ("ENABLE_PUBLIC_SHARE", "ENABLE_PUBLIC_SHARE"),
        ("ALLOW_INSECURE_NO_AUTH", "ALLOW_INSECURE_NO_AUTH"),
        ("ENABLE_SELF_SIGNUP", "ENABLE_SELF_SIGNUP"),
        ("ENABLE_LOCAL_JSON_AUTH", "ENABLE_LOCAL_JSON_AUTH"),
    ),
)
def test_iqs_mode_rejects_unsafe_flags(monkeypatch, env_var, match):
    _set_valid_iqs_env(monkeypatch)
    monkeypatch.setenv(env_var, "1")

    with pytest.raises(RuntimeError, match=match):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=(env_var == "ENABLE_PUBLIC_SHARE"),
        )


@pytest.mark.parametrize(
    "env_var",
    ("LECTURE_OUTPUT_DIR", "LECTURE_LOG_DIR", "ALLOWED_EMAILS"),
)
def test_iqs_mode_requires_explicit_operational_env(monkeypatch, env_var):
    _set_valid_iqs_env(monkeypatch)
    monkeypatch.delenv(env_var)

    with pytest.raises(RuntimeError, match=env_var):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )


def test_iqs_mode_requires_loopback_bind(monkeypatch):
    _set_valid_iqs_env(monkeypatch)

    with pytest.raises(RuntimeError, match="LECTURE_PROCESSOR_BIND"):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="0.0.0.0",
            public_share=False,
        )


@pytest.mark.parametrize(
    ("env_var", "value", "match"),
    (
        ("MIN_PASSWORD_LENGTH", "4", "MIN_PASSWORD_LENGTH"),
        ("PASSWORD_HASH_ITERATIONS", "100000", "PASSWORD_HASH_ITERATIONS"),
        ("LOGIN_RATE_LIMIT_ATTEMPTS", "99", "LOGIN_RATE_LIMIT_ATTEMPTS"),
        ("LOGIN_LOCKOUT_SECONDS", "60", "LOGIN_LOCKOUT_SECONDS"),
    ),
)
def test_runtime_security_clamps_unsafe_env_knobs(monkeypatch, env_var, value, match):
    monkeypatch.setenv(env_var, value)

    with pytest.raises(RuntimeError, match=match):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )
