"""IQS-mode startup refusal for cloud/external API keys."""

import pytest

from core.security import (
    forbidden_external_api_keys_in_iqs_mode,
    validate_runtime_security_config,
)


FORBIDDEN_EXTERNAL_KEY_VARS = (
    "GOOGLE_GENAI_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture(autouse=True)
def _clear_external_key_env(monkeypatch):
    for env_var in (
        "IQS_MODE",
        "ENABLE_PUBLIC_SHARE",
        "ALLOW_INSECURE_NO_AUTH",
        "ENABLE_SELF_SIGNUP",
        "ENABLE_LOCAL_JSON_AUTH",
        "LECTURE_OUTPUT_DIR",
        "LECTURE_LOG_DIR",
        "ALLOWED_EMAILS",
        *FORBIDDEN_EXTERNAL_KEY_VARS,
    ):
        monkeypatch.delenv(env_var, raising=False)


def _set_valid_iqs_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IQS_MODE", "1")
    monkeypatch.setenv("LECTURE_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("LECTURE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.edu")


@pytest.mark.parametrize("env_var", FORBIDDEN_EXTERNAL_KEY_VARS)
def test_iqs_mode_refuses_external_api_keys(monkeypatch, tmp_path, env_var):
    _set_valid_iqs_env(monkeypatch, tmp_path)
    monkeypatch.setenv(env_var, "fake-secret-value")

    with pytest.raises(RuntimeError) as exc_info:
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )

    message = str(exc_info.value)
    assert env_var in message
    assert "fake-secret-value" not in message


def test_iqs_mode_refuses_google_genai_api_key(monkeypatch, tmp_path):
    _set_valid_iqs_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GOOGLE_GENAI_API_KEY", "fake")

    with pytest.raises(RuntimeError, match="GOOGLE_GENAI_API_KEY"):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )


def test_non_iqs_allows_external_api_keys(monkeypatch):
    for env_var in FORBIDDEN_EXTERNAL_KEY_VARS:
        monkeypatch.setenv(env_var, "fake-secret-value")

    validate_runtime_security_config(
        auth_enabled=True,
        server_name="127.0.0.1",
        public_share=False,
    )


def test_error_message_does_not_leak_key_value(monkeypatch, tmp_path):
    _set_valid_iqs_env(monkeypatch, tmp_path)
    secret = "fake-secret-AIzaSy" + "A" * 33
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    with pytest.raises(RuntimeError) as exc_info:
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )

    assert "GEMINI_API_KEY" in str(exc_info.value)
    assert secret not in str(exc_info.value)


def test_forbidden_external_api_keys_helper(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "a" * 36)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    assert forbidden_external_api_keys_in_iqs_mode() == ["HF_TOKEN", "OPENAI_API_KEY"]

