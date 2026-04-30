"""Tests for watchdog Phase 8 preflight, logging, and backoff behavior."""

import logging

import pytest

import watchdog
from core.security import redact_secrets, validate_log_dir


@pytest.fixture(autouse=True)
def _clear_watchdog_env(monkeypatch):
    for env_var in (
        "IQS_MODE",
        "ALLOW_INSECURE_NO_AUTH",
        "ENABLE_PUBLIC_SHARE",
        "ENABLE_SELF_SIGNUP",
        "ENABLE_LOCAL_JSON_AUTH",
        "LECTURE_PROCESSOR_BIND",
        "LECTURE_PROCESSOR_PORT",
        "LECTURE_OUTPUT_DIR",
        "LECTURE_LOG_DIR",
        "ALLOWED_EMAILS",
        "LECTURE_UPLOAD_TMP_DIR",
        "GRADIO_TEMP_DIR",
        "MAX_AUDIO_FILE_SIZE_MB",
        "MAX_AUDIO_DURATION_MINUTES",
        "MAX_LECTURE_DURATION_MINUTES",
        "FIREBASE_WEB_API_KEY",
        "FIREBASE_API_KEY",
        "LECTURE_CONDA_ENV",
    ):
        monkeypatch.delenv(env_var, raising=False)


def _set_valid_iqs_env(monkeypatch, tmp_path):
    monkeypatch.setenv("IQS_MODE", "1")
    monkeypatch.setenv("LECTURE_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("LECTURE_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.edu")
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "firebase-key")


def test_preflight_refuses_unsafe_flags_in_iqs_mode(
    monkeypatch,
    tmp_path,
    caplog,
):
    _set_valid_iqs_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ENABLE_PUBLIC_SHARE", "1")
    monkeypatch.setattr(watchdog, "check_server", lambda: False)
    start_calls = []
    monkeypatch.setattr(
        watchdog,
        "start_server",
        lambda **kwargs: start_calls.append(kwargs),
    )

    caplog.set_level(logging.ERROR, logger="watchdog")
    status = watchdog.run_once(check_imports=False, sleep_func=lambda seconds: None)

    assert status == 1
    assert start_calls == []
    assert "ENABLE_PUBLIC_SHARE" in caplog.text


def test_preflight_refuses_when_log_dir_missing_in_iqs_mode(monkeypatch, caplog):
    monkeypatch.setenv("IQS_MODE", "1")
    caplog.set_level(logging.ERROR, logger="watchdog")

    assert watchdog.preflight_checks(check_imports=False) is False
    assert "LECTURE_LOG_DIR" in caplog.text


def test_preflight_passes_in_dev_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "1")
    monkeypatch.setenv("LECTURE_PROCESSOR_BIND", "127.0.0.1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(watchdog, "find_conda", lambda: "conda")
    monkeypatch.setattr(
        watchdog,
        "verify_target_env_imports",
        lambda conda, env_name, *, iqs_mode: True,
    )

    assert watchdog.preflight_checks(check_imports=True) is True


def test_preflight_refuses_import_failure(monkeypatch, tmp_path, caplog):
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "1")
    monkeypatch.setenv("LECTURE_PROCESSOR_BIND", "127.0.0.1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setattr(watchdog, "find_conda", lambda: "conda")

    def fail_imports(conda, env_name, *, iqs_mode):
        raise watchdog.PreflightError("target env cannot import gradio")

    monkeypatch.setattr(watchdog, "verify_target_env_imports", fail_imports)

    caplog.set_level(logging.ERROR, logger="watchdog")

    assert watchdog.preflight_checks(check_imports=True) is False
    assert "gradio" in caplog.text


def test_launch_env_allowlist_excludes_unsafe_flags(monkeypatch, tmp_path):
    _set_valid_iqs_env(monkeypatch, tmp_path)
    monkeypatch.setenv("ALLOW_INSECURE_NO_AUTH", "1")
    monkeypatch.setenv("FIREBASE_SERVICE_ACCOUNT_FILE", "service-account.json")
    monkeypatch.setenv("UNRELATED_SECRET", "should-not-pass")

    launch_env = watchdog.build_launch_env()

    assert "ALLOW_INSECURE_NO_AUTH" not in launch_env
    assert "UNRELATED_SECRET" not in launch_env
    assert launch_env["FIREBASE_SERVICE_ACCOUNT_FILE"] == "service-account.json"


def test_redact_secrets_removes_known_patterns():
    google_key = "AIza" + "A" * 35
    hf_token = "hf_" + "a" * 35
    generic = "A" * 48
    text = (
        f"Authorization: Bearer abc.def.ghi\n"
        f"api_key={google_key}\n"
        f"hf token={hf_token}\n"
        f"password=hunter2\n"
        f"https://abc123.gradio.live/?token=visible\n"
        f"key={generic}\n"
    )

    redacted = redact_secrets(text)

    assert "abc.def.ghi" not in redacted
    assert google_key not in redacted
    assert hf_token not in redacted
    assert "hunter2" not in redacted
    assert "gradio.live" not in redacted
    assert generic not in redacted
    assert "Bearer [REDACTED]" in redacted


def test_log_dir_falls_back_outside_iqs(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    log_dir = validate_log_dir(iqs_mode=False)

    assert log_dir.endswith(".cache/lecture-processor/logs") or log_dir.endswith(
        ".cache\\lecture-processor\\logs"
    )
    assert (tmp_path / ".cache" / "lecture-processor" / "logs").is_dir()


def test_backoff_after_repeated_failed_restarts():
    tracker = watchdog.RestartBackoff(max_failures=5, window_seconds=30 * 60)

    for offset in range(4):
        assert tracker.record_failure(now=1000 + offset) is False
    assert tracker.record_failure(now=1004) is True
