"""Log redaction tests for Phase 6 external-service hardening."""

import watchdog
from core.security import redact_secrets


def _fake_google_key() -> str:
    return "AIzaSy" + "A" * 33


def _fake_hf_token() -> str:
    return "hf_" + "b" * 36


def test_watchdog_logging_redacts_external_service_secrets(tmp_path, monkeypatch):
    original_handlers = list(watchdog.log.handlers)
    original_propagate = watchdog.log.propagate
    for handler in list(watchdog.log.handlers):
        watchdog.log.removeHandler(handler)
        handler.close()
    monkeypatch.setattr(watchdog, "_logging_configured", False)

    try:
        log_dir = watchdog.configure_logging(str(tmp_path))
        google_key = _fake_google_key()
        hf_token = _fake_hf_token()
        bearer = "fake-jwt-xyz"
        password = "hunter2"

        watchdog.log.info(
            "keys: api_key=%s hf_token=%s Authorization: Bearer %s password=%s",
            google_key,
            hf_token,
            bearer,
            password,
        )
        for handler in watchdog.log.handlers:
            handler.flush()

        contents = (tmp_path / "watchdog.log").read_text(encoding="utf-8")

        assert log_dir == str(tmp_path)
        assert google_key not in contents
        assert hf_token not in contents
        assert bearer not in contents
        assert password not in contents
        assert "[REDACTED_GOOGLE_API_KEY]" in contents
        assert "[REDACTED_HF_TOKEN]" in contents
    finally:
        for handler in list(watchdog.log.handlers):
            watchdog.log.removeHandler(handler)
            handler.close()
        for handler in original_handlers:
            watchdog.log.addHandler(handler)
        watchdog.log.propagate = original_propagate


def test_redact_secrets_pure_function():
    google_key = _fake_google_key()
    hf_token = _fake_hf_token()
    gradio_url = "https://example-subdomain.gradio.live/?token=visible"
    generic = "Z" * 48
    text = (
        f"Authorization: Bearer fake-jwt-xyz\n"
        f"api_key={google_key}\n"
        f"hf_token={hf_token}\n"
        f"password=hunter2\n"
        f"public url {gradio_url}\n"
        f"secret={generic}\n"
    )

    redacted = redact_secrets(text)

    assert google_key not in redacted
    assert hf_token not in redacted
    assert "fake-jwt-xyz" not in redacted
    assert "hunter2" not in redacted
    assert "gradio.live" not in redacted
    assert generic not in redacted
    assert "Bearer [REDACTED]" in redacted
