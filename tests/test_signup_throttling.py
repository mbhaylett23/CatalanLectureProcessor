from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import core.auth as auth
import run_desktop
from core.security import validate_runtime_security_config


@pytest.fixture(autouse=True)
def reset_signup_throttle(monkeypatch):
    auth._SIGNUP_ATTEMPTS.clear()
    auth._SIGNUP_LOCKOUT_UNTIL.clear()
    monkeypatch.setattr(auth, "SIGNUP_RATE_LIMIT_ATTEMPTS", 5)
    monkeypatch.setattr(auth, "SIGNUP_LOCKOUT_SECONDS", 900)


def test_under_limit_passes():
    for _ in range(4):
        auth.record_signup_attempt("1.2.3.4")

    locked, _ = auth.signup_locked_for("1.2.3.4")
    assert locked is False

    auth.record_signup_attempt("1.2.3.4")
    locked, _ = auth.signup_locked_for("1.2.3.4")
    assert locked is False


def test_over_limit_locks():
    for _ in range(6):
        auth.record_signup_attempt("1.2.3.4")

    locked, seconds_remaining = auth.signup_locked_for("1.2.3.4")
    assert locked is True
    assert seconds_remaining > 0


def test_lock_expires(monkeypatch):
    now = 1_000.0
    monkeypatch.setattr(auth.time, "time", lambda: now)
    for _ in range(6):
        auth.record_signup_attempt("1.2.3.4")

    locked, _ = auth.signup_locked_for("1.2.3.4")
    assert locked is True

    now += auth.SIGNUP_LOCKOUT_SECONDS + 1
    locked, seconds_remaining = auth.signup_locked_for("1.2.3.4")
    assert locked is False
    assert seconds_remaining == 0


def test_per_ip_isolation():
    for _ in range(6):
        auth.record_signup_attempt("1.2.3.4")

    assert auth.signup_locked_for("1.2.3.4")[0] is True
    assert auth.signup_locked_for("5.6.7.8")[0] is False


def test_successful_signup_resets(monkeypatch):
    app = FastAPI()
    run_desktop._register_signup_routes(app)
    client = TestClient(app)

    for _ in range(4):
        auth.record_signup_attempt("9.9.9.9")

    monkeypatch.setattr(
        run_desktop,
        "signup_user",
        lambda email, password, display_name: {"username": email},
    )
    response = client.post(
        "/signup",
        data={
            "email": "student@example.edu",
            "password": "long-enough-password",
            "display_name": "Student",
        },
        headers={"X-Forwarded-For": "9.9.9.9"},
        follow_redirects=False,
    )

    assert response.status_code == 303
    assert auth.signup_locked_for("9.9.9.9") == (False, 0)


def test_xff_header_used_when_present():
    request = SimpleNamespace(
        headers={"x-forwarded-for": "1.2.3.4, 5.6.7.8"},
        client=SimpleNamespace(host="9.9.9.9"),
    )

    assert run_desktop._signup_client_ip(request) == "1.2.3.4"


def test_missing_ip_treated_as_single_bucket():
    for _ in range(3):
        auth.record_signup_attempt("")
    for _ in range(3):
        auth.record_signup_attempt("unknown")

    locked, seconds_remaining = auth.signup_locked_for("")
    assert locked is True
    assert seconds_remaining > 0


@pytest.mark.parametrize(
    ("env_var", "value", "message"),
    [
        ("SIGNUP_RATE_LIMIT_ATTEMPTS", "999", "SIGNUP_RATE_LIMIT_ATTEMPTS"),
        ("SIGNUP_LOCKOUT_SECONDS", "10", "SIGNUP_LOCKOUT_SECONDS"),
    ],
)
def test_clamped_env_values_refused(monkeypatch, env_var, value, message):
    monkeypatch.setenv(env_var, value)

    with pytest.raises(RuntimeError, match=message):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="127.0.0.1",
            public_share=False,
        )
