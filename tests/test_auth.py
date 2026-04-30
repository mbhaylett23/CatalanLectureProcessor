"""Tests for hybrid auth helpers."""

import os
import sys
import json
import base64

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import auth as auth_module


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = str(payload)

    def json(self):
        return self._payload


def _fake_firebase_id_token(**payload) -> str:
    def encode(segment):
        raw = json.dumps(segment, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{encode({'alg': 'none', 'typ': 'JWT'})}.{encode(payload)}."


@pytest.fixture(autouse=True)
def _reset_auth_state(monkeypatch):
    for env_var in (
        "FIREBASE_WEB_API_KEY",
        "FIREBASE_API_KEY",
        "FIREBASE_SERVICE_ACCOUNT_FILE",
        "FIREBASE_SERVICE_ACCOUNT_JSON",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "ENABLE_LOCAL_JSON_AUTH",
        "ENABLE_SELF_SIGNUP",
        "AUTH_USERS_FILE",
        "FIREBASE_USER_CACHE_TTL_SECONDS",
        "MIN_PASSWORD_LENGTH",
        "ALLOWED_EMAILS",
    ):
        monkeypatch.delenv(env_var, raising=False)

    auth_module._FIREBASE_USER_CACHE.clear()
    auth_module._get_firebase_admin_auth.cache_clear()
    auth_module._FAILED_LOGIN_ATTEMPTS.clear()
    auth_module._LOGIN_LOCKOUT_UNTIL.clear()
    monkeypatch.setattr(auth_module, "MIN_PASSWORD_LENGTH", 12)


def test_json_auth_round_trip(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(users_file))
    monkeypatch.setenv("AUTH_USERS_FILE", str(users_file))
    monkeypatch.setenv("ENABLE_LOCAL_JSON_AUTH", "1")
    monkeypatch.setenv("ALLOWED_EMAILS", "alice")

    assert auth_module.add_user("alice", "verysecure123", "Alice Example") is True
    assert auth_module.verify_user("alice", "verysecure123") is True
    assert auth_module.verify_user("alice", "wrong") is False
    assert auth_module.get_user_storage_id("alice") == "alice"
    assert auth_module.list_users() == [{"username": "alice", "name": "Alice Example"}]


def test_json_auth_requires_explicit_enable(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(users_file))
    monkeypatch.setenv("AUTH_USERS_FILE", str(users_file))

    assert auth_module.add_user("alice", "verysecure123", "Alice Example") is True
    assert auth_module.has_auth_backend() is False
    assert auth_module.verify_user("alice", "verysecure123") is False


def test_json_auth_creation_requires_auth_users_file(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(tmp_path / "users.json"))

    with pytest.raises(auth_module.FirebaseAuthError, match="AUTH_USERS_FILE"):
        auth_module.add_user("alice", "verysecure123", "Alice Example")


def test_auth_users_file_env_override(tmp_path, monkeypatch):
    users_file = tmp_path / "external-users.json"
    monkeypatch.setenv("AUTH_USERS_FILE", str(users_file))
    monkeypatch.setenv("ENABLE_LOCAL_JSON_AUTH", "1")
    monkeypatch.setenv("ALLOWED_EMAILS", "alice")

    assert auth_module.add_user("alice", "verysecure123", "Alice Example") is True
    assert users_file.is_file()
    assert auth_module.has_auth_backend() is True
    assert auth_module.verify_user("alice", "verysecure123") is True


def test_allowlist_enforced_for_non_email_json_usernames(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(users_file))
    monkeypatch.setenv("AUTH_USERS_FILE", str(users_file))
    monkeypatch.setenv("ENABLE_LOCAL_JSON_AUTH", "1")
    monkeypatch.setenv("ALLOWED_EMAILS", "bob")

    assert auth_module.add_user("alice", "verysecure123", "Alice Example") is True
    assert auth_module.verify_user("alice", "verysecure123") is False


def test_legacy_json_user_without_iterations_is_rejected(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(users_file))
    monkeypatch.setenv("ENABLE_LOCAL_JSON_AUTH", "1")
    monkeypatch.setenv("ALLOWED_EMAILS", "alice")
    pw_hash, salt, _ = auth_module.hash_password("verysecure123")
    users_file.write_text(
        json.dumps(
            {
                "alice": {
                    "name": "Alice Example",
                    "password_hash": pw_hash,
                    "salt": salt,
                }
            }
        ),
        encoding="utf-8",
    )

    assert auth_module.verify_user("alice", "verysecure123") is False


def test_firebase_verify_user_caches_uid(monkeypatch):
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.com")

    def fake_post(url, json, timeout):
        assert "accounts:signInWithPassword" in url
        assert json["email"] == "student@example.com"
        return _FakeResponse(
            200,
            {
                "idToken": _fake_firebase_id_token(email_verified=True),
                "localId": "firebase-uid-123",
                "displayName": "Student Example",
            },
        )

    monkeypatch.setattr(auth_module.requests, "post", fake_post)

    assert auth_module.verify_user("student@example.com", "verysecure123") is True
    assert auth_module.get_user_storage_id("student@example.com") == "firebase-uid-123"


def test_firebase_login_rejects_unverified_email(monkeypatch):
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.com")

    def fake_post(url, json, timeout):
        assert "accounts:signInWithPassword" in url
        return _FakeResponse(
            200,
            {
                "idToken": _fake_firebase_id_token(email_verified=False),
                "localId": "firebase-uid-123",
            },
        )

    monkeypatch.setattr(auth_module.requests, "post", fake_post)

    assert auth_module.verify_user("student@example.com", "verysecure123") is False


def test_firebase_login_rejects_missing_email_verification_claim(monkeypatch):
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.com")

    def fake_post(url, json, timeout):
        assert "accounts:signInWithPassword" in url
        return _FakeResponse(
            200,
            {
                "idToken": _fake_firebase_id_token(),
                "localId": "firebase-uid-123",
            },
        )

    monkeypatch.setattr(auth_module.requests, "post", fake_post)

    assert auth_module.verify_user("student@example.com", "verysecure123") is False


def test_firebase_login_rejects_malformed_id_token(monkeypatch):
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.com")

    def fake_post(url, json, timeout):
        assert "accounts:signInWithPassword" in url
        return _FakeResponse(
            200,
            {
                "idToken": "not-a-jwt",
                "localId": "firebase-uid-123",
            },
        )

    monkeypatch.setattr(auth_module.requests, "post", fake_post)

    assert auth_module.verify_user("student@example.com", "verysecure123") is False


def test_firebase_user_cache_expires(monkeypatch):
    current_time = [1_000.0]
    monkeypatch.setattr(auth_module.time, "time", lambda: current_time[0])
    monkeypatch.setattr(auth_module, "FIREBASE_USER_CACHE_TTL_SECONDS", 10)

    auth_module._cache_firebase_user(
        "student@example.com",
        uid="firebase-uid-123",
        name="Student Example",
    )

    assert auth_module._get_cached_firebase_user("student@example.com")["uid"] == "firebase-uid-123"
    current_time[0] += 11
    assert auth_module._get_cached_firebase_user("student@example.com") is None


def test_signup_user_sets_display_name(monkeypatch):
    monkeypatch.setenv("FIREBASE_WEB_API_KEY", "test-key")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.com")
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        if "accounts:signUp" in url:
            return _FakeResponse(
                200,
                {
                    "idToken": "token-123",
                    "localId": "firebase-uid-456",
                },
            )
        if "accounts:update" in url:
            assert json["displayName"] == "Student Name"
            return _FakeResponse(
                200,
                {
                    "displayName": "Student Name",
                },
            )
        raise AssertionError(f"Unexpected URL: {url}")

    monkeypatch.setattr(auth_module.requests, "post", fake_post)

    user = auth_module.signup_user(
        "student@example.com",
        "verysecure123",
        "Student Name",
    )

    assert user["uid"] == "firebase-uid-456"
    assert user["name"] == "Student Name"
    assert len(calls) == 2


def test_password_policy_applies_to_local_users(tmp_path, monkeypatch):
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(tmp_path / "users.json"))

    with pytest.raises(auth_module.FirebaseAuthError):
        auth_module.add_user("alice", "short", "Alice Example")


def test_rate_limit_blocks_after_repeated_failures(tmp_path, monkeypatch):
    users_file = tmp_path / "users.json"
    monkeypatch.setattr(auth_module, "AUTH_DIR", str(tmp_path))
    monkeypatch.setattr(auth_module, "USERS_FILE", str(users_file))
    monkeypatch.setenv("AUTH_USERS_FILE", str(users_file))
    monkeypatch.setenv("ENABLE_LOCAL_JSON_AUTH", "1")
    monkeypatch.setenv("ALLOWED_EMAILS", "alice")
    monkeypatch.setattr(auth_module, "LOGIN_RATE_LIMIT_ATTEMPTS", 3)
    monkeypatch.setattr(auth_module, "LOGIN_RATE_LIMIT_WINDOW_SECONDS", 60)
    monkeypatch.setattr(auth_module, "LOGIN_LOCKOUT_SECONDS", 60)

    current_time = [1_000.0]
    monkeypatch.setattr(auth_module.time, "time", lambda: current_time[0])

    assert auth_module.add_user("alice", "verysecure123", "Alice Example") is True
    assert auth_module.verify_user("alice", "wrong") is False
    assert auth_module.verify_user("alice", "wrong") is False
    assert auth_module.verify_user("alice", "wrong") is False
    assert auth_module.verify_user("alice", "verysecure123") is False

    current_time[0] += 61
    assert auth_module.verify_user("alice", "verysecure123") is True


def test_storage_id_is_sanitized():
    assert auth_module.get_user_storage_id("../Alice/../../notes") == "Alice_notes"


def test_default_allowlist_has_no_real_addresses():
    assert auth_module._DEFAULT_ALLOWED_EMAILS == set()


def test_allowed_email_comparison_is_case_insensitive(monkeypatch):
    monkeypatch.setenv("ALLOWED_EMAILS", "Student@Example.edu")

    assert auth_module.is_email_allowed("student@example.edu") is True
    assert auth_module.is_email_allowed("STUDENT@example.edu") is True
    assert auth_module.is_email_allowed("other@example.edu") is False
