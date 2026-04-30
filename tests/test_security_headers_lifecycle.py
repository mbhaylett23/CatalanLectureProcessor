"""Lifecycle tests for FastAPI security middleware around the Gradio mount."""

import importlib
import sys
import types

import pytest

fastapi = pytest.importorskip("fastapi")

from fastapi import FastAPI, Response  # noqa: E402
from fastapi.responses import HTMLResponse  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from core.security import validate_runtime_security_config  # noqa: E402


@pytest.fixture()
def run_desktop_module(monkeypatch):
    gradio_stub = types.ModuleType("gradio")

    class Blocks:
        pass

    def mount_gradio_app(app, blocks, **kwargs):
        blocks.server_app = types.SimpleNamespace(
            tokens={"ok-token": "student@example.edu"},
            cookie_id="test",
        )
        app.state.mount_kwargs = kwargs

        mounted = FastAPI()

        @mounted.get("/")
        async def mounted_root(response: Response):
            response.set_cookie("access-token-test", "ok-token")
            return HTMLResponse("<html><body>mounted gradio</body></html>")

        @mounted.get("/api/ping")
        async def mounted_api(response: Response):
            response.set_cookie("session-id", "abc123")
            return {"ok": True}

        app.mount(kwargs["path"], mounted)
        return app

    gradio_stub.Blocks = Blocks
    gradio_stub.Request = object
    gradio_stub.mount_gradio_app = mount_gradio_app
    gradio_stub.themes = types.SimpleNamespace(Soft=lambda: "soft-theme")

    ui_app_stub = types.ModuleType("ui.app")
    ui_app_stub.create_app = lambda mode="auto": Blocks()

    monkeypatch.setitem(sys.modules, "gradio", gradio_stub)
    monkeypatch.setitem(sys.modules, "ui.app", ui_app_stub)
    sys.modules.pop("run_desktop", None)

    module = importlib.import_module("run_desktop")
    yield module
    sys.modules.pop("run_desktop", None)


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    for env_var in (
        "IQS_MODE",
        "LECTURE_PROCESSOR_BIND",
        "ENABLE_PUBLIC_SHARE",
        "ALLOW_INSECURE_NO_AUTH",
        "ENABLE_SELF_SIGNUP",
        "ENABLE_LOCAL_JSON_AUTH",
        "LECTURE_OUTPUT_DIR",
        "LECTURE_LOG_DIR",
        "ALLOWED_EMAILS",
        "MIN_PASSWORD_LENGTH",
        "PASSWORD_HASH_ITERATIONS",
        "LOGIN_RATE_LIMIT_ATTEMPTS",
        "LOGIN_LOCKOUT_SECONDS",
        "SIGNUP_RATE_LIMIT_ATTEMPTS",
        "SIGNUP_LOCKOUT_SECONDS",
    ):
        monkeypatch.delenv(env_var, raising=False)


def _build_server_app(run_desktop_module, monkeypatch, tmp_path):
    monkeypatch.setenv("LECTURE_PROCESSOR_BIND", "127.0.0.1")
    monkeypatch.setattr(run_desktop_module, "OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(run_desktop_module, "get_user_storage_id", lambda username: username)
    return run_desktop_module.create_server_app(
        run_desktop_module.gr.Blocks(),
        auth_fn=lambda username, password: True,
        auth_message="login",
        server_name="127.0.0.1",
        server_port=7860,
        enable_self_signup=False,
    )


def _assert_security_headers(response, run_desktop_module):
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["pragma"] == "no-cache"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["permissions-policy"] == "camera=(), microphone=(), geolocation=()"
    assert response.headers["content-security-policy"] == run_desktop_module.CONTENT_SECURITY_POLICY
    assert response.headers["strict-transport-security"] == (
        "max-age=31536000; includeSubDomains"
    )
    assert response.headers["cross-origin-opener-policy"] == "same-origin"
    assert response.headers["cross-origin-resource-policy"] == "same-origin"


def _set_cookie_headers(response):
    return response.headers.get_list("set-cookie")


def _assert_cookie_policy(response, *, secure_required: bool):
    cookies = _set_cookie_headers(response)
    assert cookies
    for cookie in cookies:
        lowered = cookie.lower()
        assert "httponly" in lowered
        assert "samesite=lax" in lowered
        if secure_required:
            assert "secure" in lowered


def test_first_request_after_startup_has_security_headers(run_desktop_module, monkeypatch, tmp_path):
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)
    client = TestClient(server_app)

    response = client.get("/welcome")

    assert response.status_code == 200
    _assert_security_headers(response, run_desktop_module)


def test_welcome_route_returns_html_with_security_headers(run_desktop_module, monkeypatch, tmp_path):
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)
    response = TestClient(server_app).get("/welcome")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    _assert_security_headers(response, run_desktop_module)


def test_mounted_gradio_root_has_headers_and_cookie_policy(
    run_desktop_module,
    monkeypatch,
    tmp_path,
):
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)
    response = TestClient(server_app).get("/app", follow_redirects=True)

    assert response.status_code == 200
    _assert_security_headers(response, run_desktop_module)
    _assert_cookie_policy(response, secure_required=False)


def test_mounted_api_route_has_headers_and_cookie_policy(
    run_desktop_module,
    monkeypatch,
    tmp_path,
):
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)
    response = TestClient(server_app).get("/app/api/ping")

    assert response.status_code == 200
    _assert_security_headers(response, run_desktop_module)
    _assert_cookie_policy(response, secure_required=False)


def test_owner_checked_download_route_headers_on_success_and_403(
    run_desktop_module,
    monkeypatch,
    tmp_path,
):
    folder = tmp_path / "student@example.edu" / "2026-04-28_lecture"
    folder.mkdir(parents=True)
    (folder / "notes.txt").write_text("ok", encoding="utf-8")

    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)
    client = TestClient(server_app)
    client.cookies.set("access-token-test", "ok-token")

    success = client.get("/downloads/2026-04-28_lecture/notes.txt")
    assert success.status_code == 200
    _assert_security_headers(success, run_desktop_module)

    unauthenticated = TestClient(server_app).get("/downloads/2026-04-28_lecture/notes.txt")
    assert unauthenticated.status_code == 403
    _assert_security_headers(unauthenticated, run_desktop_module)


def test_iqs_mode_cookie_policy_adds_secure(run_desktop_module, monkeypatch, tmp_path):
    monkeypatch.setenv("IQS_MODE", "1")
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)

    response = TestClient(server_app).get("/app", follow_redirects=True)

    assert response.status_code == 200
    _assert_cookie_policy(response, secure_required=True)


def test_iqs_mode_with_non_loopback_bind_refuses_start(monkeypatch):
    monkeypatch.setenv("IQS_MODE", "1")
    monkeypatch.setenv("LECTURE_OUTPUT_DIR", r"C:\LectureProcessor\outputs")
    monkeypatch.setenv("LECTURE_LOG_DIR", r"C:\LectureProcessor\logs")
    monkeypatch.setenv("ALLOWED_EMAILS", "student@example.edu")

    with pytest.raises(RuntimeError, match="LECTURE_PROCESSOR_BIND"):
        validate_runtime_security_config(
            auth_enabled=True,
            server_name="0.0.0.0",
            public_share=False,
        )


def test_build_middleware_stack_is_not_wrapped(run_desktop_module, monkeypatch, tmp_path):
    server_app = _build_server_app(run_desktop_module, monkeypatch, tmp_path)

    assert getattr(server_app.build_middleware_stack, "__wrapped__", None) is None
