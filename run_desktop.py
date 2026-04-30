"""Desktop entry point for Catalan Lecture Processor."""

import inspect
import logging
import os
import sys
from html import escape

import gradio as gr
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

# Add project root to path so 'core' and 'ui' can be imported
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Fix Windows console encoding - prevents UnicodeEncodeError with progress bars
if sys.platform == "win32":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

# Suppress HuggingFace tqdm download bars (they interfere with Gradio progress)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

from core.auth import (  # noqa: E402
    MIN_PASSWORD_LENGTH,
    get_auth_backend_name,
    get_login_message,
    get_user_storage_id,
    has_auth_backend,
    is_self_signup_enabled,
    record_signup_attempt,
    reset_signup_attempts,
    signup_locked_for,
    signup_user,
    verify_user,
)
from core.config import MAX_AUDIO_FILE_SIZE_MB  # noqa: E402
from core.paths import OUTPUT_DIR  # noqa: E402
from core.security import (  # noqa: E402
    enforce_secure_cookies,
    env_flag,
    resolve_path_within,
    validate_runtime_security_config,
)
from ui.app import create_app  # noqa: E402


CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline' 'unsafe-eval'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "font-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self';"
)

GRADIO_CSS = """
    .gradio-container { max-width: 960px !important; margin: auto; }
    #status-box textarea {
        font-size: 1.1em !important;
        font-weight: bold !important;
        background-color: #1a1a2e !important;
        border: 2px solid #e94560 !important;
        color: #eee !important;
    }
"""


def _resolve_server_name() -> str:
    return os.environ.get("LECTURE_PROCESSOR_BIND", "127.0.0.1").strip() or "127.0.0.1"


def _resolve_server_port() -> int:
    raw_port = os.environ.get("LECTURE_PROCESSOR_PORT", "7860").strip() or "7860"
    return int(raw_port)


def _is_public_share_enabled() -> bool:
    return env_flag("ENABLE_PUBLIC_SHARE")


def _signup_page(message: str = "", is_error: bool = False) -> str:
    message_html = ""
    if message:
        color = "#8b1e3f" if is_error else "#1f5d3d"
        background = "#fde7ee" if is_error else "#e7f6ec"
        message_html = (
            f"<div style='margin-bottom: 16px; padding: 12px; border-radius: 10px; "
            f"background: {background}; color: {color};'>{escape(message)}</div>"
        )

    return f"""
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Create Account</title>
  <style>
    body {{
      margin: 0;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: linear-gradient(135deg, #f5efe6, #d6e4f0);
      color: #1f2933;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
    }}
    .card {{
      width: min(460px, 100%);
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid rgba(31, 41, 51, 0.08);
      border-radius: 18px;
      box-shadow: 0 18px 50px rgba(31, 41, 51, 0.12);
      padding: 28px;
    }}
    h1 {{ margin-top: 0; margin-bottom: 8px; }}
    p {{ line-height: 1.5; }}
    label {{
      display: block;
      margin-top: 14px;
      margin-bottom: 6px;
      font-weight: 600;
    }}
    input {{
      width: 100%;
      box-sizing: border-box;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid #c9d4df;
      font-size: 15px;
    }}
    button {{
      margin-top: 18px;
      width: 100%;
      padding: 12px 14px;
      border: 0;
      border-radius: 10px;
      font-size: 16px;
      font-weight: 700;
      background: #2b6cb0;
      color: white;
      cursor: pointer;
    }}
    a {{ color: #2b6cb0; }}
  </style>
</head>
<body>
  <main class="card">
    <h1>Create Account</h1>
    <p>Create a Firebase login for the lecture processor, then return to the login page.</p>
    {message_html}
    <form method="post" action="/signup">
      <label for="display_name">Display name</label>
      <input id="display_name" name="display_name" type="text" maxlength="120" placeholder="Jane Doe">

      <label for="email">Email</label>
      <input id="email" name="email" type="email" autocomplete="email" required>

      <label for="password">Password</label>
      <input id="password" name="password" type="password" minlength="{MIN_PASSWORD_LENGTH}" autocomplete="new-password" required>

      <button type="submit">Create Account</button>
    </form>
    <p style="margin-top: 16px;"><a href="/welcome">Back to login</a></p>
  </main>
</body>
</html>
"""


def _custom_login_page(signup_enabled: bool = True) -> str:
    """Custom login page with a visible signup link."""
    signup_html = ""
    if signup_enabled:
        signup_html = """
    <div class="signup-link">
      <p>Need an account? <a href="/signup">Create one</a></p>
    </div>
"""

    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Login</title>
  <style>
    body {
      margin: 0;
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: linear-gradient(135deg, #f5efe6, #d6e4f0);
      color: #1f2933;
      min-height: 100vh;
      display: grid;
      place-items: center;
      padding: 24px;
    }
    .card {
      width: min(460px, 100%);
      background: rgba(255, 255, 255, 0.94);
      border: 1px solid rgba(31, 41, 51, 0.08);
      border-radius: 18px;
      box-shadow: 0 18px 50px rgba(31, 41, 51, 0.12);
      padding: 28px;
    }
    h1 { margin-top: 0; margin-bottom: 8px; }
    p { line-height: 1.5; }
    label {
      display: block;
      margin-top: 14px;
      margin-bottom: 6px;
      font-weight: 600;
    }
    input {
      width: 100%;
      box-sizing: border-box;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid #c9d4df;
      font-size: 15px;
    }
    button {
      margin-top: 18px;
      width: 100%;
      padding: 14px;
      background: #7c3aed;
      color: #fff;
      border: none;
      border-radius: 10px;
      font-size: 16px;
      cursor: pointer;
    }
    button:hover { background: #6d28d9; }
    .signup-link {
      margin-top: 16px;
      text-align: center;
    }
    .signup-link a {
      color: #7c3aed;
      text-decoration: underline;
      font-weight: bold;
    }
    .error {
      margin-bottom: 16px;
      padding: 12px;
      border-radius: 10px;
      background: #fde7ee;
      color: #8b1e3f;
      display: none;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Login</h1>
    <p>Sign in to access the Catalan Lecture Processor.</p>
    <div class="error" id="error-msg"></div>
    <form id="login-form">
      <label for="username">Email</label>
      <input type="email" id="username" name="username" required>
      <label for="password">Password</label>
      <input type="password" id="password" name="password" required>
      <button type="submit">Login</button>
    </form>
__SIGNUP_LINK__
  </div>
  <script>
    document.getElementById('login-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const form = e.target;
      const data = new URLSearchParams(new FormData(form));
      const resp = await fetch('/app/login', {method: 'POST', body: data,
                                          headers: {'Content-Type': 'application/x-www-form-urlencoded'}});
      if (resp.ok) {
        window.location.href = '/app';
      } else {
        const errDiv = document.getElementById('error-msg');
        errDiv.textContent = 'Invalid email or password.';
        errDiv.style.display = 'block';
      }
    });
  </script>
</body>
</html>
""".replace("__SIGNUP_LINK__", signup_html)


def _register_root_route(server_app: FastAPI, use_welcome: bool):
    @server_app.get("/", include_in_schema=False)
    async def root_redirect():
        return RedirectResponse("/welcome" if use_welcome else "/app")


def _register_welcome_route(server_app: FastAPI, signup_enabled: bool):
    @server_app.get("/welcome", response_class=HTMLResponse)
    async def custom_login():
        return HTMLResponse(_custom_login_page(signup_enabled=signup_enabled))


def _signup_client_ip(request: Request) -> str:
    # IQS reverse proxy must preserve X-Forwarded-For; the leftmost value is
    # the original client IP by standard proxy convention.
    forwarded_for = request.headers.get("x-forwarded-for", "")
    if forwarded_for.strip():
        return forwarded_for.split(",", 1)[0].strip() or "unknown"
    client = getattr(request, "client", None)
    return getattr(client, "host", None) or "unknown"


def _signup_rate_limit_page(seconds_remaining: int) -> str:
    minutes = max(1, (seconds_remaining + 59) // 60)
    return _signup_page(
        f"Too many signup attempts; try again in {minutes} minutes.",
        is_error=True,
    )


def _register_signup_routes(server_app: FastAPI):
    @server_app.get("/signup", response_class=HTMLResponse)
    async def signup_form():
        return HTMLResponse(_signup_page())

    @server_app.post("/signup", response_class=HTMLResponse)
    async def signup_submit(
        request: Request,
        email: str = Form(...),
        password: str = Form(...),
        display_name: str = Form(""),
    ):
        client_ip = _signup_client_ip(request)
        locked, seconds_remaining = signup_locked_for(client_ip)
        if locked:
            return HTMLResponse(
                _signup_rate_limit_page(seconds_remaining),
                status_code=429,
                headers={"Retry-After": str(seconds_remaining)},
            )

        record_signup_attempt(client_ip)
        try:
            signup_user(email.strip(), password, display_name.strip())
            reset_signup_attempts(client_ip)
            return RedirectResponse("/welcome", status_code=303)
        except Exception as exc:
            return HTMLResponse(_signup_page(str(exc), is_error=True), status_code=400)


def _gradio_authenticated_username(request: Request, blocks) -> str | None:
    gradio_app = getattr(blocks, "server_app", None) or getattr(blocks, "app", None)
    tokens = getattr(gradio_app, "tokens", {}) or {}
    cookie_id = getattr(gradio_app, "cookie_id", "")

    cookie_names = []
    if cookie_id:
        cookie_names.extend(
            [
                f"access-token-{cookie_id}",
                f"access-token-unsecure-{cookie_id}",
            ]
        )
    cookie_names.extend(["access-token", "access-token-unsecure"])

    for cookie_name in cookie_names:
        token = request.cookies.get(cookie_name)
        username = tokens.get(token)
        if isinstance(username, str) and username:
            return username
    return None


def _register_owner_download_route(server_app: FastAPI, blocks):
    @server_app.get("/downloads/{folder_id}/{filename:path}")
    async def owner_checked_download(folder_id: str, filename: str, request: Request):
        username = _gradio_authenticated_username(request, blocks)
        if not username:
            raise HTTPException(status_code=403, detail="Not authenticated.")

        storage_user = get_user_storage_id(username)
        try:
            file_path = resolve_path_within(OUTPUT_DIR, storage_user, folder_id, filename)
        except ValueError as exc:
            raise HTTPException(status_code=403, detail="Invalid download path.") from exc

        if not os.path.isfile(file_path):
            raise HTTPException(status_code=404, detail="Download not found.")
        return FileResponse(file_path)


def _register_security_middleware(server_app: FastAPI, server_name: str):
    @server_app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("Pragma", "no-cache")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "camera=(), microphone=(), geolocation=()",
        )
        response.headers.setdefault("Content-Security-Policy", CONTENT_SECURITY_POLICY)
        response.headers.setdefault(
            "Strict-Transport-Security",
            "max-age=31536000; includeSubDomains",
        )
        response.headers.setdefault("Cross-Origin-Opener-Policy", "same-origin")
        response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
        enforce_secure_cookies(response, server_name=server_name)
        return response


def _mount_gradio_app(
    server_app: FastAPI,
    blocks,
    *,
    auth_fn,
    auth_message: str | None,
    server_name: str,
    server_port: int,
):
    theme = gr.themes.Soft()
    mount_kwargs = {
        "path": "/app",
        "auth": auth_fn,
        "auth_message": auth_message,
        "server_name": server_name,
        "server_port": server_port,
        "max_file_size": f"{MAX_AUDIO_FILE_SIZE_MB}mb",
        "theme": theme,
        "css": GRADIO_CSS,
    }

    parameters = inspect.signature(gr.mount_gradio_app).parameters
    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    if not accepts_kwargs:
        for optional_name in ("server_name", "server_port", "theme", "css"):
            if optional_name not in parameters:
                if optional_name == "theme":
                    setattr(blocks, "theme", theme)
                if optional_name == "css":
                    setattr(blocks, "css", GRADIO_CSS)
                mount_kwargs.pop(optional_name, None)

    return gr.mount_gradio_app(server_app, blocks, **mount_kwargs)


def create_server_app(
    blocks,
    *,
    auth_fn,
    auth_message: str | None,
    server_name: str,
    server_port: int,
    enable_self_signup: bool,
) -> FastAPI:
    server_app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    _register_security_middleware(server_app, server_name=server_name)
    _register_root_route(server_app, use_welcome=enable_self_signup)
    _register_welcome_route(server_app, signup_enabled=enable_self_signup)
    if enable_self_signup:
        _register_signup_routes(server_app)
    _register_owner_download_route(server_app, blocks)

    return _mount_gradio_app(
        server_app,
        blocks,
        auth_fn=auth_fn,
        auth_message=auth_message,
        server_name=server_name,
        server_port=server_port,
    )


def _remove_stale_share_url_file():
    url_file = os.path.join(os.path.dirname(__file__), "share_url.txt")
    if os.path.isfile(url_file):
        os.remove(url_file)


def launch_desktop():
    blocks = create_app(mode="auto")
    auth_enabled = has_auth_backend()
    public_share = _is_public_share_enabled()
    server_name = _resolve_server_name()
    server_port = _resolve_server_port()

    validate_runtime_security_config(
        auth_enabled=auth_enabled,
        server_name=server_name,
        public_share=public_share,
    )

    auth_fn = verify_user if auth_enabled else None
    if auth_fn:
        logging.info("Authentication enabled (%s backend)", get_auth_backend_name())
    else:
        logging.warning("Authentication disabled by ALLOW_INSECURE_NO_AUTH=1")
    if public_share:
        logging.warning(
            "ENABLE_PUBLIC_SHARE=1 is ignored by the FastAPI-mounted runtime; "
            "use the approved reverse proxy path instead."
        )

    blocks.queue(max_size=10, default_concurrency_limit=1)
    server_app = create_server_app(
        blocks,
        auth_fn=auth_fn,
        auth_message=get_login_message(),
        server_name=server_name,
        server_port=server_port,
        enable_self_signup=is_self_signup_enabled(),
    )

    _remove_stale_share_url_file()

    import webbrowser

    browser_host = "127.0.0.1" if server_name == "0.0.0.0" else server_name
    browser_base_url = f"http://{browser_host}:{server_port}"
    if is_self_signup_enabled():
        webbrowser.open(f"{browser_base_url}/welcome")
    else:
        webbrowser.open(f"{browser_base_url}/app")

    import uvicorn

    uvicorn.run(server_app, host=server_name, port=server_port)


if __name__ == "__main__":
    launch_desktop()
