"""Shared security helpers for path handling and environment flags."""

from __future__ import annotations

import os
import re
from pathlib import Path

_SAFE_COMPONENT_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TRUE_VALUES = {"1", "true", "yes", "on"}
_LOOPBACK_BINDS = {"127.0.0.1", "localhost", "::1"}
_GRADIO_LIVE_RE = re.compile(r"https?://[^\s\"'<>]*gradio\.live[^\s\"'<>]*", re.IGNORECASE)
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_ASSIGNMENT_SECRET_RE = re.compile(
    r"\b(key|token|password)\s*=\s*([^\s&;,'\"]+)",
    re.IGNORECASE,
)
_GOOGLE_API_KEY_RE = re.compile(r"AIza[0-9A-Za-z_-]{30,}")
_HF_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{30,}")
_GENERIC_LONG_SECRET_RE = re.compile(r"[A-Za-z0-9_-]{40,}")
_SECRET_CONTEXT_RE = re.compile(r"key|token|secret|authorization", re.IGNORECASE)
_IQS_FORBIDDEN_EXTERNAL_API_KEY_VARS = (
    "GOOGLE_GENAI_API_KEY",
    "GEMINI_API_KEY",
    "HF_TOKEN",
    "HUGGINGFACE_API_KEY",
    "OPENAI_API_KEY",
)

MIN_PASSWORD_LENGTH_FLOOR = 12
PASSWORD_HASH_ITERATIONS_FLOOR = 600_000
LOGIN_RATE_LIMIT_ATTEMPTS_CEILING = 10
LOGIN_LOCKOUT_SECONDS_FLOOR = 300
SIGNUP_RATE_LIMIT_ATTEMPTS_CEILING = 10
SIGNUP_LOCKOUT_SECONDS_FLOOR = 300


def env_flag(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable."""
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in _TRUE_VALUES


def is_loopback_bind(server_name: str) -> bool:
    """Return True when the configured bind host is loopback-only."""
    return (server_name or "").strip().lower() in _LOOPBACK_BINDS


def is_iqs_mode() -> bool:
    """Return True when the fail-closed IQS hosting profile is enabled."""
    return env_flag("IQS_MODE")


def should_enforce_secure_cookie(server_name: str | None = None) -> bool:
    """Return True when cookies should carry the Secure attribute."""
    bind_host = (
        server_name
        if server_name is not None
        else os.environ.get("LECTURE_PROCESSOR_BIND", "127.0.0.1")
    )
    return is_iqs_mode() or not is_loopback_bind(bind_host)


def _cookie_has_attribute(parts: list[str], attribute: str) -> bool:
    attribute = attribute.lower()
    return any(part.split("=", 1)[0].strip().lower() == attribute for part in parts[1:])


def _cookie_with_attribute(cookie_header: str, attribute: str) -> str:
    parts = [part.strip() for part in cookie_header.split(";")]
    if _cookie_has_attribute(parts, attribute.split("=", 1)[0]):
        return cookie_header
    return f"{cookie_header.rstrip()}; {attribute}"


def enforce_secure_cookies(response, server_name: str | None = None):
    """Ensure outbound Set-Cookie headers meet the app cookie policy."""
    secure_required = should_enforce_secure_cookie(server_name)
    rewritten_headers = []
    for key, value in response.raw_headers:
        if key.lower() != b"set-cookie":
            rewritten_headers.append((key, value))
            continue

        cookie_header = value.decode("latin-1")
        cookie_header = _cookie_with_attribute(cookie_header, "HttpOnly")
        cookie_header = _cookie_with_attribute(cookie_header, "SameSite=Lax")
        if secure_required:
            cookie_header = _cookie_with_attribute(cookie_header, "Secure")
        rewritten_headers.append((key, cookie_header.encode("latin-1")))

    response.raw_headers = rewritten_headers
    return response


def validate_log_dir(iqs_mode: bool) -> str:
    """Return a writable log directory, failing closed in IQS mode."""
    configured = os.environ.get("LECTURE_LOG_DIR", "").strip()
    if configured:
        log_dir = Path(configured).expanduser().resolve(strict=False)
    elif iqs_mode:
        raise RuntimeError("LECTURE_LOG_DIR must be set when IQS_MODE=1.")
    else:
        log_dir = Path.home().joinpath(".cache", "lecture-processor", "logs")

    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        probe_path = log_dir / ".write-test"
        probe_path.write_text("ok", encoding="utf-8")
        probe_path.unlink(missing_ok=True)
    except OSError as exc:
        raise RuntimeError(f"LECTURE_LOG_DIR is not writable: {log_dir}") from exc

    return str(log_dir)


def redact_secrets(text: str) -> str:
    """Redact credentials, public tunnel URLs, and token-shaped secrets."""
    redacted_lines = []
    for line in str(text).splitlines(keepends=True):
        line = _GRADIO_LIVE_RE.sub("[REDACTED_GRADIO_LIVE_URL]", line)
        line = _BEARER_RE.sub("Bearer [REDACTED]", line)
        line = _ASSIGNMENT_SECRET_RE.sub(lambda m: f"{m.group(1)}=[REDACTED]", line)
        line = _GOOGLE_API_KEY_RE.sub("[REDACTED_GOOGLE_API_KEY]", line)
        line = _HF_TOKEN_RE.sub("[REDACTED_HF_TOKEN]", line)
        if _SECRET_CONTEXT_RE.search(line):
            line = _GENERIC_LONG_SECRET_RE.sub("[REDACTED_TOKEN]", line)
        redacted_lines.append(line)
    return "".join(redacted_lines)


def forbidden_external_api_keys_in_iqs_mode() -> list[str]:
    """Return cloud API key env vars that are set and forbidden in IQS mode."""
    return [
        env_var
        for env_var in _IQS_FORBIDDEN_EXTERNAL_API_KEY_VARS
        if os.environ.get(env_var, "").strip()
    ]


def _require_int_env(name: str, default: int) -> int:
    raw_value = os.environ.get(name, str(default)).strip()
    try:
        return int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer.") from exc


def _require_env(name: str):
    if not os.environ.get(name, "").strip():
        raise RuntimeError(f"{name} must be set when IQS_MODE=1.")


def validate_runtime_security_config(
    *,
    auth_enabled: bool,
    server_name: str,
    public_share: bool,
):
    """Fail closed for unsafe hosting and password/rate-limit settings."""
    if not auth_enabled and not env_flag("ALLOW_INSECURE_NO_AUTH"):
        raise RuntimeError(
            "No enabled authentication backend is configured. "
            "Set FIREBASE_WEB_API_KEY for Firebase auth or enable JSON auth with "
            "ENABLE_LOCAL_JSON_AUTH=1. For local development only, set "
            "ALLOW_INSECURE_NO_AUTH=1."
        )

    if env_flag("ALLOW_INSECURE_NO_AUTH") and not is_loopback_bind(server_name):
        raise RuntimeError(
            "ALLOW_INSECURE_NO_AUTH=1 requires LECTURE_PROCESSOR_BIND to be "
            "127.0.0.1 or localhost."
        )

    if public_share and not auth_enabled:
        raise RuntimeError("Refusing to enable public sharing without authentication.")

    min_password_length = _require_int_env("MIN_PASSWORD_LENGTH", MIN_PASSWORD_LENGTH_FLOOR)
    if min_password_length < MIN_PASSWORD_LENGTH_FLOOR:
        raise RuntimeError("MIN_PASSWORD_LENGTH must be at least 12.")

    password_iterations = _require_int_env(
        "PASSWORD_HASH_ITERATIONS",
        PASSWORD_HASH_ITERATIONS_FLOOR,
    )
    if password_iterations < PASSWORD_HASH_ITERATIONS_FLOOR:
        raise RuntimeError("PASSWORD_HASH_ITERATIONS must be at least 600000.")

    login_attempts = _require_int_env("LOGIN_RATE_LIMIT_ATTEMPTS", 5)
    if login_attempts > LOGIN_RATE_LIMIT_ATTEMPTS_CEILING:
        raise RuntimeError("LOGIN_RATE_LIMIT_ATTEMPTS must be 10 or lower.")

    lockout_seconds = _require_int_env("LOGIN_LOCKOUT_SECONDS", 900)
    if lockout_seconds < LOGIN_LOCKOUT_SECONDS_FLOOR:
        raise RuntimeError("LOGIN_LOCKOUT_SECONDS must be at least 300.")

    signup_attempts = _require_int_env("SIGNUP_RATE_LIMIT_ATTEMPTS", 5)
    if signup_attempts > SIGNUP_RATE_LIMIT_ATTEMPTS_CEILING:
        raise RuntimeError("SIGNUP_RATE_LIMIT_ATTEMPTS must be 10 or lower.")

    signup_lockout_seconds = _require_int_env("SIGNUP_LOCKOUT_SECONDS", 900)
    if signup_lockout_seconds < SIGNUP_LOCKOUT_SECONDS_FLOOR:
        raise RuntimeError("SIGNUP_LOCKOUT_SECONDS must be at least 300.")

    if not is_iqs_mode():
        return

    if not auth_enabled:
        raise RuntimeError("IQS_MODE=1 requires an enabled authentication backend.")
    if not is_loopback_bind(server_name):
        raise RuntimeError(
            "IQS_MODE=1 requires LECTURE_PROCESSOR_BIND to be 127.0.0.1 or localhost."
        )
    if public_share or env_flag("ENABLE_PUBLIC_SHARE"):
        raise RuntimeError("IQS_MODE=1 forbids ENABLE_PUBLIC_SHARE=1.")
    if env_flag("ALLOW_INSECURE_NO_AUTH"):
        raise RuntimeError("IQS_MODE=1 forbids ALLOW_INSECURE_NO_AUTH=1.")
    if env_flag("ENABLE_SELF_SIGNUP"):
        raise RuntimeError("IQS_MODE=1 forbids ENABLE_SELF_SIGNUP=1.")
    if env_flag("ENABLE_LOCAL_JSON_AUTH"):
        raise RuntimeError("IQS_MODE=1 forbids ENABLE_LOCAL_JSON_AUTH=1.")

    # IQS mode forbids cloud LLM keys at the process level so transcript
    # content cannot leave the host.
    forbidden_external_keys = forbidden_external_api_keys_in_iqs_mode()
    if forbidden_external_keys:
        names = ", ".join(sorted(forbidden_external_keys))
        raise RuntimeError(
            redact_secrets(f"IQS_MODE=1 forbids external API key env vars: {names}.")
        )

    _require_env("LECTURE_OUTPUT_DIR")
    _require_env("LECTURE_LOG_DIR")
    _require_env("ALLOWED_EMAILS")


def sanitize_storage_component(value: str | None, fallback: str = "item") -> str:
    """Return a filesystem-safe path component."""
    raw_value = (value or "").strip()
    raw_segments = [seg for seg in re.split(r"[\\/]+", raw_value) if seg and seg not in {".", ".."}]
    if not raw_segments and raw_value:
        raw_segments = [raw_value]

    cleaned_segments = []
    for segment in raw_segments:
        cleaned = _SAFE_COMPONENT_RE.sub("_", segment).strip("._-")
        if cleaned:
            cleaned_segments.append(cleaned)

    cleaned = "_".join(cleaned_segments)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return cleaned or fallback


def require_storage_user(username: str | None) -> str:
    """Return a non-empty storage user or reject anonymous storage access."""
    username = (username or "").strip()
    if not username:
        raise PermissionError("Authenticated user is required for storage access.")
    return username


def resolve_path_within(base_dir: str, *parts: str) -> str:
    """Resolve a child path and reject attempts to escape the base directory."""
    base_path = Path(base_dir).resolve(strict=False)
    candidate = base_path.joinpath(*parts).resolve(strict=False)
    if os.path.commonpath([str(base_path), str(candidate)]) != str(base_path):
        raise ValueError("Resolved path escapes the configured base directory")
    return str(candidate)
