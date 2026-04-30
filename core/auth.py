"""Authentication helpers for the Catalan Lecture Processor."""

import base64
import binascii
import hashlib
import json
import logging
import os
import time
import secrets
from functools import lru_cache

import requests
from core.security import env_flag, sanitize_storage_component

logger = logging.getLogger(__name__)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTH_DIR = os.path.join(PROJECT_ROOT, "auth")
USERS_FILE = os.path.join(AUTH_DIR, "users.json")

_FIREBASE_USER_CACHE: dict[str, dict[str, str | float]] = {}
_FIREBASE_ADMIN_ERROR_LOGGED = False
_FAILED_LOGIN_ATTEMPTS: dict[str, list[float]] = {}
_LOGIN_LOCKOUT_UNTIL: dict[str, float] = {}
_SIGNUP_ATTEMPTS: dict[str, list[float]] = {}
_SIGNUP_LOCKOUT_UNTIL: dict[str, float] = {}

AUTH_USERS_FILE_ENV_VAR = "AUTH_USERS_FILE"
JSON_AUTH_ENV_VAR = "ENABLE_LOCAL_JSON_AUTH"
SELF_SIGNUP_ENV_VAR = "ENABLE_SELF_SIGNUP"
PASSWORD_HASH_ITERATIONS = int(os.environ.get("PASSWORD_HASH_ITERATIONS", "600000"))
MIN_PASSWORD_LENGTH = int(os.environ.get("MIN_PASSWORD_LENGTH", "12"))
MAX_USERNAME_LENGTH = 254
MAX_DISPLAY_NAME_LENGTH = 120
FIREBASE_USER_CACHE_TTL_SECONDS = int(os.environ.get("FIREBASE_USER_CACHE_TTL_SECONDS", "900"))
LOGIN_RATE_LIMIT_ATTEMPTS = int(os.environ.get("LOGIN_RATE_LIMIT_ATTEMPTS", "5"))
LOGIN_RATE_LIMIT_WINDOW_SECONDS = int(os.environ.get("LOGIN_RATE_LIMIT_WINDOW_SECONDS", "900"))
LOGIN_LOCKOUT_SECONDS = int(os.environ.get("LOGIN_LOCKOUT_SECONDS", "900"))
SIGNUP_RATE_LIMIT_ATTEMPTS = int(os.environ.get("SIGNUP_RATE_LIMIT_ATTEMPTS", "5"))
SIGNUP_LOCKOUT_SECONDS = int(os.environ.get("SIGNUP_LOCKOUT_SECONDS", "900"))

# Email allowlist for signup/login. Set ALLOWED_EMAILS env var
# (comma-separated); real user addresses do not belong in source defaults.
_DEFAULT_ALLOWED_EMAILS: set[str] = set()


def _get_allowed_emails() -> set[str] | None:
    """Return the set of allowed emails, or None if unrestricted."""
    env = os.environ.get("ALLOWED_EMAILS", "").strip()
    if env:
        return {e.strip().lower() for e in env.split(",") if e.strip()}
    return _DEFAULT_ALLOWED_EMAILS


def is_email_allowed(email: str) -> bool:
    """Check if an email is in the allowlist."""
    allowed = _get_allowed_emails()
    if allowed is None:
        return True
    return email.strip().lower() in allowed


def _should_enforce_email_allowlist(username: str) -> bool:
    return _get_allowed_emails() is not None


class FirebaseAuthError(RuntimeError):
    """Raised when Firebase Authentication returns an error."""


def _normalize_username(username: str) -> str:
    return (username or "").strip()


def _normalize_rate_limit_key(username: str) -> str:
    normalized = _normalize_username(username).lower()
    return normalized or "<empty>"


def _normalize_signup_ip(ip: str) -> str:
    normalized = (ip or "").strip().lower()
    if not normalized or normalized == "unknown":
        return "unknown"
    return normalized


def _validate_username(username: str):
    if not username:
        raise FirebaseAuthError("Username is required.")
    if len(username) > MAX_USERNAME_LENGTH:
        raise FirebaseAuthError("Username is too long.")


def _validate_display_name(name: str):
    if len((name or "").strip()) > MAX_DISPLAY_NAME_LENGTH:
        raise FirebaseAuthError(
            f"Display name must be at most {MAX_DISPLAY_NAME_LENGTH} characters."
        )


def _validate_password(password: str):
    password = password or ""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise FirebaseAuthError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )
    if len(password) > 1024:
        raise FirebaseAuthError("Password is too long.")


def _prune_failed_attempts(key: str, now: float):
    recent = [
        ts for ts in _FAILED_LOGIN_ATTEMPTS.get(key, [])
        if now - ts <= LOGIN_RATE_LIMIT_WINDOW_SECONDS
    ]
    if recent:
        _FAILED_LOGIN_ATTEMPTS[key] = recent
    else:
        _FAILED_LOGIN_ATTEMPTS.pop(key, None)


def _is_login_rate_limited(username: str) -> bool:
    key = _normalize_rate_limit_key(username)
    now = time.time()
    locked_until = _LOGIN_LOCKOUT_UNTIL.get(key, 0.0)
    if locked_until > now:
        return True
    if locked_until:
        _LOGIN_LOCKOUT_UNTIL.pop(key, None)
    _prune_failed_attempts(key, now)
    return False


def _record_failed_login(username: str):
    key = _normalize_rate_limit_key(username)
    now = time.time()
    _prune_failed_attempts(key, now)
    attempts = _FAILED_LOGIN_ATTEMPTS.setdefault(key, [])
    attempts.append(now)
    if len(attempts) >= LOGIN_RATE_LIMIT_ATTEMPTS:
        _LOGIN_LOCKOUT_UNTIL[key] = now + LOGIN_LOCKOUT_SECONDS
        _FAILED_LOGIN_ATTEMPTS.pop(key, None)


def _clear_failed_login(username: str):
    key = _normalize_rate_limit_key(username)
    _FAILED_LOGIN_ATTEMPTS.pop(key, None)
    _LOGIN_LOCKOUT_UNTIL.pop(key, None)


def _prune_signup_attempts(key: str, now: float):
    recent = [
        ts for ts in _SIGNUP_ATTEMPTS.get(key, [])
        if now - ts <= SIGNUP_LOCKOUT_SECONDS
    ]
    if recent:
        _SIGNUP_ATTEMPTS[key] = recent
    else:
        _SIGNUP_ATTEMPTS.pop(key, None)


def signup_locked_for(ip: str) -> tuple[bool, int]:
    """Return whether the signup bucket is locked and seconds remaining."""
    key = _normalize_signup_ip(ip)
    now = time.time()
    locked_until = _SIGNUP_LOCKOUT_UNTIL.get(key, 0.0)
    if locked_until > now:
        return True, max(1, int(locked_until - now))
    if locked_until:
        _SIGNUP_LOCKOUT_UNTIL.pop(key, None)
    _prune_signup_attempts(key, now)
    return False, 0


def record_signup_attempt(ip: str) -> None:
    """Record a signup attempt for per-IP throttling."""
    key = _normalize_signup_ip(ip)
    now = time.time()
    _prune_signup_attempts(key, now)
    attempts = _SIGNUP_ATTEMPTS.setdefault(key, [])
    attempts.append(now)
    if len(attempts) > SIGNUP_RATE_LIMIT_ATTEMPTS:
        _SIGNUP_LOCKOUT_UNTIL[key] = now + SIGNUP_LOCKOUT_SECONDS
        _SIGNUP_ATTEMPTS.pop(key, None)


def reset_signup_attempts(ip: str) -> None:
    """Clear signup throttling state after a successful signup."""
    key = _normalize_signup_ip(ip)
    _SIGNUP_ATTEMPTS.pop(key, None)
    _SIGNUP_LOCKOUT_UNTIL.pop(key, None)


def get_users_file() -> str:
    """Return the JSON auth file path, honoring AUTH_USERS_FILE when set."""
    override = os.environ.get(AUTH_USERS_FILE_ENV_VAR, "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return USERS_FILE


def _require_auth_users_file() -> str:
    users_file = os.environ.get(AUTH_USERS_FILE_ENV_VAR, "").strip()
    if not users_file:
        raise FirebaseAuthError(
            "AUTH_USERS_FILE must be set to use local JSON auth outside IQS mode."
        )
    return os.path.abspath(os.path.expanduser(users_file))


def _load_users() -> dict:
    """Load users from JSON file."""
    users_file = get_users_file()
    if not os.path.isfile(users_file):
        return {}
    with open(users_file, "r", encoding="utf-8") as f:
        return json.load(f)


def _save_users(users: dict):
    """Write users dict to JSON file."""
    users_file = _require_auth_users_file()
    os.makedirs(os.path.dirname(users_file), exist_ok=True)
    with open(users_file, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


def hash_password(
    password: str,
    salt: str = None,
    iterations: int = PASSWORD_HASH_ITERATIONS,
) -> tuple[str, str, int]:
    """Hash a password with PBKDF2-SHA256."""
    if salt is None:
        salt = secrets.token_hex(16)
    pw_hash = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations=iterations)
    return pw_hash.hex(), salt, iterations


def _require_password_iterations(iterations: int | str | None) -> int:
    if iterations is None:
        raise FirebaseAuthError("Stored password record is missing iterations.")
    try:
        iteration_count = int(iterations)
    except (TypeError, ValueError) as exc:
        raise FirebaseAuthError("Stored password iterations are invalid.") from exc
    if iteration_count <= 0:
        raise FirebaseAuthError("Stored password iterations are invalid.")
    return iteration_count


def verify_password(
    password: str,
    stored_hash: str,
    salt: str,
    iterations: int | str | None = None,
) -> bool:
    """Check a password against stored hash + salt."""
    iteration_count = _require_password_iterations(iterations)
    pw_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        iterations=iteration_count,
    )
    return secrets.compare_digest(pw_hash.hex(), stored_hash)


def _resolve_firebase_web_api_key() -> str | None:
    for env_var in ("FIREBASE_WEB_API_KEY", "FIREBASE_API_KEY"):
        value = os.environ.get(env_var)
        if value and value.strip():
            return value.strip()
    return None


def is_firebase_auth_enabled() -> bool:
    """Return True when Firebase email/password auth is configured."""
    return _resolve_firebase_web_api_key() is not None


def is_json_auth_enabled() -> bool:
    """Return True when local JSON auth is explicitly enabled and configured."""
    return (
        env_flag(JSON_AUTH_ENV_VAR)
        and bool(os.environ.get(AUTH_USERS_FILE_ENV_VAR, "").strip())
        and os.path.isfile(get_users_file())
    )


def is_self_signup_enabled() -> bool:
    """Return True when Firebase signup should be exposed to end users."""
    return is_firebase_auth_enabled() and env_flag(SELF_SIGNUP_ENV_VAR)


def has_auth_backend() -> bool:
    """Return True when either Firebase or JSON auth is available."""
    return is_firebase_auth_enabled() or is_json_auth_enabled()


def get_auth_backend_name() -> str:
    """Return the active auth backend name."""
    if is_firebase_auth_enabled():
        return "firebase"
    if is_json_auth_enabled():
        return "json"
    return "none"


def get_login_message() -> str | None:
    """Optional HTML shown on the Gradio login screen."""
    if is_self_signup_enabled():
        return "Need an account? Click the button below."
    return None


def _firebase_endpoint(action: str) -> str:
    api_key = _resolve_firebase_web_api_key()
    if not api_key:
        raise FirebaseAuthError("Firebase web API key is not configured")
    return f"https://identitytoolkit.googleapis.com/v1/accounts:{action}?key={api_key}"


def _firebase_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or "Unknown Firebase Authentication error"

    message = payload.get("error", {}).get("message")
    friendly_messages = {
        "EMAIL_EXISTS": "An account with that email already exists.",
        "EMAIL_NOT_FOUND": "No account was found for that email address.",
        "INVALID_PASSWORD": "The password is incorrect.",
        "INVALID_LOGIN_CREDENTIALS": "The email or password is incorrect.",
        "WEAK_PASSWORD : Password should be at least 6 characters": (
            "Password must be at least 6 characters long."
        ),
        "MISSING_PASSWORD": "Password is required.",
        "INVALID_EMAIL": "Please enter a valid email address.",
    }
    return friendly_messages.get(message, message or "Unknown Firebase Authentication error")


def _firebase_request(action: str, payload: dict) -> dict:
    response = requests.post(
        _firebase_endpoint(action),
        json=payload,
        timeout=15,
    )
    if response.status_code >= 400:
        raise FirebaseAuthError(_firebase_error_message(response))
    return response.json()


def _decode_jwt_payload_unverified(token: str) -> dict:
    """Decode a JWT payload without signature verification."""
    if not isinstance(token, str):
        raise FirebaseAuthError("Firebase login did not return a valid ID token.")
    parts = token.split(".")
    if len(parts) < 2:
        raise FirebaseAuthError("Firebase ID token is malformed.")

    payload = parts[1]
    payload += "=" * (-len(payload) % 4)
    try:
        raw_payload = base64.urlsafe_b64decode(payload.encode("ascii"))
        decoded = json.loads(raw_payload.decode("utf-8"))
    except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
        raise FirebaseAuthError("Firebase ID token is malformed.") from exc

    if not isinstance(decoded, dict):
        raise FirebaseAuthError("Firebase ID token payload is malformed.")
    return decoded


def _require_verified_firebase_email(login_data: dict):
    token = login_data.get("idToken")
    if not token:
        raise FirebaseAuthError("Firebase login did not return an ID token.")
    token_payload = _decode_jwt_payload_unverified(token)
    if token_payload.get("email_verified") is not True:
        raise FirebaseAuthError("Email address must be verified before login.")


def _cache_firebase_user(email: str, uid: str | None = None, name: str | None = None):
    normalized_email = _normalize_username(email)
    _FIREBASE_USER_CACHE[normalized_email] = {
        "uid": uid or "",
        "name": name or normalized_email,
        "expires_at": time.time() + FIREBASE_USER_CACHE_TTL_SECONDS,
    }


def _get_cached_firebase_user(email: str) -> dict[str, str | float] | None:
    normalized_email = _normalize_username(email)
    cached = _FIREBASE_USER_CACHE.get(normalized_email)
    if not cached:
        return None
    expires_at = float(cached.get("expires_at") or 0)
    if expires_at > time.time():
        return cached
    _FIREBASE_USER_CACHE.pop(normalized_email, None)
    return None


def _resolve_service_account_source() -> tuple[str | None, dict | None]:
    raw_json = os.environ.get("FIREBASE_SERVICE_ACCOUNT_JSON")
    if raw_json and raw_json.strip():
        return None, json.loads(raw_json)

    for env_var in ("FIREBASE_SERVICE_ACCOUNT_FILE", "GOOGLE_APPLICATION_CREDENTIALS"):
        file_path = os.environ.get(env_var)
        if file_path and file_path.strip():
            return file_path.strip(), None

    return None, None


@lru_cache(maxsize=1)
def _get_firebase_admin_auth():
    global _FIREBASE_ADMIN_ERROR_LOGGED

    try:
        import firebase_admin
        from firebase_admin import auth as admin_auth
        from firebase_admin import credentials
    except ImportError:
        if is_firebase_auth_enabled() and not _FIREBASE_ADMIN_ERROR_LOGGED:
            logger.warning(
                "firebase-admin is not installed; admin operations and UID lookups may be limited"
            )
            _FIREBASE_ADMIN_ERROR_LOGGED = True
        return None

    if firebase_admin._apps:
        return admin_auth

    file_path, raw_json = _resolve_service_account_source()
    if raw_json:
        cred = credentials.Certificate(raw_json)
    elif file_path:
        cred = credentials.Certificate(file_path)
    else:
        return None

    try:
        firebase_admin.initialize_app(cred)
        return admin_auth
    except Exception as exc:
        if not _FIREBASE_ADMIN_ERROR_LOGGED:
            logger.warning("Firebase Admin SDK initialization failed: %s", exc)
            _FIREBASE_ADMIN_ERROR_LOGGED = True
        return None


def get_user_storage_id(username: str) -> str:
    """Return the folder-safe user identifier for storing outputs."""
    if not username:
        return ""

    normalized_username = _normalize_username(username)

    if not is_firebase_auth_enabled():
        return sanitize_storage_component(normalized_username, fallback="user")

    cached = _get_cached_firebase_user(normalized_username)
    if cached and cached.get("uid"):
        return sanitize_storage_component(cached["uid"], fallback="user")

    admin_auth = _get_firebase_admin_auth()
    if admin_auth is not None:
        try:
            user = admin_auth.get_user_by_email(normalized_username)
            _cache_firebase_user(normalized_username, uid=user.uid, name=user.display_name)
            return sanitize_storage_component(user.uid, fallback="user")
        except Exception as exc:
            logger.warning("Firebase UID lookup failed for %s: %s", normalized_username, exc)

    return sanitize_storage_component(
        normalized_username.replace("@", "_at_"),
        fallback="user",
    )


def verify_user(username: str, password: str) -> bool:
    """Validate login credentials for Gradio auth."""
    username = _normalize_username(username)
    if _is_login_rate_limited(username):
        logger.warning("Login rate limited for %s", username or "<empty>")
        return False
    if not username or not password:
        _record_failed_login(username)
        return False
    if _should_enforce_email_allowlist(username) and not is_email_allowed(username):
        logger.info("Login rejected for %s: not in allowlist", username)
        _record_failed_login(username)
        return False
    if is_firebase_auth_enabled():
        try:
            data = _firebase_request(
                "signInWithPassword",
                {
                    "email": username,
                    "password": password,
                    "returnSecureToken": True,
                },
            )
            _require_verified_firebase_email(data)
            _cache_firebase_user(
                username,
                uid=data.get("localId"),
                name=data.get("displayName") or username,
            )
            _clear_failed_login(username)
            return True
        except FirebaseAuthError as exc:
            logger.info("Firebase login rejected for %s: %s", username, exc)
            _record_failed_login(username)
            return False
        except Exception as exc:
            logger.warning("Firebase login failed for %s: %s", username, exc)
            _record_failed_login(username)
            return False

    if not is_json_auth_enabled():
        logger.warning(
            "JSON auth file exists but %s is not enabled; refusing local password login",
            JSON_AUTH_ENV_VAR,
        )
        _record_failed_login(username)
        return False

    users = _load_users()
    user = users.get(username)
    if not user:
        _record_failed_login(username)
        return False
    try:
        is_valid = verify_password(
            password,
            user["password_hash"],
            user["salt"],
            user.get("iterations"),
        )
    except FirebaseAuthError as exc:
        logger.warning("Invalid JSON password record for %s: %s", username, exc)
        _record_failed_login(username)
        return False
    if not is_valid:
        _record_failed_login(username)
        return False

    _clear_failed_login(username)

    current_iterations = _require_password_iterations(user.get("iterations"))
    if current_iterations < PASSWORD_HASH_ITERATIONS:
        pw_hash, salt, iterations = hash_password(password)
        user["password_hash"] = pw_hash
        user["salt"] = salt
        user["iterations"] = iterations
        users[username] = user
        _save_users(users)
        logger.info("Upgraded password hash iterations for %s", username)

    return True


def signup_user(username: str, password: str, name: str = "") -> dict:
    """Create a self-service user account."""
    username = _normalize_username(username)
    name = (name or "").strip()
    _validate_username(username)
    _validate_display_name(name)
    _validate_password(password)
    if _should_enforce_email_allowlist(username) and not is_email_allowed(username):
        raise FirebaseAuthError("This email is not authorized to use this service.")
    if is_firebase_auth_enabled():
        data = _firebase_request(
            "signUp",
            {
                "email": username,
                "password": password,
                "returnSecureToken": True,
            },
        )
        uid = data.get("localId")
        display_name = name.strip()
        if display_name:
            try:
                update = _firebase_request(
                    "update",
                    {
                        "idToken": data["idToken"],
                        "displayName": display_name,
                        "returnSecureToken": True,
                    },
                )
                display_name = update.get("displayName") or display_name
            except FirebaseAuthError as exc:
                logger.warning("Firebase display name update failed for %s: %s", username, exc)
        else:
            display_name = username

        _cache_firebase_user(username, uid=uid, name=display_name)
        return {
            "username": username,
            "uid": uid,
            "name": display_name,
        }

    if not add_user(username, password, name):
        raise FirebaseAuthError(f"User '{username}' already exists")
    return {
        "username": username,
        "uid": username,
        "name": name or username,
    }


def add_user(username: str, password: str, name: str = "") -> bool:
    """Create a new user via Firebase Admin when available, else JSON fallback."""
    username = _normalize_username(username)
    name = (name or "").strip()
    _validate_username(username)
    _validate_display_name(name)
    _validate_password(password)
    if is_firebase_auth_enabled():
        admin_auth = _get_firebase_admin_auth()
        if admin_auth is None:
            raise FirebaseAuthError(
                "Firebase Admin SDK is not configured. Set FIREBASE_SERVICE_ACCOUNT_FILE "
                "or FIREBASE_SERVICE_ACCOUNT_JSON."
            )
        try:
            user = admin_auth.create_user(
                email=username,
                password=password,
                display_name=name or None,
            )
            _cache_firebase_user(username, uid=user.uid, name=user.display_name or username)
            logger.info("Firebase user created: %s", username)
            return True
        except Exception as exc:
            logger.info("Firebase user creation failed for %s: %s", username, exc)
            return False

    users = _load_users()
    if username in users:
        return False
    pw_hash, salt, iterations = hash_password(password)
    users[username] = {
        "name": name or username,
        "password_hash": pw_hash,
        "salt": salt,
        "iterations": iterations,
    }
    _save_users(users)
    logger.info("User created: %s", username)
    return True


def remove_user(username: str) -> bool:
    """Delete a user via Firebase Admin when available, else JSON fallback."""
    username = _normalize_username(username)
    if is_firebase_auth_enabled():
        admin_auth = _get_firebase_admin_auth()
        if admin_auth is None:
            raise FirebaseAuthError(
                "Firebase Admin SDK is not configured. Set FIREBASE_SERVICE_ACCOUNT_FILE "
                "or FIREBASE_SERVICE_ACCOUNT_JSON."
            )
        try:
            user = admin_auth.get_user_by_email(username)
            admin_auth.delete_user(user.uid)
            _FIREBASE_USER_CACHE.pop(username, None)
            logger.info("Firebase user removed: %s", username)
            return True
        except Exception as exc:
            logger.info("Firebase user removal failed for %s: %s", username, exc)
            return False

    users = _load_users()
    if username not in users:
        return False
    del users[username]
    _save_users(users)
    logger.info("User removed: %s", username)
    return True


def reset_password(username: str, password: str) -> bool:
    """Reset a user's password."""
    username = _normalize_username(username)
    _validate_username(username)
    _validate_password(password)
    if is_firebase_auth_enabled():
        admin_auth = _get_firebase_admin_auth()
        if admin_auth is None:
            raise FirebaseAuthError(
                "Firebase Admin SDK is not configured. Set FIREBASE_SERVICE_ACCOUNT_FILE "
                "or FIREBASE_SERVICE_ACCOUNT_JSON."
            )
        try:
            user = admin_auth.get_user_by_email(username)
            admin_auth.update_user(user.uid, password=password)
            logger.info("Firebase password reset for: %s", username)
            return True
        except Exception as exc:
            logger.info("Firebase password reset failed for %s: %s", username, exc)
            return False

    users = _load_users()
    if username not in users:
        return False
    pw_hash, salt, iterations = hash_password(password)
    users[username]["password_hash"] = pw_hash
    users[username]["salt"] = salt
    users[username]["iterations"] = iterations
    _save_users(users)
    logger.info("Password reset for: %s", username)
    return True


def list_users() -> list[dict]:
    """Return a list of users without secrets."""
    if is_firebase_auth_enabled():
        admin_auth = _get_firebase_admin_auth()
        if admin_auth is None:
            raise FirebaseAuthError(
                "Firebase Admin SDK is not configured. Set FIREBASE_SERVICE_ACCOUNT_FILE "
                "or FIREBASE_SERVICE_ACCOUNT_JSON."
            )
        users = []
        for user in admin_auth.list_users().iterate_all():
            users.append(
                {
                    "username": user.email or user.uid,
                    "name": user.display_name or user.email or user.uid,
                    "uid": user.uid,
                }
            )
        users.sort(key=lambda item: item["username"])
        return users

    users = _load_users()
    return [
        {"username": uname, "name": data.get("name", uname)}
        for uname, data in users.items()
    ]
