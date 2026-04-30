"""Watchdog for the Catalan Lecture Processor.

Run in a separate terminal:
    conda run -n catalan-lecture python watchdog.py

Or use --once to check once for Task Scheduler:
    conda run -n catalan-lecture python watchdog.py --once
"""

from __future__ import annotations

import argparse
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from datetime import datetime

from core.security import (
    env_flag,
    is_iqs_mode,
    redact_secrets,
    validate_log_dir,
    validate_runtime_security_config,
)

URL = os.environ.get("LECTURE_PROCESSOR_HEALTH_URL", "http://127.0.0.1:7860/")
CHECK_INTERVAL = 60
FAIL_THRESHOLD = 3
RESTART_COOLDOWN = 180
MAX_FAILED_RESTARTS = 5
RESTART_WINDOW_SECONDS = 30 * 60
APP_LOG_KEEP = 10
APP_LOG_PREFIX = "app-"
WATCHDOG_LOG_MAX_BYTES = 50 * 1024 * 1024
WATCHDOG_LOG_BACKUPS = 5
IMPORT_CHECK_TIMEOUT_SECONDS = 60

PROJECT_DIR = Path(__file__).resolve().parent
RUN_SCRIPT = PROJECT_DIR / "run_desktop.py"
CONDA_ENV = os.environ.get("LECTURE_CONDA_ENV", "catalan-lecture")

_UNSAFE_IQS_FLAGS = (
    "ALLOW_INSECURE_NO_AUTH",
    "ENABLE_PUBLIC_SHARE",
    "ENABLE_SELF_SIGNUP",
    "ENABLE_LOCAL_JSON_AUTH",
)

_LAUNCH_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "USERPROFILE",
    "TEMP",
    "TMP",
    "IQS_MODE",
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
)

log = logging.getLogger("watchdog")
log.addFilter(lambda record: _redact_record(record))
_logging_configured = False


class PreflightError(RuntimeError):
    """Raised when watchdog must refuse a relaunch."""


class RedactionFilter(logging.Filter):
    """Redact sensitive values before records reach handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        return _redact_record(record)


class RestartBackoff:
    """Track failed restart attempts inside a rolling window."""

    def __init__(
        self,
        *,
        max_failures: int = MAX_FAILED_RESTARTS,
        window_seconds: int = RESTART_WINDOW_SECONDS,
    ):
        self.max_failures = max_failures
        self.window_seconds = window_seconds
        self.failures: list[float] = []

    def record_failure(self, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        cutoff = now - self.window_seconds
        self.failures = [ts for ts in self.failures if ts >= cutoff]
        self.failures.append(now)
        return len(self.failures) >= self.max_failures

    def reset(self):
        self.failures.clear()


restart_backoff = RestartBackoff()


def _redact_record(record: logging.LogRecord) -> bool:
    record.msg = redact_secrets(record.getMessage())
    record.args = ()
    return True


def _redact(line: str) -> str:
    return redact_secrets(line)


def configure_logging(log_dir: str | None = None) -> str:
    """Configure redacted rotating watchdog logging."""
    global _logging_configured
    resolved_log_dir = log_dir or validate_log_dir(is_iqs_mode())
    if _logging_configured:
        return resolved_log_dir

    Path(resolved_log_dir).mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    redaction_filter = RedactionFilter()

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redaction_filter)

    file_handler = RotatingFileHandler(
        Path(resolved_log_dir) / "watchdog.log",
        maxBytes=WATCHDOG_LOG_MAX_BYTES,
        backupCount=WATCHDOG_LOG_BACKUPS,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(redaction_filter)

    log.addHandler(stream_handler)
    log.addHandler(file_handler)
    log.propagate = False
    _logging_configured = True
    if not is_iqs_mode() and not os.environ.get("LECTURE_LOG_DIR", "").strip():
        log.warning(
            "LECTURE_LOG_DIR is unset outside IQS mode; using %s",
            resolved_log_dir,
        )
    return resolved_log_dir


def notify_windows(title, message):
    """Show a Windows toast notification via PowerShell."""
    ps_script = f"""
    [Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
    [Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
    $template = @"
    <toast>
        <visual><binding template="ToastText02">
            <text id="1">{title}</text>
            <text id="2">{message}</text>
        </binding></visual>
        <audio src="ms-winsoundevent:Notification.Default"/>
    </toast>
"@
    $xml = New-Object Windows.Data.Xml.Dom.XmlDocument
    $xml.LoadXml($template)
    $notifier = [Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("Lecture Processor")
    $notifier.Show([Windows.UI.Notifications.ToastNotification]::new($xml))
    """
    try:
        subprocess.run(
            ["powershell", "-Command", ps_script],
            capture_output=True,
            timeout=10,
        )
    except Exception:
        pass


def check_server():
    """Return True if server responds, False otherwise."""
    try:
        req = urllib.request.Request(URL, method="HEAD")
        urllib.request.urlopen(req, timeout=10)
        return True
    except Exception:
        return False


def find_conda() -> str:
    """Find the conda executable or batch wrapper."""
    found = shutil.which("conda")
    if found:
        return found

    user_profile = Path(os.environ.get("USERPROFILE", str(Path.home())))
    candidates = (
        user_profile / "anaconda3" / "condabin" / "conda.bat",
        user_profile / "miniconda3" / "condabin" / "conda.bat",
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    raise RuntimeError("Conda was not found on PATH or under USERPROFILE.")


def _truthy(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def build_launch_env(source_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build the app launch environment.

    In IQS mode this intentionally starts from _LAUNCH_ENV_ALLOWLIST plus
    FIREBASE_* variables, rather than passing os.environ wholesale.
    """
    source_env = dict(os.environ if source_env is None else source_env)
    if _truthy(source_env.get("IQS_MODE")):
        launch_env = {
            key: source_env[key]
            for key in _LAUNCH_ENV_ALLOWLIST
            if source_env.get(key) is not None
        }
        launch_env.update(
            {
                key: value
                for key, value in source_env.items()
                if key.startswith("FIREBASE_")
            }
        )
        return launch_env

    launch_env = source_env.copy()
    launch_env["PYTHONUTF8"] = "1"
    return launch_env


def _auth_enabled_from_env(env: dict[str, str]) -> bool:
    return bool(
        env.get("FIREBASE_WEB_API_KEY", "").strip()
        or env.get("FIREBASE_API_KEY", "").strip()
        or (
            _truthy(env.get("ENABLE_LOCAL_JSON_AUTH"))
            and bool(env.get("AUTH_USERS_FILE", "").strip())
        )
    )


def _run_conda_import_check(conda: str, env_name: str, import_statement: str):
    result = subprocess.run(
        [conda, "run", "-n", env_name, "python", "-c", import_statement],
        cwd=str(PROJECT_DIR),
        capture_output=True,
        text=True,
        timeout=IMPORT_CHECK_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        stdout = _redact(result.stdout or "")
        stderr = _redact(result.stderr or "")
        raise PreflightError(
            "Target conda env import check failed for "
            f"`{import_statement}`. stdout={stdout!r} stderr={stderr!r}"
        )


def verify_target_env_imports(conda: str, env_name: str, *, iqs_mode: bool) -> bool:
    """Verify runtime imports before relaunching the app."""
    _run_conda_import_check(conda, env_name, "import gradio, fastapi")
    for module_name in ("firebase_admin", "google.genai"):
        try:
            _run_conda_import_check(conda, env_name, f"import {module_name}")
        except PreflightError:
            if iqs_mode:
                raise
            log.warning(
                "Optional module %s is absent in non-IQS mode; continuing.",
                module_name,
            )
    return True


def preflight_or_raise(
    *,
    conda: str | None = None,
    env_name: str | None = None,
    check_imports: bool = True,
    source_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Raise PreflightError if the watchdog must not relaunch."""
    source_env = dict(os.environ if source_env is None else source_env)
    iqs_mode_enabled = _truthy(source_env.get("IQS_MODE"))

    validate_log_dir(iqs_mode_enabled)

    if iqs_mode_enabled:
        for env_var in _UNSAFE_IQS_FLAGS:
            if _truthy(source_env.get(env_var)):
                raise PreflightError(f"IQS_MODE=1 forbids {env_var}=1.")

    launch_env = build_launch_env(source_env)
    validate_runtime_security_config(
        auth_enabled=_auth_enabled_from_env(launch_env),
        server_name=launch_env.get("LECTURE_PROCESSOR_BIND", "127.0.0.1"),
        public_share=_truthy(source_env.get("ENABLE_PUBLIC_SHARE")),
    )

    if check_imports:
        conda = conda or find_conda()
        env_name = env_name or source_env.get("LECTURE_CONDA_ENV", CONDA_ENV)
        verify_target_env_imports(conda, env_name, iqs_mode=iqs_mode_enabled)

    return launch_env


def preflight_checks(**kwargs) -> bool:
    """Return True when relaunch preflight passes; log and return False otherwise."""
    try:
        preflight_or_raise(**kwargs)
        return True
    except (PreflightError, RuntimeError, subprocess.TimeoutExpired) as exc:
        log.error("Watchdog preflight refused relaunch: %s", exc)
        return False


def _app_log_path(log_dir: str) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path(log_dir) / f"{APP_LOG_PREFIX}{timestamp}.log"


def _rotate_app_logs(log_dir: str):
    app_logs = sorted(
        Path(log_dir).glob(f"{APP_LOG_PREFIX}*.log"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for old_log in app_logs[APP_LOG_KEEP:]:
        try:
            old_log.unlink()
        except OSError as exc:
            log.warning("Could not delete old app log %s: %s", old_log, exc)


def _tee_process_output(process: subprocess.Popen, app_log: Path):
    logger_name = f"watchdog.app.{app_log.stem}"
    app_logger = logging.getLogger(logger_name)
    app_logger.setLevel(logging.INFO)
    app_logger.propagate = False
    handler = logging.FileHandler(app_log, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    handler.addFilter(RedactionFilter())
    app_logger.addHandler(handler)
    try:
        if process.stdout is None:
            return
        for line in process.stdout:
            app_logger.info(line.rstrip("\r\n"))
    finally:
        app_logger.removeHandler(handler)
        handler.close()


def start_server(
    *,
    previous_up: bool = False,
    preflight_checked: bool = False,
    check_imports: bool = True,
) -> subprocess.Popen | None:
    """Launch run_desktop.py after preflight checks."""
    if not preflight_checked and not preflight_checks(check_imports=check_imports):
        return None

    conda = find_conda()
    env_name = os.environ.get("LECTURE_CONDA_ENV", CONDA_ENV)
    launch_env = build_launch_env()
    log_dir = validate_log_dir(is_iqs_mode())
    app_log = _app_log_path(log_dir)
    _rotate_app_logs(log_dir)

    log.info("Starting server: %s run -n %s python %s", conda, env_name, RUN_SCRIPT)
    log.info("Application stdout/stderr: %s", app_log)
    if previous_up:
        notify_windows(
            "Lecture Processor",
            "Server stopped responding; attempting one automatic restart.",
        )

    popen_kwargs = {
        "cwd": str(PROJECT_DIR),
        "env": launch_env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if sys.platform == "win32":
        create_new_process_group = 0x00000200
        detached_process = 0x00000008
        popen_kwargs["creationflags"] = create_new_process_group | detached_process
    else:
        popen_kwargs["start_new_session"] = True

    process = subprocess.Popen(
        [conda, "run", "-n", env_name, "python", str(RUN_SCRIPT)],
        **popen_kwargs,
    )
    threading.Thread(
        target=_tee_process_output,
        args=(process, app_log),
        daemon=True,
    ).start()

    log.info("Server process launched, waiting %ds for startup...", RESTART_COOLDOWN)
    return process


def _record_failed_restart_or_exit(backoff: RestartBackoff):
    if backoff.record_failure():
        log.error("watchdog: backing off, manual intervention required")
        raise SystemExit(1)


def run_once(*, check_imports: bool = True, sleep_func=time.sleep) -> int:
    """Check once and start server if not running. For scheduled tasks."""
    if check_server():
        log.info("Server is already running.")
        restart_backoff.reset()
        return 0

    log.info("Server is not running. Running preflight before launch...")
    if not preflight_checks(check_imports=check_imports):
        return 1

    process = start_server(
        previous_up=False,
        preflight_checked=True,
        check_imports=check_imports,
    )
    if process is None:
        return 1

    sleep_func(RESTART_COOLDOWN)
    if check_server():
        log.info("Server started successfully.")
        notify_windows("Lecture Processor", "Server started automatically.")
        restart_backoff.reset()
        return 0

    log.error("Server failed to start.")
    _record_failed_restart_or_exit(restart_backoff)
    return 1


def run_loop(*, check_imports: bool = True, sleep_func=time.sleep):
    """Continuous monitoring loop with bounded auto-restart."""
    log.info("Watchdog started - checking %s every %ds", URL, CHECK_INTERVAL)
    log.info("Auto-restart enabled after %d consecutive failures", FAIL_THRESHOLD)
    print("Press Ctrl+C to stop.\n")

    consecutive_fails = 0
    last_state_up: bool | None = None

    while True:
        up = check_server()

        if up:
            if last_state_up is False:
                log.info("Server is back online.")
                notify_windows("Lecture Processor", "Server is back online.")
            else:
                log.info("Server responding")
            last_state_up = True
            consecutive_fails = 0
            restart_backoff.reset()
        else:
            consecutive_fails += 1
            log.warning("No response (fail %d/%d)", consecutive_fails, FAIL_THRESHOLD)

            if consecutive_fails >= FAIL_THRESHOLD:
                previous_up = last_state_up is True
                last_state_up = False
                log.error("Server is down - running preflight before restart...")
                if not preflight_checks(check_imports=check_imports):
                    raise SystemExit(1)
                process = start_server(
                    previous_up=previous_up,
                    preflight_checked=True,
                    check_imports=check_imports,
                )
                if process is None:
                    raise SystemExit(1)
                sleep_func(RESTART_COOLDOWN)
                if check_server():
                    log.info("Server restarted successfully.")
                    notify_windows("Lecture Processor", "Server is back online.")
                    consecutive_fails = 0
                    last_state_up = True
                    restart_backoff.reset()
                else:
                    log.error("Restart attempt failed.")
                    _record_failed_restart_or_exit(restart_backoff)
                continue

        sleep_func(CHECK_INTERVAL)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Check once and exit.")
    args = parser.parse_args(argv)

    configure_logging()
    try:
        if args.once:
            return run_once()
        run_loop()
        return 0
    except KeyboardInterrupt:
        log.info("Watchdog stopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
