"""In-process job concurrency guards."""

from __future__ import annotations

from contextlib import contextmanager

from core.security import require_storage_user

_ACTIVE_USERS: set[str] = set()


@contextmanager
def user_job_lock(username: str):
    """Reject duplicate concurrent jobs for the same storage user."""
    username = require_storage_user(username)
    if username in _ACTIVE_USERS:
        raise RuntimeError("Existing job in progress")
    _ACTIVE_USERS.add(username)
    try:
        yield
    finally:
        _ACTIVE_USERS.discard(username)
