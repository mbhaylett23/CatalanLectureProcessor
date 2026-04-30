"""Tests for in-process job locks."""

import pytest

from core.jobs import _ACTIVE_USERS, user_job_lock


@pytest.fixture(autouse=True)
def _clear_active_users():
    _ACTIVE_USERS.clear()
    yield
    _ACTIVE_USERS.clear()


def test_user_job_lock_rejects_duplicate_user():
    with user_job_lock("alice"):
        with pytest.raises(RuntimeError, match="Existing job in progress"):
            with user_job_lock("alice"):
                pass


def test_user_job_lock_releases_after_exit():
    with user_job_lock("alice"):
        pass

    with user_job_lock("alice"):
        assert "alice" in _ACTIVE_USERS
