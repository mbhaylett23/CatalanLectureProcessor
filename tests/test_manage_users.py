"""Tests for the user-management CLI security surface."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import manage_users


def test_manage_users_add_rejects_password_flag(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["manage_users.py", "add", "alice", "Alice Example", "--password", "secret"],
    )

    with pytest.raises(SystemExit) as exc:
        manage_users.main()

    assert exc.value.code == 2


def test_manage_users_reset_rejects_short_password_flag(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["manage_users.py", "reset", "alice", "-p", "secret"],
    )

    with pytest.raises(SystemExit) as exc:
        manage_users.main()

    assert exc.value.code == 2
