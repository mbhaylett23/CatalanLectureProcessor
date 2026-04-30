"""Tests for owner-scoped history and output path handling."""

from pathlib import Path

import pytest

from core.history import get_user_history, list_history_files, resolve_history_selection
from core.paths import get_output_dir


def _write_history_file(root: Path, user: str, folder: str, filename: str, text: str = "ok"):
    folder_path = root / user / folder
    folder_path.mkdir(parents=True)
    (folder_path / filename).write_text(text, encoding="utf-8")
    return folder_path / filename


def test_output_dir_uses_lecture_output_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("LECTURE_OUTPUT_DIR", str(tmp_path))

    assert get_output_dir() == str(tmp_path)


def test_history_rejects_unauthenticated_user(tmp_path):
    with pytest.raises(PermissionError):
        get_user_history("", output_dir=str(tmp_path))


def test_history_selection_rejects_unauthenticated_user(tmp_path):
    with pytest.raises(PermissionError):
        resolve_history_selection("", 0, output_dir=str(tmp_path))


def test_history_lists_only_requested_user(tmp_path):
    _write_history_file(tmp_path, "user-a", "2026-04-26_user_a", "transcript.txt")
    _write_history_file(tmp_path, "user-b", "2026-04-26_user_b", "transcript.txt")

    rows = get_user_history("user-a", output_dir=str(tmp_path))

    assert len(rows) == 1
    assert rows[0][3] == "2026-04-26_user_a"


def test_user_cannot_select_other_users_history(tmp_path):
    _write_history_file(tmp_path, "user-b", "2026-04-26_user_b", "transcript.txt")

    assert get_user_history("user-a", output_dir=str(tmp_path)) == []
    with pytest.raises(IndexError):
        resolve_history_selection("user-a", 0, output_dir=str(tmp_path))


def test_list_history_files_returns_user_owned_files_only(tmp_path):
    user_file = _write_history_file(
        tmp_path,
        "user-a",
        "2026-04-26_user_a",
        "transcript.txt",
    )
    _write_history_file(tmp_path, "user-b", "2026-04-26_user_b", "secret.txt")

    row, files = list_history_files("user-a", 0, output_dir=str(tmp_path))

    assert row[3] == "2026-04-26_user_a"
    assert files == [str(user_file)]


def test_run_desktop_does_not_pass_broad_allowed_paths():
    source = Path("run_desktop.py").read_text(encoding="utf-8")

    assert "allowed_paths=[OUTPUT_DIR]" not in source


def test_ui_upload_path_requires_authenticated_storage_user():
    source = Path("ui/app.py").read_text(encoding="utf-8")

    assert "require_storage_user(username)" in source
    assert "if username else OUTPUT_DIR" not in source
