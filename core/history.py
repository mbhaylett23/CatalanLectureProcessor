"""History listing and file resolution helpers."""

from __future__ import annotations

import os

from core.paths import OUTPUT_DIR
from core.security import require_storage_user, resolve_path_within


def get_user_history(username: str, output_dir: str = OUTPUT_DIR) -> list[list]:
    """List one authenticated user's past processing jobs."""
    username = require_storage_user(username)
    user_dir = resolve_path_within(output_dir, username)
    if not os.path.isdir(user_dir):
        return []

    rows = []
    for folder in sorted(os.listdir(user_dir), reverse=True):
        folder_path = resolve_path_within(user_dir, folder)
        if not os.path.isdir(folder_path):
            continue
        parts = folder.split("_", 1)
        date = parts[0] if parts else folder
        name = parts[1].replace("_", " ") if len(parts) > 1 else folder
        files = [
            item
            for item in os.listdir(folder_path)
            if not item.startswith(".") and item != "desktop.ini"
        ]
        has_zip = any(item.endswith(".zip") for item in files)
        file_summary = f"{len(files)} files" + (" (ZIP available)" if has_zip else "")
        rows.append([date, name, file_summary, folder])
    return rows


def resolve_history_selection(
    username: str,
    row_idx: int,
    output_dir: str = OUTPUT_DIR,
) -> tuple[list, str]:
    """Resolve a selected history row using server-side state only."""
    username = require_storage_user(username)
    rows = get_user_history(username, output_dir=output_dir)
    if row_idx < 0 or row_idx >= len(rows):
        raise IndexError("Invalid history selection")

    row = rows[row_idx]
    user_dir = resolve_path_within(output_dir, username)
    folder_path = resolve_path_within(user_dir, row[3])
    return row, folder_path


def list_history_files(username: str, row_idx: int, output_dir: str = OUTPUT_DIR) -> tuple[list, list[str]]:
    """Return downloadable files for one selected user-owned history row."""
    row, folder_path = resolve_history_selection(username, row_idx, output_dir=output_dir)
    if not os.path.isdir(folder_path):
        raise FileNotFoundError("History folder not found.")

    files = []
    for filename in sorted(os.listdir(folder_path)):
        if filename.startswith(".") or filename == "desktop.ini":
            continue
        path = resolve_path_within(folder_path, filename)
        if os.path.isfile(path):
            files.append(path)
    return row, files
