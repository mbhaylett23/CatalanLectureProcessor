import os
import time

import pytest

import core.retention as retention


def _lecture_dir(root, user="user-a", name="2026-03-01_lecture"):
    path = root / user / name
    path.mkdir(parents=True)
    (path / "transcript.txt").write_text("content", encoding="utf-8")
    return path


def _set_age_days(path, days):
    stamp = time.time() - (days * 24 * 60 * 60)
    os.utime(path, (stamp, stamp))


def test_prunes_folders_older_than_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path))
    old_dir = _lecture_dir(tmp_path)
    _set_age_days(old_dir, 45)

    result = retention.prune_outputs(str(tmp_path), retention_days=30)

    assert result["pruned"] == 1
    assert not old_dir.exists()


def test_keeps_folders_within_threshold(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path))
    fresh_dir = _lecture_dir(tmp_path)
    _set_age_days(fresh_dir, 5)

    result = retention.prune_outputs(str(tmp_path), retention_days=30)

    assert result["pruned"] == 0
    assert fresh_dir.exists()


def test_dry_run_does_not_delete(tmp_path):
    old_dir = _lecture_dir(tmp_path)
    _set_age_days(old_dir, 45)

    result = retention.prune_outputs(str(tmp_path), retention_days=30, dry_run=True)

    assert result["pruned"] == 1
    assert old_dir.exists()


def test_refuses_path_outside_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path / "configured"))

    with pytest.raises(ValueError, match="LECTURE_OUTPUT_DIR"):
        retention.prune_outputs(str(tmp_path / "other"), retention_days=30)


def test_iqs_mode_refuses_without_lecture_output_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "is_iqs_mode", lambda: True)
    monkeypatch.delenv("LECTURE_OUTPUT_DIR", raising=False)

    with pytest.raises(RuntimeError, match="LECTURE_OUTPUT_DIR"):
        retention.prune_outputs(str(tmp_path), dry_run=True)


def test_does_not_follow_symlinks(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "do-not-delete.txt").write_text("safe", encoding="utf-8")

    user_root = tmp_path / "user-a"
    user_root.mkdir()
    link = user_root / "2026-03-01_link"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable on this system: {exc}")

    result = retention.prune_outputs(str(tmp_path), retention_days=0)

    assert result["skipped"] >= 1
    assert outside.exists()
    assert (outside / "do-not-delete.txt").exists()


def test_handles_permission_errors_gracefully(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path))
    blocked = _lecture_dir(tmp_path, name="2026-03-01_blocked")
    ok = _lecture_dir(tmp_path, name="2026-03-02_ok")
    _set_age_days(blocked, 45)
    _set_age_days(ok, 45)

    real_rmtree = retention.shutil.rmtree

    def fake_rmtree(path):
        if str(path) == str(blocked):
            raise OSError("permission denied")
        real_rmtree(path)

    monkeypatch.setattr(retention.shutil, "rmtree", fake_rmtree)

    result = retention.prune_outputs(str(tmp_path), retention_days=30)

    assert result["errors"] == 1
    assert result["pruned"] == 1
    assert blocked.exists()
    assert not ok.exists()


def test_returns_summary_dict(tmp_path, monkeypatch):
    monkeypatch.setattr(retention, "OUTPUT_DIR", str(tmp_path))
    _lecture_dir(tmp_path)

    result = retention.prune_outputs(str(tmp_path), retention_days=30)

    assert {"scanned", "pruned", "skipped", "errors", "details"} <= set(result)
    assert isinstance(result["details"], list)
