"""Tests for the deployable debris checker."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.check_deployable_clean import find_debris


def test_clean_tree_passes(tmp_path):
    (tmp_path / "run_desktop.py").write_text("print('ok')\n", encoding="utf-8")

    assert find_debris(tmp_path) == []


def test_forbidden_runtime_files_fail(tmp_path):
    (tmp_path / "share_url.txt").write_text(
        "https://example." + "gradio" + ".live", encoding="utf-8"
    )
    (tmp_path / "auth").mkdir()
    (tmp_path / "auth" / "users.json").write_text("{}", encoding="utf-8")
    (tmp_path / "outputs").mkdir()
    (tmp_path / "watchdog.log").write_text("log", encoding="utf-8")

    findings = find_debris(tmp_path)

    assert any("share_url.txt" in item for item in findings)
    assert any("auth/users.json" in item for item in findings)
    assert any("outputs/" in item for item in findings)
    assert any("watchdog.log" in item for item in findings)


def test_env_files_fail(tmp_path):
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")
    (tmp_path / "prod.env").write_text("SECRET=2", encoding="utf-8")
    (tmp_path / "app.env.local").write_text("SECRET=3", encoding="utf-8")

    findings = find_debris(tmp_path)

    assert any(".env" in item for item in findings)
    assert any("prod.env" in item for item in findings)
    assert any("app.env.local" in item for item in findings)


def test_forbidden_text_fails(tmp_path):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "auth.py").write_text(
        'ALLOWED = {"mbruynshaylett' + '@gmail.com"}\n',
        encoding="utf-8",
    )

    findings = find_debris(tmp_path)

    assert any("personal Gmail address" in item for item in findings)


def test_unsafe_startup_flags_fail(tmp_path):
    (tmp_path / "start.bat").write_text(
        "set ENABLE_PUBLIC_SHARE=1\nset ALLOW_INSECURE_NO_AUTH=1\n",
        encoding="utf-8",
    )

    findings = find_debris(tmp_path)

    assert any("unsafe public-share" in item for item in findings)
    assert any("unsafe no-auth" in item for item in findings)


def test_unsafe_startup_flag_mentions_are_allowed_in_docs(tmp_path):
    (tmp_path / "SECURITY.md").write_text(
        "Do not set ENABLE_PUBLIC_SHARE=1 or ALLOW_INSECURE_NO_AUTH=1.\n",
        encoding="utf-8",
    )

    assert find_debris(tmp_path) == []


def test_historical_docs_are_skipped(tmp_path):
    historical = tmp_path / "docs" / "historical"
    historical.mkdir(parents=True)
    (historical / "old.md").write_text(
        "Old public URL: https://example." + "gradio" + ".live\n",
        encoding="utf-8",
    )

    assert find_debris(tmp_path) == []


def test_git_refs_desktop_ini_fails(tmp_path):
    ref_dir = tmp_path / ".git" / "refs" / "heads"
    ref_dir.mkdir(parents=True)
    (ref_dir / "desktop.ini").write_text("metadata", encoding="utf-8")

    findings = find_debris(tmp_path)

    assert any(".git/refs/heads/desktop.ini" in item for item in findings)
