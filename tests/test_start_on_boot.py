"""Static checks for the Windows startup helper."""

from pathlib import Path


def test_start_on_boot_has_no_mbruy_path():
    source = Path("start_on_boot.bat").read_text(encoding="utf-8")
    lowered = source.lower()

    assert "mbruy" not in lowered
    assert "michael" not in lowered


def test_start_on_boot_uses_userprofile_and_script_dir():
    source = Path("start_on_boot.bat").read_text(encoding="utf-8")

    assert "%USERPROFILE%" in source
    assert "%~dp0" in source

