"""Static launch-surface checks for DoS controls."""

from pathlib import Path


def test_launch_sets_max_file_size_from_config():
    source = Path("run_desktop.py").read_text(encoding="utf-8")

    assert "from core.config import MAX_AUDIO_FILE_SIZE_MB" in source
    assert '"max_file_size": f"{MAX_AUDIO_FILE_SIZE_MB}mb"' in source


def test_launch_enables_bounded_queue():
    source = Path("run_desktop.py").read_text(encoding="utf-8")

    assert "blocks.queue(max_size=10, default_concurrency_limit=1)" in source
