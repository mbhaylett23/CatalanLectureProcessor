"""Runtime path resolution helpers."""

from __future__ import annotations

import os
import tempfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_output_dir() -> str:
    """Return the configured persistent output directory."""
    override = os.environ.get("LECTURE_OUTPUT_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.join(PROJECT_ROOT, "outputs")


def get_upload_temp_dir() -> str:
    """Return the expected base directory for Gradio upload temp files."""
    override = os.environ.get("LECTURE_UPLOAD_TMP_DIR", "").strip()
    if not override:
        override = os.environ.get("GRADIO_TEMP_DIR", "").strip()
    if override:
        return os.path.abspath(os.path.expanduser(override))
    return os.path.abspath(tempfile.gettempdir())


OUTPUT_DIR = get_output_dir()
