"""Audio upload validation helpers."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import wave
from pathlib import Path

from core.config import MAX_AUDIO_DURATION_MINUTES
from core.paths import get_upload_temp_dir
from core.security import is_iqs_mode


def validate_upload_path(audio_path: str, upload_base_dir: str | None = None) -> str:
    """Return a resolved upload path if it stays inside the upload temp base."""
    if not audio_path:
        raise ValueError("Audio path is required.")

    raw_path = Path(audio_path)
    if ".." in raw_path.parts:
        raise ValueError("Audio path must not contain parent-directory segments.")

    base_path = Path(upload_base_dir or get_upload_temp_dir()).resolve(strict=False)
    candidate = raw_path.resolve(strict=False)
    if os.path.commonpath([str(base_path), str(candidate)]) != str(base_path):
        raise ValueError("Audio upload path is outside the configured upload directory.")
    return str(candidate)


def validate_audio_magic(audio_path: str, ext: str):
    """Reject files whose header does not match the claimed audio extension."""
    with open(audio_path, "rb") as handle:
        header = handle.read(64)

    checks = {
        ".wav": lambda data: len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE",
        ".flac": lambda data: data.startswith(b"fLaC"),
        ".ogg": lambda data: data.startswith(b"OggS"),
        ".webm": lambda data: data.startswith(b"\x1A\x45\xDF\xA3"),
        ".m4a": lambda data: len(data) >= 12 and data[4:8] == b"ftyp",
        ".mp3": lambda data: data.startswith(b"ID3") or (
            len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
        ),
    }
    check = checks.get(ext)
    if check is None:
        return
    if not check(header):
        raise ValueError(f"File content does not match expected {ext} audio format.")


def _probe_wav_duration(audio_path: str) -> float | None:
    try:
        with wave.open(audio_path, "rb") as wav_file:
            frame_rate = wav_file.getframerate()
            if frame_rate <= 0:
                return None
            return wav_file.getnframes() / float(frame_rate)
    except (wave.Error, EOFError, OSError):
        return None


def _probe_ffprobe_duration(audio_path: str) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None

    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            audio_path,
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    if result.returncode != 0:
        return None

    try:
        duration = json.loads(result.stdout).get("format", {}).get("duration")
        return float(duration)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def probe_audio_duration(audio_path: str, ext: str) -> float | None:
    """Best-effort audio duration probe in seconds."""
    if ext == ".wav":
        duration = _probe_wav_duration(audio_path)
        if duration is not None:
            return duration
    return _probe_ffprobe_duration(audio_path)


def validate_audio_duration(audio_path: str, ext: str):
    """Reject audio over the configured duration limit."""
    max_duration_seconds = MAX_AUDIO_DURATION_MINUTES * 60
    duration = probe_audio_duration(audio_path, ext)
    if duration is None:
        if is_iqs_mode():
            raise ValueError("Could not determine audio duration in IQS mode.")
        return
    if duration > max_duration_seconds:
        raise ValueError(
            f"Audio duration exceeds the {MAX_AUDIO_DURATION_MINUTES} minute limit."
        )
