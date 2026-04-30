"""Tests for upload audio validation helpers."""

import wave

import pytest

from core.audio_validation import validate_audio_duration, validate_upload_path


def test_validate_upload_path_rejects_outside_base(tmp_path):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    outside = tmp_path / "outside.wav"
    outside.write_bytes(b"RIFF....WAVE")

    with pytest.raises(ValueError, match="outside"):
        validate_upload_path(str(outside), upload_base_dir=str(upload_dir))


def test_validate_audio_duration_rejects_over_limit(tmp_path, monkeypatch):
    audio = tmp_path / "lecture.wav"
    with wave.open(str(audio), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(8000)
        wav_file.writeframes(b"\x00\x00" * 8000)

    monkeypatch.setattr("core.audio_validation.MAX_AUDIO_DURATION_MINUTES", 0)

    with pytest.raises(ValueError, match="duration exceeds"):
        validate_audio_duration(str(audio), ".wav")
