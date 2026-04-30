"""Security-focused tests for pipeline storage behavior."""

import os
import sys
import types
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _stub_pipeline_dependency(module_name: str, class_name: str):
    module = types.ModuleType(module_name)
    setattr(module, class_name, type(class_name, (), {}))
    sys.modules.setdefault(module_name, module)


_stub_pipeline_dependency("core.transcriber", "Transcriber")
_stub_pipeline_dependency("core.cleaner", "TextCleaner")
_stub_pipeline_dependency("core.translator", "Translator")
_stub_pipeline_dependency("core.summarizer", "Summarizer")
_stub_pipeline_dependency("core.slides", "SlideGenerator")

from core.pipeline import LectureProcessor


def test_pipeline_validates_upload_before_copy(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    audio = upload_dir / "lecture.wav"
    audio.write_bytes(b"not-valid")
    monkeypatch.setenv("LECTURE_UPLOAD_TMP_DIR", str(upload_dir))
    processor = LectureProcessor(device="cpu", llm_backend="none")
    calls = []

    def fail_validation(path):
        calls.append(("validate", path))
        raise ValueError("invalid audio")

    def record_copy(*args, **kwargs):
        calls.append(("copy", args))

    monkeypatch.setattr(processor, "_validate_audio", fail_validation)
    monkeypatch.setattr("core.pipeline.shutil.copy2", record_copy)

    list(processor.process(str(audio), ["Spanish"], username="alice"))

    assert [call[0] for call in calls] == ["validate"]


def test_pipeline_rejects_parent_segments_before_copy(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    (upload_dir / "lecture.wav").write_bytes(b"not-valid")
    traversal_path = upload_dir / "nested" / ".." / "lecture.wav"
    monkeypatch.setenv("LECTURE_UPLOAD_TMP_DIR", str(upload_dir))
    processor = LectureProcessor(device="cpu", llm_backend="none")
    calls = []

    monkeypatch.setattr(processor, "_validate_audio", lambda path: calls.append("validate"))
    monkeypatch.setattr("core.pipeline.shutil.copy2", lambda *args, **kwargs: calls.append("copy"))

    list(processor.process(str(traversal_path), ["Spanish"], username="alice"))

    assert calls == []


def test_validate_audio_rejects_mismatched_magic_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr("core.audio_validation.is_iqs_mode", lambda: False)
    processor = LectureProcessor(device="cpu", llm_backend="none")
    audio = tmp_path / "lecture.wav"
    audio.write_bytes(b"<html>not audio</html>")

    with pytest.raises(ValueError, match="File content does not match"):
        processor._validate_audio(str(audio))


def test_save_to_outputs_rejects_anonymous_user(tmp_path, monkeypatch):
    monkeypatch.setattr("core.pipeline.OUTPUT_DIR", str(tmp_path / "outputs"))
    processor = LectureProcessor(device="cpu", llm_backend="none")
    audio = tmp_path / "lecture.wav"
    audio.write_bytes(b"audio")

    with pytest.raises(PermissionError):
        processor._save_to_outputs(str(audio), {"all_files": {}}, username="")

    assert not (tmp_path / "outputs").exists()


def test_save_to_outputs_handles_empty_safe_name(tmp_path, monkeypatch):
    monkeypatch.setattr("core.pipeline.OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setattr("core.pipeline.secrets.token_hex", lambda length: "abcd1234")
    processor = LectureProcessor(device="cpu", llm_backend="none")
    audio = tmp_path / "!!!.wav"
    audio.write_bytes(b"audio")

    save_dir, _, _ = processor._save_to_outputs(str(audio), {"all_files": {}}, username="alice")

    assert os.path.basename(save_dir).endswith("_audio_abcd1234")


def test_save_to_outputs_uses_unique_suffix_on_collision(tmp_path, monkeypatch):
    output_dir = tmp_path / "outputs"
    monkeypatch.setattr("core.pipeline.OUTPUT_DIR", str(output_dir))
    processor = LectureProcessor(device="cpu", llm_backend="none")
    audio = tmp_path / "lecture.wav"
    audio.write_bytes(b"audio")
    date_str = datetime.now().strftime("%Y-%m-%d")
    existing = output_dir / "alice" / f"{date_str}_lecture"
    existing.mkdir(parents=True)

    save_dir, _, _ = processor._save_to_outputs(str(audio), {"all_files": {}}, username="alice")

    assert os.path.basename(save_dir) == f"{date_str}_lecture_2"
