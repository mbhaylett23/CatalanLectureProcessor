"""Pipeline orchestrator that chains transcription, cleanup, translation,
summarization, and slide generation."""

import os
import re
import time
import tempfile
import logging
import shutil
import zipfile
from datetime import datetime
import secrets

from core.audio_validation import (
    validate_audio_duration,
    validate_audio_magic,
    validate_upload_path,
)
from core.config import MAX_AUDIO_FILE_SIZE_MB, SUPPORTED_AUDIO_FORMATS
from core.paths import OUTPUT_DIR
from core.security import require_storage_user, resolve_path_within

from core.transcriber import Transcriber
from core.cleaner import TextCleaner
from core.translator import Translator
from core.summarizer import Summarizer
from core.slides import SlideGenerator

logger = logging.getLogger(__name__)

TOTAL_STEPS = 5


def _progress_bar(fraction, width=30):
    """Render a text-based progress bar like [========............] 40%"""
    fraction = max(0.0, min(1.0, fraction))
    filled = int(width * fraction)
    bar = "=" * filled + "." * (width - filled)
    return f"[{bar}] {fraction * 100:.0f}%"


def _step(n, title, detail="", progress=None):
    """Format a step status string with optional progress bar."""
    header = f"Step {n}/{TOTAL_STEPS} - {title}"
    if progress is not None:
        header += f"  {_progress_bar(progress)}"
    if detail:
        return f"{header}\n{detail}"
    return header


class LectureProcessor:
    """End-to-end lecture processing pipeline.

    Orchestrates: transcribe -> clean -> translate -> summarize -> slides.
    Each step is independent; if one fails the rest continue.
    """

    def __init__(self, device: str = "auto", llm_backend: str = "auto"):
        self._device = device
        self._llm_backend = llm_backend
        self._transcriber = None
        self._cleaner = None
        self._translator = None
        self._summarizer = None
        self._slide_generator = SlideGenerator()

    def _get_transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = Transcriber(device=self._device)
        return self._transcriber

    def _get_cleaner(self) -> TextCleaner:
        if self._cleaner is None:
            self._cleaner = TextCleaner(llm_backend=self._llm_backend)
        return self._cleaner

    def _get_translator(self) -> Translator:
        if self._translator is None:
            self._translator = Translator(device=self._device)
        return self._translator

    def _get_summarizer(self) -> Summarizer:
        if self._summarizer is None:
            self._summarizer = Summarizer(llm_backend=self._llm_backend)
        return self._summarizer

    def _validate_audio(self, audio_path: str):
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        ext = os.path.splitext(audio_path)[1].lower()
        if ext not in SUPPORTED_AUDIO_FORMATS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. "
                f"Supported: {', '.join(SUPPORTED_AUDIO_FORMATS)}"
            )
        size_bytes = os.path.getsize(audio_path)
        if size_bytes == 0:
            raise ValueError("Audio file is empty (0 bytes)")
        max_size_bytes = MAX_AUDIO_FILE_SIZE_MB * 1024 * 1024
        if size_bytes > max_size_bytes:
            raise ValueError(
                f"Audio file exceeds the {MAX_AUDIO_FILE_SIZE_MB} MB size limit."
            )
        validate_audio_magic(audio_path, ext)
        validate_audio_duration(audio_path, ext)

    def _save_text(self, text: str, filepath: str):
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(text)

    def _save_to_outputs(self, audio_path: str, results: dict, username: str = None):
        """Copy all output files to a persistent outputs/ folder."""
        # Build folder name: YYYY-MM-DD_audio-filename
        date_str = datetime.now().strftime("%Y-%m-%d")
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        # Sanitize: keep only alphanumeric, hyphens, underscores
        safe_name = re.sub(r"[^\w\-]", "_", base_name).strip("_")
        if not safe_name:
            safe_name = f"audio_{secrets.token_hex(4)}"
        folder_name = f"{date_str}_{safe_name}"

        username = require_storage_user(username)
        base_dir = resolve_path_within(OUTPUT_DIR, username)
        save_dir = self._unique_output_dir(base_dir, folder_name)
        os.makedirs(save_dir, exist_ok=True)

        saved = 0
        saved_files = {}
        for filename, filepath in results.get("all_files", {}).items():
            try:
                destination = resolve_path_within(save_dir, filename)
                shutil.copy2(filepath, destination)
                saved_files[filename] = destination
                saved += 1
            except Exception as e:
                logger.warning("Failed to save %s: %s", filename, e)

        # Also copy the ZIP if it exists
        zip_path = results.get("zip_path")
        persistent_zip_path = None
        if zip_path and os.path.isfile(zip_path):
            try:
                persistent_zip_path = resolve_path_within(save_dir, "lecture_all_files.zip")
                shutil.copy2(zip_path, persistent_zip_path)
            except Exception as e:
                logger.warning("Failed to save ZIP: %s", e)

        logger.info("Saved %d files to %s", saved, save_dir)
        return save_dir, saved_files, persistent_zip_path

    def _unique_output_dir(self, base_dir: str, folder_name: str) -> str:
        candidate = resolve_path_within(base_dir, folder_name)
        if not os.path.exists(candidate):
            return candidate
        for counter in range(2, 1000):
            candidate = resolve_path_within(base_dir, f"{folder_name}_{counter}")
            if not os.path.exists(candidate):
                return candidate
        return resolve_path_within(base_dir, f"{folder_name}_{secrets.token_hex(4)}")

    def process(self, audio_path: str, target_languages: list[str], username: str = None, **kwargs):
        """Run the full processing pipeline as a generator.

        Yields (status_message, results_dict) tuples so the UI can show
        real-time progress with step numbers and progress bars.
        """
        gemini_api_key = kwargs.get("gemini_api_key")
        results = {
            "transcript_raw": None,
            "transcript_clean": None,
            "translations": {},
            "summary": None,
            "summaries": {},
            "summaries_data": {},
            "all_files": {},
            "errors": [],
            "timings": {},
        }

        output_dir = tempfile.mkdtemp(prefix="lecture_")
        try:
            # -- Validate --
            yield ("Validating audio file...", results)
            try:
                audio_path = validate_upload_path(audio_path)
                self._validate_audio(audio_path)
            except (FileNotFoundError, ValueError) as e:
                results["errors"].append(str(e))
                yield (f"Error: {e}", results)
                return

            # Copy audio so Gradio and transcriber don't lock the same file (Windows)
            audio_copy = os.path.join(output_dir, os.path.basename(audio_path))
            shutil.copy2(audio_path, audio_copy)
            audio_path = audio_copy

            # ============================================================
            # Step 1: Transcribe
            # ============================================================
            yield (_step(1, "Transcribing", "Loading model... (this takes up to 30s)"), results)

            t0 = time.time()
            try:
                transcriber = self._get_transcriber()
                transcriber._ensure_loaded()

                if transcriber.device == "cpu" and transcriber._model is not None:
                    # Streaming transcription with per-segment progress
                    transcription = None
                    for update in transcriber._transcribe_cpu_streaming(audio_path):
                        if update["done"]:
                            transcription = update["result"]
                        else:
                            yield (
                                _step(1, "Transcribing",
                                      update["desc"],
                                      progress=update["progress"]),
                                results,
                            )
                    transcription["duration_seconds"] = time.time() - t0
                else:
                    yield (_step(1, "Transcribing", "Using GPU..."), results)
                    transcription = transcriber.transcribe(audio_path)

                results["transcript_raw"] = transcription["text"]
                results["timings"]["transcription"] = time.time() - t0

                raw_path = os.path.join(output_dir, "transcript_raw.txt")
                self._save_text(results["transcript_raw"], raw_path)
                results["all_files"]["transcript_raw.txt"] = raw_path

                logger.info(
                    "Transcription completed in %.1f seconds",
                    results["timings"]["transcription"],
                )
            except Exception as e:
                logger.error("Transcription failed: %s", e)
                results["errors"].append(f"Transcription failed: {e}")
                yield (f"Transcription failed: {e}", results)
                return

            # ============================================================
            # Step 2: Clean text
            # ============================================================
            t0 = time.time()
            try:
                clean_result = None
                for update in self._get_cleaner().clean_streaming(
                    results["transcript_raw"],
                    api_key=gemini_api_key,
                ):
                    if update["done"]:
                        clean_result = update["result"]
                    else:
                        desc = update.get("desc", "")
                        progress = update.get("progress")
                        yield (
                            _step(2, "Cleaning text", desc, progress=progress),
                            results,
                        )

                results["transcript_clean"] = clean_result["best"]
                results["timings"]["cleanup"] = time.time() - t0

                clean_path = os.path.join(output_dir, "transcript_clean.txt")
                self._save_text(results["transcript_clean"], clean_path)
                results["all_files"]["transcript_clean.txt"] = clean_path
            except Exception as e:
                logger.error("Text cleanup failed: %s", e)
                results["errors"].append(f"Text cleanup failed: {e}")
                results["transcript_clean"] = results["transcript_raw"]

            # ============================================================
            # Step 3: Translate
            # ============================================================
            yield (_step(3, "Translating", "Preparing translation backend..."), results)

            t0 = time.time()
            text_to_translate = results["transcript_clean"] or results["transcript_raw"]
            try:
                translator = self._get_translator()

                num_langs = len(target_languages)
                for i, lang in enumerate(target_languages):
                    try:
                        for update in translator.translate_text_streaming(
                            text_to_translate,
                            "Catalan",
                            lang,
                            api_key=gemini_api_key,
                        ):
                            if update["done"]:
                                results["translations"][lang] = update["result"]
                            else:
                                # Combined progress: language + batch within language
                                lang_base = i / num_langs
                                lang_portion = 1 / num_langs
                                total_frac = lang_base + lang_portion * update["progress"]
                                backend = update.get("backend")
                                detail = (
                                    f"{lang}"
                                    + (f" ({backend})" if backend else "")
                                    + f" - batch {update['batch']}"
                                    f"/{update['total']}"
                                )
                                yield (
                                    _step(3, "Translating", detail,
                                          progress=total_frac),
                                    results,
                                )

                        # Save translated file
                        translated = results["translations"].get(lang, "")
                        if translated and not translated.startswith("[Translation"):
                            filename = f"translation_{lang.lower()}.txt"
                            filepath = os.path.join(output_dir, filename)
                            self._save_text(translated, filepath)
                            results["all_files"][filename] = filepath
                    except Exception as e:
                        logger.error("Translation to %s failed: %s", lang, e)
                        results["translations"][lang] = (
                            f"[Translation to {lang} failed: {e}]"
                        )

                results["timings"]["translation"] = time.time() - t0
            except Exception as e:
                logger.error("Translation failed: %s", e)
                results["errors"].append(f"Translation failed: {e}")

            # ============================================================
            # Step 4: Summarize (per translated language)
            # ============================================================
            t0 = time.time()
            num_summary_langs = len(target_languages)
            for lang_idx, lang in enumerate(target_languages):
                translated_text = results["translations"].get(lang, "")
                if not translated_text or translated_text.startswith("[Translation"):
                    continue

                try:
                    summary_data = None
                    for update in self._get_summarizer().summarize_streaming(
                        translated_text,
                        lang,
                        api_key=gemini_api_key,
                    ):
                        if update["done"]:
                            summary_data = update["result"]
                        else:
                            desc = update.get("desc", "")
                            sub_progress = update.get("progress", 0.5)
                            lang_base = lang_idx / num_summary_langs
                            lang_portion = 1 / num_summary_langs
                            total_frac = lang_base + lang_portion * sub_progress
                            yield (
                                _step(4, "Summarizing",
                                      f"{lang} - {desc}",
                                      progress=total_frac),
                                results,
                            )

                    raw = summary_data.get("raw_summary") if summary_data else None
                    results["summaries"][lang] = raw
                    results["summaries_data"][lang] = summary_data or {}

                    if raw:
                        filename = f"summary_{lang.lower()}.md"
                        filepath = os.path.join(output_dir, filename)
                        self._save_text(raw, filepath)
                        results["all_files"][filename] = filepath
                except Exception as e:
                    logger.error("Summarization for %s failed: %s", lang, e)
                    results["errors"].append(f"Summarization ({lang}) failed: {e}")

            results["timings"]["summarization"] = time.time() - t0

            # Build combined summary for UI display
            summary_parts = []
            for lang in target_languages:
                raw = results["summaries"].get(lang)
                if raw:
                    summary_parts.append(f"## {lang}\n\n{raw}")
            results["summary"] = "\n\n---\n\n".join(summary_parts) if summary_parts else None

            # ============================================================
            # Step 5: Generate slides (per language)
            # ============================================================
            yield (_step(5, "Creating slides"), results)

            t0 = time.time()
            slides_created = 0
            audio_name = os.path.splitext(os.path.basename(audio_path))[0]
            for lang in target_languages:
                summary_data = results.get("summaries_data", {}).get(lang, {})
                if not (summary_data.get("main_topics") or summary_data.get("sections")):
                    continue

                try:
                    slides_path = os.path.join(
                        output_dir, f"lecture_slides_{lang.lower()}.pptx"
                    )
                    self._slide_generator.generate(
                        summary_data,
                        title=f"{audio_name} ({lang})",
                        output_path=slides_path,
                    )
                    results["all_files"][f"lecture_slides_{lang.lower()}.pptx"] = slides_path
                    slides_created += 1
                except Exception as e:
                    logger.error("Slide generation for %s failed: %s", lang, e)
                    results["errors"].append(f"Slides ({lang}) failed: {e}")

            if slides_created == 0:
                results["errors"].append("Slides skipped: no summary data available")
            results["timings"]["slides"] = time.time() - t0

            # ============================================================
            # Create ZIP of all output files
            # ============================================================
            if results["all_files"]:
                try:
                    zip_path = os.path.join(output_dir, "lecture_all_files.zip")
                    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                        for filename, filepath in results["all_files"].items():
                            zf.write(filepath, filename)
                    results["zip_path"] = zip_path
                except Exception as e:
                    logger.error("ZIP creation failed: %s", e)

            # ============================================================
            # Save to persistent outputs/ folder
            # ============================================================
            try:
                save_dir, saved_files, persistent_zip_path = self._save_to_outputs(
                    audio_path,
                    results,
                    username=username,
                )
                results["save_dir"] = save_dir
                results["all_files"] = saved_files
                if persistent_zip_path:
                    results["zip_path"] = persistent_zip_path
            except Exception as e:
                logger.error("Failed to save outputs: %s", e)
                results["errors"].append(f"Save to outputs/ failed: {e}")

            # Build timing summary
            timing_parts = [f"{k}: {v:.1f}s" for k, v in results["timings"].items()]
            status = "Done! " + " | ".join(timing_parts) if timing_parts else "Done!"

            if results["errors"]:
                logger.warning("Pipeline completed with errors: %s", results["errors"])
            else:
                logger.info("Pipeline completed successfully")

            yield (status, results)
        finally:
            shutil.rmtree(output_dir, ignore_errors=True)
