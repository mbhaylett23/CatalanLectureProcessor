"""Defense-in-depth runtime guards for cloud LLM backends in IQS mode."""

import sys
import types

from core import cleaner as cleaner_module
from core import summarizer as summarizer_module
from core import translator as translator_module


class _FakeNLLBTranslator:
    def __init__(self):
        self.calls = 0

    def translate_text_streaming(self, text, source_lang, target_lang):
        self.calls += 1
        yield {"done": True, "result": "local nllb", "backend": "NLLB"}

    def unload(self):
        return None


class _FailingGeminiTranslator:
    def translate_text_streaming(self, *args, **kwargs):
        raise AssertionError("Gemini translator must not be called in IQS mode")


def _install_failing_hf_module(monkeypatch):
    class FailingInferenceClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("InferenceClient must not be used in IQS mode")

    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        types.SimpleNamespace(InferenceClient=FailingInferenceClient),
    )


def test_no_external_api_call_in_iqs_mode_translator(monkeypatch):
    monkeypatch.setattr(translator_module, "is_iqs_mode", lambda: True)
    monkeypatch.setattr(
        translator_module,
        "get_genai_client",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("get_genai_client must not be called")
        ),
    )
    monkeypatch.setattr(
        translator_module,
        "has_google_genai_api_key",
        lambda api_key=None: True,
    )

    translator = translator_module.Translator(device="cpu")
    translator._nllb = _FakeNLLBTranslator()
    translator._gemini = _FailingGeminiTranslator()

    updates = list(
        translator.translate_text_streaming(
            "Bon dia.",
            "Catalan",
            "English",
            api_key="AIzaSy" + "A" * 33,
        )
    )

    assert updates[-1]["backend"] == "NLLB"
    assert updates[-1]["result"] == "local nllb"
    assert translator._nllb.calls == 1


def test_no_external_api_call_in_iqs_mode_cleaner(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "b" * 36)
    monkeypatch.setattr(cleaner_module, "is_iqs_mode", lambda: True)
    monkeypatch.setattr(
        cleaner_module,
        "get_genai_client",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("get_genai_client must not be called")
        ),
    )
    monkeypatch.setattr(
        cleaner_module.requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            cleaner_module.requests.ConnectionError()
        ),
    )
    _install_failing_hf_module(monkeypatch)

    cleaner = cleaner_module.TextCleaner(llm_backend="hf_inference")
    result = cleaner.clean("Eh, doncs, avui parlarem.", api_key="AIzaSy" + "A" * 33)

    assert result["llm_cleaned"] is None
    assert result["llm_backend_used"] == "none"
    assert "avui" in result["best"].lower()


def test_no_external_api_call_in_iqs_mode_summarizer(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "b" * 36)
    monkeypatch.setattr(summarizer_module, "is_iqs_mode", lambda: True)
    monkeypatch.setattr(
        summarizer_module,
        "get_genai_client",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("get_genai_client must not be called")
        ),
    )
    monkeypatch.setattr(
        summarizer_module.requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            summarizer_module.requests.ConnectionError()
        ),
    )
    _install_failing_hf_module(monkeypatch)

    summarizer = summarizer_module.Summarizer(llm_backend="gemini")
    result = summarizer.summarize("Text to summarize.", api_key="AIzaSy" + "A" * 33)

    assert result == {
        "raw_summary": None,
        "main_topics": [],
        "detailed_summary": "",
        "key_terms": [],
        "sections": [],
    }

