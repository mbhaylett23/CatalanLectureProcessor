import re

import pytest

from core import config


def test_model_revisions_dict_contains_all_referenced_models():
    required_models = {
        config.WHISPER_HF_MODEL,
        config.WHISPER_FASTER_MODEL,
        config.WHISPER_FASTER_FALLBACK,
        config.NLLB_MODEL,
    }

    assert required_models <= set(config.MODEL_REVISIONS)


def test_get_model_revision_raises_for_unknown_model():
    with pytest.raises(KeyError, match="not/a-real-model"):
        config.get_model_revision("not/a-real-model")


def test_revision_shas_are_full_40_char_hex():
    for revision in config.MODEL_REVISIONS.values():
        assert re.fullmatch(r"[0-9a-f]{40}", revision)
