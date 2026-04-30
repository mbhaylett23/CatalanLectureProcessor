"""UI checks for hiding cloud-key controls in IQS mode."""

import importlib
import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _clear_ui_app_module():
    sys.modules.pop("ui.app", None)
    yield
    sys.modules.pop("ui.app", None)


def _install_fake_gradio(monkeypatch):
    gradio = types.ModuleType("gradio")
    block_stack = []

    class Component:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.label = kwargs.get("label")
            self.elem_id = kwargs.get("elem_id")
            self.visible = kwargs.get("visible", True)
            if block_stack:
                block_stack[-1].components.append(self)

        def change(self, *args, **kwargs):
            return self

        def click(self, *args, **kwargs):
            return self

        def select(self, *args, **kwargs):
            return self

    class Context:
        def __init__(self, *args, **kwargs):
            self.args = args
            self.kwargs = kwargs

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    class Blocks(Context):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.components = []

        def __enter__(self):
            block_stack.append(self)
            return self

        def __exit__(self, exc_type, exc, tb):
            block_stack.pop()
            return False

        def load(self, *args, **kwargs):
            return self

    class Textbox(Component):
        pass

    class State:
        def __init__(self, value=None):
            self.value = value

    gradio.Blocks = Blocks
    gradio.Tabs = Context
    gradio.Tab = Context
    gradio.Group = Context
    gradio.Markdown = Component
    gradio.Audio = Component
    gradio.CheckboxGroup = Component
    gradio.Textbox = Textbox
    gradio.Button = Component
    gradio.Dataframe = Component
    gradio.File = Component
    gradio.State = State
    gradio.Request = object
    gradio.SelectData = object
    gradio.Error = RuntimeError
    gradio.Warning = lambda *args, **kwargs: None
    gradio.update = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "gradio", gradio)
    return gradio


def _import_ui_app_with_stubs(monkeypatch):
    gradio = _install_fake_gradio(monkeypatch)
    pipeline_stub = types.ModuleType("core.pipeline")

    class LectureProcessor:
        def __init__(self, *args, **kwargs):
            pass

    pipeline_stub.LectureProcessor = LectureProcessor
    monkeypatch.setitem(sys.modules, "core.pipeline", pipeline_stub)
    sys.modules.pop("ui.app", None)
    return importlib.import_module("ui.app"), gradio


def _gemini_textboxes(app, textbox_cls):
    return [
        component
        for component in app.components
        if isinstance(component, textbox_cls)
        and (
            component.elem_id == "gemini-api-key"
            or component.label == "Optional Gemini API key"
        )
    ]


def test_iqs_mode_hides_gemini_api_key_textbox(monkeypatch):
    monkeypatch.setenv("IQS_MODE", "1")
    ui_app, gradio = _import_ui_app_with_stubs(monkeypatch)

    app = ui_app.create_app(mode="desktop")

    assert _gemini_textboxes(app, gradio.Textbox) == []


def test_non_iqs_mode_shows_gemini_api_key_textbox(monkeypatch):
    monkeypatch.delenv("IQS_MODE", raising=False)
    ui_app, gradio = _import_ui_app_with_stubs(monkeypatch)

    app = ui_app.create_app(mode="desktop")
    textboxes = _gemini_textboxes(app, gradio.Textbox)

    assert len(textboxes) == 1
    assert textboxes[0].visible is True
