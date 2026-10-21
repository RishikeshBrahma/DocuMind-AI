"""Offline checks for configurable Groq model selection and request payloads."""
import asyncio
from types import SimpleNamespace

import app.ai.groq_client as groq_client_module
from app.config import Settings, settings


ACTIVE_TEST_MODEL = "openai/gpt-oss-120b"


def test_default_settings_select_current_supported_groq_model_without_loading_dotenv():
    assert Settings(_env_file=None).GROQ_MODEL == ACTIVE_TEST_MODEL


def test_groq_client_builds_chat_request_with_configured_model_and_supported_token_field(monkeypatch):
    captured = {}

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="mock response")
            )])

    fake_provider = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )
    monkeypatch.setattr(groq_client_module, "Groq", lambda *, api_key: fake_provider)
    client = groq_client_module.GroqClient(
        api_key="test-only-key", model=ACTIVE_TEST_MODEL
    )

    result = asyncio.run(client.complete(
        prompt="user prompt",
        system_prompt="system prompt",
        temperature=0.1,
        max_tokens=321,
    ))

    assert result == "mock response"
    assert captured == {
        "model": ACTIVE_TEST_MODEL,
        "messages": [
            {"role": "system", "content": "system prompt"},
            {"role": "user", "content": "user prompt"},
        ],
        "temperature": 0.1,
        "max_completion_tokens": 321,
    }


def test_dependency_constructs_groq_client_with_effective_configured_model(monkeypatch):
    import app.dependencies as dependencies

    captured = {}

    class FakeCompletions:
        @staticmethod
        def create(**kwargs):
            captured.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content="mock response")
            )])

    fake_provider = SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    )

    monkeypatch.setattr(settings, "GROQ_API_KEY", "test-only-key")
    monkeypatch.setattr(settings, "GROQ_MODEL", ACTIVE_TEST_MODEL)
    monkeypatch.setattr(groq_client_module, "Groq", lambda *, api_key: fake_provider)

    client = dependencies.get_groq_client()
    result = asyncio.run(client.complete("configured prompt"))

    assert result == "mock response"
    assert captured["model"] == ACTIVE_TEST_MODEL
    assert captured["messages"] == [{"role": "user", "content": "configured prompt"}]
