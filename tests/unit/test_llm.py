"""Unit tests for the OpenRouter synthesis client (httpx mocked via respx)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def _fake_settings(base: str = "https://llm.example.com/v1") -> SimpleNamespace:
    return SimpleNamespace(
        openrouter_api_key=type("S", (), {"get_secret_value": lambda self: "sk-or"})(),
        openrouter_base_url=base,
        openrouter_chat_model="openai/gpt-4o-mini",
        eval_judge_model="qwen/qwen-2.5-72b-instruct",
    )


def test_synthesize_posts_chat_completions_and_returns_content(monkeypatch) -> None:
    import asyncio

    import respx

    import rag.llm.openrouter as or_mod

    monkeypatch.setattr(or_mod, "settings", _fake_settings())
    captured: dict[str, object] = {}

    def _matcher(request):
        captured["body"] = request.read()
        captured["headers"] = dict(request.headers)
        return respx.MockResponse(
            json={"choices": [{"message": {"role": "assistant", "content": "20 days [1]"}}]}
        )

    with respx.mock(base_url="https://llm.example.com/v1") as mock:
        mock.post("/chat/completions").mock(side_effect=_matcher)
        answer = asyncio.run(or_mod.OpenRouterClient().synthesize("How much leave?", "[1] 20 days"))

    assert answer == "20 days [1]"
    import json

    body = json.loads(captured["body"])
    assert body["model"] == "openai/gpt-4o-mini"
    assert body["messages"][0]["role"] == "system"
    assert body["messages"][1]["role"] == "user"
    assert "How much leave?" in body["messages"][1]["content"]
    assert "[1] 20 days" in body["messages"][1]["content"]
    assert body["temperature"] == 0.2


def test_synthesize_raises_on_non_200(monkeypatch) -> None:
    import asyncio

    import respx

    import rag.llm.openrouter as or_mod
    from rag.core.exceptions import LLMError

    monkeypatch.setattr(or_mod, "settings", _fake_settings())
    with respx.mock(base_url="https://llm.example.com/v1") as mock:
        mock.post("/chat/completions").respond(status_code=429, text="rate limited")
        with pytest.raises(LLMError):
            asyncio.run(or_mod.OpenRouterClient().synthesize("q", "ctx"))


def test_synthesize_raises_on_malformed_body(monkeypatch) -> None:
    import asyncio

    import respx

    import rag.llm.openrouter as or_mod
    from rag.core.exceptions import LLMError

    monkeypatch.setattr(or_mod, "settings", _fake_settings())
    with respx.mock(base_url="https://llm.example.com/v1") as mock:
        mock.post("/chat/completions").respond(json={"oops": "no choices"})
        with pytest.raises(LLMError):
            asyncio.run(or_mod.OpenRouterClient().synthesize("q", "ctx"))


def test_synthesize_missing_key_raises(monkeypatch) -> None:
    import rag.llm.openrouter as or_mod
    from rag.core.exceptions import LLMError

    fake = _fake_settings()
    fake.openrouter_api_key = type("S", (), {"get_secret_value": lambda self: ""})()
    monkeypatch.setattr(or_mod, "settings", fake)
    with pytest.raises(LLMError):
        or_mod.OpenRouterClient()


def test_judge_uses_eval_judge_model(monkeypatch) -> None:
    import asyncio

    import respx

    import rag.llm.openrouter as or_mod

    monkeypatch.setattr(or_mod, "settings", _fake_settings())
    captured: dict[str, object] = {}

    def _matcher(request):
        captured["body"] = request.read()
        return respx.MockResponse(json={"choices": [{"message": {"content": '{"score":0.9}'}}]})

    with respx.mock(base_url="https://llm.example.com/v1") as mock:
        mock.post("/chat/completions").mock(side_effect=_matcher)
        out = asyncio.run(or_mod.OpenRouterClient().judge("sys", "usr"))

    assert out == '{"score":0.9}'
    import json

    assert json.loads(captured["body"])["model"] == "qwen/qwen-2.5-72b-instruct"
