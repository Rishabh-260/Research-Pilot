import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from research_pilot.models import Draft
from research_pilot.providers import (
    GeminiModel,
    ModelPrompt,
    OpenAIModel,
    ProviderError,
    TavilySearch,
)
from research_pilot.service import ResearchPilot


@pytest.mark.parametrize(
    "finish_reason,output,expected_error",
    [
        ("STOP", '{"claims": []}', ""),
        ("MAX_TOKENS", '{"claims":', "output token limit"),
        ("STOP", '{"claims": [{"statement": "Missing fields"}]}', "output schema"),
    ],
)
def test_gemini_neon_structured_output_and_thinking_usage(
    monkeypatch, finish_reason, output, expected_error
):
    monkeypatch.setenv("GEMINI_API_KEY", "mock-gemini-key")
    client_class = httpx.AsyncClient

    def answer(request: httpx.Request) -> httpx.Response:
        assert (
            request.url
            == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-neon:generateContent"
        )
        assert request.headers["x-goog-api-key"] == "mock-gemini-key"
        payload = json.loads(request.content)
        assert payload["systemInstruction"]["parts"] == [{"text": "Extract claims."}]
        assert payload["contents"][0]["parts"] == [{"text": "{}"}]
        config = payload["generationConfig"]
        assert config["thinkingConfig"] == {"thinkingLevel": "LOW"}
        assert config["maxOutputTokens"] == 321
        assert config["responseFormat"]["text"] == {
            "mimeType": "APPLICATION_JSON",
            "schema": Draft.model_json_schema(),
        }
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": finish_reason,
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Reasoning"},
                                {"text": output},
                            ]
                        },
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 70,
                    "candidatesTokenCount": 5,
                    "thoughtsTokenCount": 15,
                    "totalTokenCount": 90,
                },
            },
        )

    def client(**options):
        return client_class(transport=httpx.MockTransport(answer), **options)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    reply = asyncio.run(
        GeminiModel().generate(ModelPrompt("Extract claims.", "{}", Draft), 321)
    )
    assert reply.tokens == 90
    if expected_error:
        assert reply.value is None
        assert expected_error in reply.error
    else:
        assert reply.value == Draft(claims=[])


def test_gemini_requires_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        asyncio.run(
            GeminiModel().generate(ModelPrompt("Extract claims.", "{}", Draft), 321)
        )


@pytest.mark.parametrize(
    "configured_model,provider,model_id",
    [
        (None, GeminiModel, "gemini-4-neon"),
        ("models/gemini-4-neon", GeminiModel, "gemini-4-neon"),
        ("gpt-4o-mini", OpenAIModel, "gpt-4o-mini"),
    ],
)
def test_selects_gemini_by_default_and_supports_existing_model_ids(
    monkeypatch, configured_model, provider, model_id
):
    if configured_model is None:
        monkeypatch.delenv("RESEARCH_PILOT_MODEL", raising=False)
    else:
        monkeypatch.setenv("RESEARCH_PILOT_MODEL", configured_model)
    model = ResearchPilot.from_env().model
    assert isinstance(model, provider)
    assert model.model == model_id


def test_openai_passes_strict_schema_and_preserves_reported_usage(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "mock-key")

    def answer(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert request.url.path == "/v1/chat/completions"
        assert payload["max_completion_tokens"] == 321
        schema = payload["response_format"]["json_schema"]
        assert schema["strict"] is True
        assert schema["schema"]["additionalProperties"] is False
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"claims": []}'},
                    }
                ],
                "usage": {
                    "prompt_tokens": 70,
                    "completion_tokens": 5,
                    "total_tokens": 75,
                },
            },
        )

    def client(**options):
        transport = httpx.MockTransport(answer)
        return AsyncOpenAI(
            http_client=httpx.AsyncClient(transport=transport), **options
        )

    monkeypatch.setattr("research_pilot.providers.AsyncOpenAI", client)
    reply = asyncio.run(
        OpenAIModel().generate(ModelPrompt("Extract claims.", "{}", Draft), 321)
    )
    assert reply.value == Draft(claims=[])
    assert reply.tokens == 75


def test_tavily_search_and_extract_only_keep_requested_http_pages(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "mock-key")
    client_class = httpx.AsyncClient
    url = "https://example.org/report"

    def answer(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer mock-key"
        body = json.loads(request.content)
        if request.url.path == "/search":
            assert body["query"] == "What did the report find?"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"url": url, "title": "Field report"},
                        {"url": "file:///private.txt", "title": "Invalid"},
                    ]
                },
            )
        assert request.url.path == "/extract"
        assert body["urls"] == [url]
        return httpx.Response(
            200,
            json={
                "results": [
                    {"url": url, "raw_content": "The text of the field report."},
                    {
                        "url": "https://example.org/unrequested",
                        "raw_content": "Unrequested content",
                    },
                ]
            },
        )

    def client(**options):
        return client_class(transport=httpx.MockTransport(answer), **options)

    monkeypatch.setattr(httpx, "AsyncClient", client)

    async def retrieve() -> None:
        tavily = TavilySearch()
        hits = await tavily.search("What did the report find?", 4)
        assert [hit.title for hit in hits] == ["Field report"]
        assert await tavily.fetch(hits) == {url: "The text of the field report."}

    asyncio.run(retrieve())
