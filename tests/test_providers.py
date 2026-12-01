import asyncio
import json

import httpx
from openai import AsyncOpenAI

from research_pilot.models import Draft
from research_pilot.providers import ModelPrompt, OpenAIModel, TavilySearch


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
