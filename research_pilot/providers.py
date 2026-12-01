import json
import os
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import httpx
from openai import APIError, AsyncOpenAI
from pydantic import HttpUrl, ValidationError

from .models import StructuredOutput

Output = TypeVar("Output", bound=StructuredOutput)


class ProviderError(RuntimeError):
    """A user-facing provider failure without credentials or response bodies."""


@dataclass(frozen=True)
class ModelPrompt(Generic[Output]):
    instructions: str
    data: str
    output: type[Output]

    @property
    def response_format(self) -> dict:
        return {
            "type": "json_schema",
            "json_schema": {
                "name": self.output.__name__,
                "strict": True,
                "schema": self.output.model_json_schema(),
            },
        }

    @property
    def input_allowance(self) -> int:
        # UTF-8 bytes bound text tokens for byte-level tokenizers. Reserve room
        # for the provider's message framing and structured-output overhead.
        schema = json.dumps(self.response_format, ensure_ascii=False)
        return len((self.instructions + self.data + schema).encode("utf-8")) + 512


@dataclass(frozen=True)
class ModelReply(Generic[Output]):
    value: Output | None
    tokens: int | None
    error: str = ""


class ModelClient(Protocol):
    async def generate(
        self, prompt: ModelPrompt[Output], max_completion_tokens: int
    ) -> ModelReply[Output]: ...


@dataclass(frozen=True)
class SearchHit:
    url: HttpUrl
    title: str


class SearchClient(Protocol):
    async def search(self, query: str, limit: int) -> list[SearchHit]: ...

    async def fetch(self, hits: list[SearchHit]) -> dict[str, str]: ...


class OpenAIModel:
    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model

    async def generate(
        self, prompt: ModelPrompt[Output], max_completion_tokens: int
    ) -> ModelReply[Output]:
        key = os.getenv("OPENAI_API_KEY")
        if not key:
            raise ProviderError(
                "Set OPENAI_API_KEY in .env to run the research agents."
            )
        try:
            async with AsyncOpenAI(api_key=key, max_retries=0) as client:
                response = await client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": prompt.instructions},
                        {"role": "user", "content": prompt.data},
                    ],
                    response_format=prompt.response_format,
                    max_completion_tokens=max_completion_tokens,
                )
        except APIError as exc:
            raise ProviderError(
                f"OpenAI request failed ({type(exc).__name__})."
            ) from exc

        tokens = response.usage.total_tokens if response.usage else None
        if not response.choices:
            return ModelReply(None, tokens, "The model returned no response.")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            return ModelReply(
                None, tokens, "The response reached its output token limit."
            )
        if choice.message.refusal or not choice.message.content:
            return ModelReply(
                None, tokens, "The model declined to produce structured output."
            )
        try:
            return ModelReply(
                prompt.output.model_validate_json(choice.message.content), tokens
            )
        except ValidationError:
            return ModelReply(
                None, tokens, "The response did not match the output schema."
            )


class TavilySearch:
    async def _post(self, endpoint: str, payload: dict) -> dict:
        key = os.getenv("TAVILY_API_KEY")
        if not key:
            raise ProviderError("Set TAVILY_API_KEY in .env to retrieve web sources.")
        try:
            async with httpx.AsyncClient(
                base_url="https://api.tavily.com", timeout=30
            ) as client:
                response = await client.post(
                    endpoint, json=payload, headers={"Authorization": f"Bearer {key}"}
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Tavily returned HTTP {exc.response.status_code}."
            ) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ProviderError("Tavily did not return a usable response.") from exc
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise ProviderError("Tavily returned an unexpected response format.")
        return data

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        data = await self._post(
            "/search",
            {"query": query, "max_results": limit, "search_depth": "basic"},
        )
        hits = []
        for row in data["results"]:
            url = _source_url(row)
            if url is not None:
                title = row.get("title")
                hits.append(
                    SearchHit(
                        url, title.strip()[:160] if isinstance(title, str) else ""
                    )
                )
        return hits[:limit]

    async def fetch(self, hits: list[SearchHit]) -> dict[str, str]:
        urls = {str(hit.url) for hit in hits}
        data = await self._post(
            "/extract",
            {"urls": sorted(urls), "extract_depth": "basic", "format": "text"},
        )
        pages = {}
        for row in data["results"]:
            url = _source_url(row)
            if url is None or str(url) not in urls:
                continue
            content = row.get("raw_content")
            if isinstance(content, str) and content.strip():
                pages[str(url)] = content.strip()
        return pages


def _source_url(row: object) -> HttpUrl | None:
    if not isinstance(row, dict) or not isinstance(row.get("url"), str):
        return None
    try:
        url = HttpUrl(row["url"])
    except ValidationError:
        return None
    return url if url.username is None and url.password is None else None
