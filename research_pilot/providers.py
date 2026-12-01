import json
import os
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

import httpx
from openai import APIError, AsyncOpenAI
from pydantic import HttpUrl, ValidationError

from .models import StructuredOutput

Output = TypeVar("Output", bound=StructuredOutput)
GEMINI_NEON = "gemini-4-neon"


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


class GeminiModel:
    def __init__(self, model: str = GEMINI_NEON) -> None:
        self.model = model.removeprefix("models/")

    async def generate(
        self, prompt: ModelPrompt[Output], max_completion_tokens: int
    ) -> ModelReply[Output]:
        key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise ProviderError(
                "Set GEMINI_API_KEY in .env to run the research agents."
            )

        config = {
            "maxOutputTokens": max_completion_tokens,
            "responseFormat": {
                "text": {
                    "mimeType": "APPLICATION_JSON",
                    "schema": prompt.output.model_json_schema(),
                },
            },
        }
        if self.model == GEMINI_NEON:
            config["thinkingConfig"] = {"thinkingLevel": "LOW"}

        try:
            async with httpx.AsyncClient(
                base_url="https://generativelanguage.googleapis.com", timeout=300
            ) as client:
                response = await client.post(
                    f"/v1beta/models/{self.model}:generateContent",
                    headers={"x-goog-api-key": key},
                    json={
                        "systemInstruction": {"parts": [{"text": prompt.instructions}]},
                        "contents": [
                            {"role": "user", "parts": [{"text": prompt.data}]}
                        ],
                        "generationConfig": config,
                    },
                )
                response.raise_for_status()
                data = response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            message = f"Gemini returned HTTP {status}."
            if status in (401, 403) and self.model == GEMINI_NEON:
                message += " Check that GEMINI_API_KEY belongs to a paid-tier Gemini API project."
            raise ProviderError(message) from exc
        except (httpx.RequestError, ValueError) as exc:
            raise ProviderError("Gemini did not return a usable response.") from exc

        if not isinstance(data, dict):
            raise ProviderError("Gemini returned an unexpected response format.")
        usage = data.get("usageMetadata")
        total = usage.get("totalTokenCount") if isinstance(usage, dict) else None
        tokens = total if type(total) is int and total >= 0 else None
        candidates = data.get("candidates")
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(candidates[0], dict)
        ):
            return ModelReply(None, tokens, "Gemini returned no response candidate.")

        candidate = candidates[0]
        if candidate.get("finishReason") == "MAX_TOKENS":
            return ModelReply(
                None, tokens, "The response reached its output token limit."
            )
        if candidate.get("finishReason") != "STOP":
            return ModelReply(
                None, tokens, "Gemini did not complete a structured response."
            )

        content = candidate.get("content")
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            return ModelReply(None, tokens, "Gemini returned no response text.")
        output = "".join(
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and not part.get("thought")
        )
        return _parse_output(prompt, output, tokens)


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
        return _parse_output(prompt, choice.message.content, tokens)


def _parse_output(
    prompt: ModelPrompt[Output], output: str, tokens: int | None
) -> ModelReply[Output]:
    try:
        return ModelReply(prompt.output.model_validate_json(output), tokens)
    except ValidationError:
        return ModelReply(None, tokens, "The response did not match the output schema.")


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
