from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import cast

import pytest
from pydantic import HttpUrl

from research_pilot.models import Assessment, CandidateClaim, Citation, Critique, Draft
from research_pilot.providers import (
    ModelPrompt,
    ModelReply,
    Output,
    ProviderError,
    SearchHit,
)
from research_pilot.service import ResearchPilot

QUESTION = "What do tree canopies do to summer surface temperatures?"
TARGET = "study tree canopy shaded asphalt summer surface temperature"
QUOTE = "Shaded surfaces averaged three degrees cooler during summer afternoons."
FOLLOW_UP_QUOTE = "The study found no consistent change in indoor temperatures."
FIRST = SearchHit(HttpUrl("https://example.org/field-study"), "Outdoor field study")
SECOND = SearchHit(HttpUrl("https://example.org/review"), "Evidence review")

VALID_CLAIM = CandidateClaim(
    statement="Shaded surfaces were three degrees cooler on average during summer afternoons.",
    kind="empirical",
    citations=[Citation(source_id="S1", quote=QUOTE)],
)
WEAK_CLAIM = CandidateClaim(
    statement="Tree canopies lower indoor temperatures everywhere.",
    kind="causal",
    citations=[],
)
SUPPORTED = Assessment(
    claim_id="C1",
    verdict="supported",
    reason="The page reports the same finding.",
    search_query="",
)
UNSUPPORTED = Assessment(
    claim_id="C2",
    verdict="unsupported",
    reason="The page measured outdoor surfaces.",
    search_query=TARGET,
)


class FakeModel:
    def __init__(self, *outputs: Draft | Critique) -> None:
        self.outputs = iter(outputs)
        self.calls: list[tuple[type, int, str]] = []

    async def generate(
        self, prompt: ModelPrompt[Output], max_completion_tokens: int
    ) -> ModelReply[Output]:
        self.calls.append((prompt.output, max_completion_tokens, prompt.data))
        value = next(self.outputs)
        assert isinstance(value, prompt.output)
        return ModelReply(cast(Output, value), 450)


class FakeSearch:
    def __init__(self) -> None:
        self.searches: list[str] = []
        self.fetches: list[list[SearchHit]] = []
        self.failed_queries: set[str] = set()
        self.pages: dict[str, str] = {
            str(FIRST.url): QUOTE,
            str(SECOND.url): FOLLOW_UP_QUOTE,
        }
        self.before_search: Callable[[], Awaitable[None]] | None = None
        self.fetch_error = False

    async def search(self, query: str, limit: int) -> list[SearchHit]:
        self.searches.append(query)
        if self.before_search:
            await self.before_search()
        if query in self.failed_queries:
            raise ProviderError("Simulated search outage.")
        return ([FIRST] if query == QUESTION else [FIRST, SECOND])[:limit]

    async def fetch(self, hits: list[SearchHit]) -> dict[str, str]:
        self.fetches.append(hits)
        if self.fetch_error:
            raise ProviderError("Simulated page-fetch outage.")
        return {
            str(hit.url): self.pages[str(hit.url)]
            for hit in hits
            if str(hit.url) in self.pages
        }


@pytest.fixture
def standard_run(tmp_path: Path) -> tuple[ResearchPilot, FakeModel, FakeSearch]:
    model = FakeModel(Draft(claims=[VALID_CLAIM]), Critique(assessments=[SUPPORTED]))
    web = FakeSearch()
    return ResearchPilot(tmp_path / "checkpoints.sqlite3", model, web), model, web
