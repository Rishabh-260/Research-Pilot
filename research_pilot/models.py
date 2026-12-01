from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints
from typing import Annotated


class StructuredOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


ClaimText = Annotated[str, StringConstraints(min_length=1, max_length=350)]
SearchQuery = Annotated[str, StringConstraints(max_length=240)]
ClaimKind = Literal["empirical", "definition", "causal", "forecast", "opinion"]
Verdict = Literal["supported", "unsupported", "contradicted"]


class Citation(StructuredOutput):
    source_id: str = Field(pattern=r"^S[1-9][0-9]*$")
    quote: str = Field(min_length=12, max_length=450)


class CandidateClaim(StructuredOutput):
    statement: ClaimText
    kind: ClaimKind
    citations: list[Citation] = Field(max_length=3)


class Draft(StructuredOutput):
    claims: list[CandidateClaim] = Field(max_length=6)


class Assessment(StructuredOutput):
    claim_id: str = Field(pattern=r"^C[1-9][0-9]*$")
    verdict: Verdict
    reason: str = Field(min_length=1, max_length=350)
    search_query: SearchQuery


class Critique(StructuredOutput):
    assessments: list[Assessment] = Field(max_length=6)


class Source(BaseModel):
    id: str
    url: HttpUrl
    title: str
    text: str


class Evidence(BaseModel):
    source_id: str
    url: HttpUrl
    title: str
    quote: str


class ReviewedClaim(BaseModel):
    id: str
    statement: ClaimText
    kind: ClaimKind
    verdict: Verdict
    reason: str
    evidence: list[Evidence]


class Limits(BaseModel):
    max_revisions: int = Field(default=2, ge=0, le=5)
    max_tokens: int = Field(default=60_000, ge=1_000, le=200_000)
    max_seconds: int = Field(default=90, ge=1, le=300)


class ResearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=500)
    limits: Limits = Field(default_factory=Limits)


class ReviewDecision(BaseModel):
    approved: bool = Field(strict=True)
    note: str = Field(default="", max_length=1_000)


RunStatus = Literal["running", "awaiting_review", "approved", "rejected", "incomplete"]
StopReason = Literal[
    "all_claims_supported",
    "no_claims",
    "no_supported_claims",
    "no_sources",
    "iteration_limit",
    "token_limit",
    "time_limit",
    "provider_error",
]


class TraceEvent(BaseModel):
    stage: str
    iteration: int
    elapsed_ms: int
    outcome: Literal["ok", "partial", "empty", "error", "limit"]
    tokens: int | None = None
    charged_tokens: int = 0
    detail: str = ""


class RunState(BaseModel):
    question: str
    limits: Limits
    deadline: float
    status: RunStatus
    stop_reason: StopReason | None
    sources: list[Source]
    draft: Draft
    review: list[ReviewedClaim]
    search_queries: list[str]
    follow_up: list[str]
    revisions: int
    trace: list[TraceEvent]
    decision: ReviewDecision | None


class RunReport(BaseModel):
    run_id: str
    question: str
    limits: Limits
    status: RunStatus
    stop_reason: StopReason | None
    sources: list[Source]
    review: list[ReviewedClaim]
    revisions: int
    trace: list[TraceEvent]
    decision: ReviewDecision | None

    @property
    def supported_claims(self) -> list[ReviewedClaim]:
        return [claim for claim in self.review if claim.verdict == "supported"]

    @property
    def published_claims(self) -> list[ReviewedClaim]:
        return self.supported_claims if self.status == "approved" else []

    @property
    def reported_tokens(self) -> int:
        return sum(event.tokens or 0 for event in self.trace)

    @property
    def charged_tokens(self) -> int:
        return sum(event.charged_tokens for event in self.trace)

    @property
    def work_ms(self) -> int:
        return sum(event.elapsed_ms for event in self.trace)
