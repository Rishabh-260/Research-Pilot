import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from research_pilot.models import (
    Assessment,
    CandidateClaim,
    Citation,
    Critique,
    Draft,
    Limits,
    ResearchRequest,
    ReviewDecision,
)
from research_pilot.service import ResearchPilot, RunError

from conftest import (
    FIRST,
    FOLLOW_UP_QUOTE,
    QUESTION,
    QUOTE,
    SECOND,
    SUPPORTED,
    TARGET,
    UNSUPPORTED,
    VALID_CLAIM,
    WEAK_CLAIM,
    FakeModel,
    FakeSearch,
)


@pytest.mark.parametrize("approve", [True, False])
def test_resume_from_sqlite(standard_run, approve):
    pilot, model, web = standard_run
    report = pilot.start(ResearchRequest(question=QUESTION))

    assert report.status == "awaiting_review"
    assert report.stop_reason == "all_claims_supported"
    assert not report.published_claims
    assert report.supported_claims[0].evidence[0].url == FIRST.url
    assert report.reported_tokens == 900
    assert report.charged_tokens == 900
    assert [event.stage for event in report.trace] == [
        "search",
        "page fetch",
        "extract",
        "critic",
    ]

    reopened = ResearchPilot(pilot.db, FakeModel(), FakeSearch())
    assert reopened.get(report.run_id) == report
    final = reopened.resume(
        report.run_id, ReviewDecision(approved=approve, note="Sources checked")
    )
    assert final.status == ("approved" if approve else "rejected")
    assert len(final.published_claims) == int(approve)
    assert final.decision.note == "Sources checked"
    assert final.trace[-1].stage == "human review"
    assert len(model.calls) == 2
    assert web.searches == [QUESTION]
    assert not reopened.web.searches
    with pytest.raises(RunError, match="no longer waiting"):
        reopened.resume(report.run_id, ReviewDecision(approved=not approve))


def test_concurrent_review_can_commit_only_once(standard_run):
    pilot, _, _ = standard_run
    report = pilot.start(ResearchRequest(question=QUESTION))

    def review(approved: bool) -> str:
        try:
            return pilot.resume(report.run_id, ReviewDecision(approved=approved)).status
        except RunError:
            return "review closed"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(review, [True, False]))
    assert outcomes.count("review closed") == 1
    assert pilot.get(report.run_id).status in {"approved", "rejected"}


@pytest.mark.parametrize("fail_target", [False, True])
def test_critic_triggers_targeted_research_and_rechecks_revision(
    tmp_path: Path, fail_target: bool
):
    web = FakeSearch()
    revised_claims = [VALID_CLAIM]
    revised_assessments = [SUPPORTED]
    if fail_target:
        web.failed_queries.add(TARGET)
    else:
        revised_claims.append(
            CandidateClaim(
                statement="The evidence review found no consistent change in indoor temperatures.",
                kind="empirical",
                citations=[Citation(source_id="S2", quote=FOLLOW_UP_QUOTE)],
            )
        )
        revised_assessments.append(
            Assessment(
                claim_id="C2",
                verdict="supported",
                search_query="",
                reason="The evidence review reports this qualified finding.",
            )
        )
    model = FakeModel(
        Draft(claims=[VALID_CLAIM, WEAK_CLAIM]),
        Critique(assessments=[SUPPORTED, UNSUPPORTED]),
        Draft(claims=revised_claims),
        Critique(assessments=revised_assessments),
    )
    pilot = ResearchPilot(tmp_path / "checkpoints.sqlite3", model, web)
    report = pilot.start(ResearchRequest(question=QUESTION))

    assert report.status == "awaiting_review"
    assert report.revisions == 1
    assert web.searches == [QUESTION, TARGET]
    assert [call[0] for call in model.calls] == [Draft, Critique, Draft, Critique]
    assert UNSUPPORTED.reason in model.calls[2][2]
    if fail_target:
        assert any(
            event.outcome == "error" and event.stage == "search"
            for event in report.trace
        )
    else:
        assert web.fetches == [[FIRST], [SECOND]]
        assert [source.id for source in report.sources] == ["S1", "S2"]
        assert SECOND.title in model.calls[2][2]
        assert report.supported_claims[1].evidence[0].url == SECOND.url


@pytest.mark.parametrize("failed_step", ["search", "page fetch", "empty pages"])
def test_retrieval_failures_are_checkpointed(tmp_path: Path, failed_step: str):
    web = FakeSearch()
    if failed_step == "search":
        web.failed_queries.add(QUESTION)
    elif failed_step == "page fetch":
        web.fetch_error = True
    else:
        web.pages.clear()
    model = FakeModel()
    pilot = ResearchPilot(tmp_path / "checkpoints.sqlite3", model, web)
    report = pilot.start(ResearchRequest(question=QUESTION))

    assert report.status == "incomplete"
    assert report.stop_reason == (
        "no_sources" if failed_step == "empty pages" else "provider_error"
    )
    assert pilot.get(report.run_id) == report
    assert not model.calls


@pytest.mark.parametrize("max_revisions", [0, 2])
def test_revision_limit_omits_unsupported_claims(tmp_path: Path, max_revisions: int):
    draft = Draft(claims=[VALID_CLAIM, WEAK_CLAIM])
    critique = Critique(assessments=[SUPPORTED, UNSUPPORTED])
    model = FakeModel(*([draft, critique] * (1 + max_revisions)))
    pilot = ResearchPilot(tmp_path / "checkpoints.sqlite3", model, FakeSearch())
    report = pilot.start(
        ResearchRequest(question=QUESTION, limits=Limits(max_revisions=max_revisions))
    )

    assert report.revisions == max_revisions
    assert report.stop_reason == "iteration_limit"
    assert report.status == "awaiting_review"
    assert report.review[1].verdict == "unsupported"
    approved = pilot.resume(report.run_id, ReviewDecision(approved=True))
    assert [claim.statement for claim in approved.published_claims] == [
        VALID_CLAIM.statement
    ]


@pytest.mark.parametrize(
    "source_id,quote",
    [("S2", QUOTE), ("S1", "Shaded surfaces were ten degrees cooler.")],
)
def test_cannot_publish_a_fabricated_citation(
    tmp_path: Path, source_id: str, quote: str
):
    claim = VALID_CLAIM.model_copy(
        update={"citations": [Citation(source_id=source_id, quote=quote)]}
    )
    model = FakeModel(Draft(claims=[claim]), Critique(assessments=[SUPPORTED]))
    pilot = ResearchPilot(tmp_path / "checkpoints.sqlite3", model, FakeSearch())
    report = pilot.start(
        ResearchRequest(question=QUESTION, limits=Limits(max_revisions=0))
    )
    assert report.status == "incomplete"
    assert report.review[0].verdict == "unsupported"
    assert not report.supported_claims


def test_token_preflight_stops_before_an_unfunded_call(standard_run):
    pilot, model, _ = standard_run
    report = pilot.start(
        ResearchRequest(question=QUESTION, limits=Limits(max_tokens=1_000))
    )
    assert report.stop_reason == "token_limit"
    assert report.trace[-1].outcome == "limit"
    assert not model.calls
    assert report.charged_tokens == 0


def test_time_budget_cancels_in_flight_search(standard_run):
    pilot, model, web = standard_run
    cancelled = False

    async def slow_search() -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled = True
            raise

    web.before_search = slow_search
    report = pilot.start(
        ResearchRequest(question=QUESTION, limits=Limits(max_seconds=1))
    )
    assert report.stop_reason == "time_limit"
    assert cancelled
    assert not model.calls
    assert not web.fetches
