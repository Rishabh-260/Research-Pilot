import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Literal, TypeVar

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from .agents import (
    assess_draft,
    critique_prompt,
    extraction_prompt,
    revision_prompt,
    targeted_queries,
)
from .models import ReviewDecision, RunState, Source, StopReason, TraceEvent
from .providers import (
    ModelClient,
    ModelPrompt,
    Output,
    ProviderError,
    SearchClient,
    SearchHit,
)

Result = TypeVar("Result")
MAX_SOURCES = 8
PAGE_CHARACTERS = 2_000
MIN_OUTPUT_TOKENS = 300
MAX_OUTPUT_TOKENS = 2_400


def _within_deadline(deadline: float, work: Callable[[], Awaitable[Result]]) -> Result:
    async def call() -> Result:
        remaining = deadline - time.time()
        if remaining <= 0:
            raise TimeoutError
        async with asyncio.timeout(remaining):
            return await work()

    return asyncio.run(call())


def _elapsed(start: float) -> int:
    return round((time.perf_counter() - start) * 1_000)


def _checkpoint_update(state: RunState, **updates: Any) -> dict[str, Any]:
    return state.model_copy(update=updates).model_dump(
        mode="json", include=set(updates)
    )


def build_graph(
    model: ModelClient, web: SearchClient, checkpointer: SqliteSaver
) -> CompiledStateGraph:
    def generate(
        state: RunState, stage: str, iteration: int, prompt: ModelPrompt[Output]
    ) -> tuple[Output | None, TraceEvent, StopReason | None]:
        started = time.perf_counter()
        remaining = state.limits.max_tokens - sum(e.charged_tokens for e in state.trace)
        input_allowance = prompt.input_allowance
        completion = min(MAX_OUTPUT_TOKENS, remaining - input_allowance)
        if completion < MIN_OUTPUT_TOKENS:
            event = TraceEvent(
                stage=stage,
                iteration=iteration,
                elapsed_ms=_elapsed(started),
                outcome="limit",
                detail="The remaining budget could not fit this prompt and its response.",
            )
            return None, event, "token_limit"

        reservation = input_allowance + completion
        dispatched = False

        async def request():
            nonlocal dispatched
            dispatched = True
            return await model.generate(prompt, completion)

        try:
            reply = _within_deadline(state.deadline, request)
        except TimeoutError:
            event = TraceEvent(
                stage=stage,
                iteration=iteration,
                elapsed_ms=_elapsed(started),
                outcome="limit",
                charged_tokens=reservation if dispatched else 0,
                detail="The research deadline was reached.",
            )
            return None, event, "time_limit"
        except ProviderError as exc:
            event = TraceEvent(
                stage=stage,
                iteration=iteration,
                elapsed_ms=_elapsed(started),
                outcome="error",
                charged_tokens=reservation,
                detail=str(exc),
            )
            return None, event, "provider_error"

        charged = reservation if reply.tokens is None else reply.tokens
        event = TraceEvent(
            stage=stage,
            iteration=iteration,
            elapsed_ms=_elapsed(started),
            outcome="ok" if reply.value is not None else "error",
            tokens=reply.tokens,
            charged_tokens=charged,
            detail=reply.error,
        )
        if charged > remaining:
            event.outcome = "limit"
            event.detail = (
                "Provider-reported usage exceeded the remaining token budget."
            )
            return None, event, "token_limit"
        return reply.value, event, "provider_error" if reply.value is None else None

    def retrieve(state: RunState) -> dict:
        targeted = bool(state.review)
        iteration = state.revisions + 1 if targeted else 0
        queries = state.follow_up if targeted else [state.question]
        sources = list(state.sources)
        trace = list(state.trace)
        searched = list(state.search_queries)
        seen_urls = {str(source.url) for source in sources}
        stop: StopReason | None = None
        for query in queries:
            limit = min(MAX_SOURCES - len(sources), 3 if targeted else 4)
            if limit <= 0:
                break
            started = time.perf_counter()
            searched.append(query)
            try:
                results = _within_deadline(
                    state.deadline, lambda: web.search(query, limit)
                )
            except TimeoutError:
                trace.append(
                    TraceEvent(
                        stage="search",
                        iteration=iteration,
                        elapsed_ms=_elapsed(started),
                        outcome="limit",
                        detail="The research deadline was reached.",
                    )
                )
                stop = "time_limit"
                break
            except ProviderError as exc:
                trace.append(
                    TraceEvent(
                        stage="search",
                        iteration=iteration,
                        elapsed_ms=_elapsed(started),
                        outcome="error",
                        detail=f"{query} | {exc}",
                    )
                )
                continue

            hits: dict[str, SearchHit] = {}
            for result in results:
                url = str(result.url)
                if url not in seen_urls and len(hits) < limit:
                    hits.setdefault(url, result)
            trace.append(
                TraceEvent(
                    stage="search",
                    iteration=iteration,
                    elapsed_ms=_elapsed(started),
                    outcome="ok" if hits else "empty",
                    detail=f"{query} | {len(hits)} new URLs",
                )
            )
            if not hits:
                continue

            started = time.perf_counter()
            try:
                pages = _within_deadline(
                    state.deadline, lambda: web.fetch(list(hits.values()))
                )
            except TimeoutError:
                trace.append(
                    TraceEvent(
                        stage="page fetch",
                        iteration=iteration,
                        elapsed_ms=_elapsed(started),
                        outcome="limit",
                        detail="The research deadline was reached.",
                    )
                )
                stop = "time_limit"
                break
            except ProviderError as exc:
                trace.append(
                    TraceEvent(
                        stage="page fetch",
                        iteration=iteration,
                        elapsed_ms=_elapsed(started),
                        outcome="error",
                        detail=str(exc),
                    )
                )
                continue

            retrieved = 0
            for url, hit in hits.items():
                page = pages.get(url, "").strip()[:PAGE_CHARACTERS]
                if page:
                    sources.append(
                        Source(
                            id=f"S{len(sources) + 1}",
                            url=hit.url,
                            title=hit.title or url,
                            text=page,
                        )
                    )
                    seen_urls.add(url)
                    retrieved += 1
            trace.append(
                TraceEvent(
                    stage="page fetch",
                    iteration=iteration,
                    elapsed_ms=_elapsed(started),
                    outcome="ok"
                    if retrieved == len(hits)
                    else "partial"
                    if retrieved
                    else "empty",
                    detail=f"Retrieved page text for {retrieved} of {len(hits)} URLs.",
                )
            )

        if not sources and stop is None:
            stop = (
                "provider_error"
                if any(e.outcome == "error" for e in trace)
                else "no_sources"
            )
        return _checkpoint_update(
            state,
            sources=sources,
            search_queries=searched,
            stop_reason=stop,
            trace=trace,
        )

    def draft_claims(state: RunState) -> dict:
        revising = bool(state.review)
        iteration = state.revisions + int(revising)
        prompt = revision_prompt(state) if revising else extraction_prompt(state)
        draft, event, stop = generate(
            state, "revise" if revising else "extract", iteration, prompt
        )
        update = {"trace": [*state.trace, event], "stop_reason": stop}
        if revising and (event.charged_tokens or event.tokens is not None):
            update["revisions"] = iteration
        if draft is not None:
            if draft.claims:
                event.detail = f"Drafted {len(draft.claims)} claims."
                update["draft"] = draft
            else:
                event.detail = "The agent produced no relevant candidate claims."
                event.outcome = "empty"
                update["stop_reason"] = "no_claims"
        return _checkpoint_update(state, **update)

    def criticize(state: RunState) -> dict:
        critique, event, stop = generate(
            state, "critic", state.revisions, critique_prompt(state)
        )
        update = {"trace": [*state.trace, event], "stop_reason": stop}
        if critique is None:
            return _checkpoint_update(state, **update)

        review = assess_draft(state.draft, critique, state.sources)
        supported = sum(claim.verdict == "supported" for claim in review)
        event.detail = f"Verified {supported} of {len(review)} claims."
        update["review"] = review
        if supported == len(review):
            update["stop_reason"] = "all_claims_supported"
        elif state.revisions >= state.limits.max_revisions:
            update["stop_reason"] = "iteration_limit"
        elif state.deadline <= time.time():
            update["stop_reason"] = "time_limit"
        elif (
            sum(item.charged_tokens for item in update["trace"])
            >= state.limits.max_tokens
        ):
            update["stop_reason"] = "token_limit"
        else:
            update["follow_up"] = targeted_queries(state, critique, review)
        return _checkpoint_update(state, **update)

    def after_retrieval(state: RunState) -> Literal["finish", "draft_claims"]:
        return "finish" if state.stop_reason else "draft_claims"

    def after_draft(state: RunState) -> Literal["finish", "criticize"]:
        return "finish" if state.stop_reason else "criticize"

    def after_critique(
        state: RunState,
    ) -> Literal["finish", "retrieve", "draft_claims"]:
        if state.stop_reason:
            return "finish"
        return "retrieve" if state.follow_up else "draft_claims"

    def finish(state: RunState) -> dict:
        supported = any(claim.verdict == "supported" for claim in state.review)
        return {
            "status": "awaiting_review" if supported else "incomplete",
            "stop_reason": state.stop_reason or "no_supported_claims",
        }

    def after_finish(state: RunState) -> Literal["review_gate", "__end__"]:
        return "review_gate" if state.status == "awaiting_review" else END

    def review_gate(state: RunState) -> dict:
        decision = ReviewDecision.model_validate(
            interrupt(
                {
                    "question": state.question,
                    "supported_claims": sum(
                        claim.verdict == "supported" for claim in state.review
                    ),
                }
            )
        )
        status = "approved" if decision.approved else "rejected"
        event = TraceEvent(
            stage="human review",
            iteration=state.revisions,
            elapsed_ms=0,
            outcome="ok",
            detail=f"Reviewer {status} the draft.",
        )
        return _checkpoint_update(
            state, status=status, decision=decision, trace=[*state.trace, event]
        )

    return (
        StateGraph(RunState)
        .add_node("retrieve", retrieve)
        .add_node("draft_claims", draft_claims)
        .add_node("criticize", criticize)
        .add_node("finish", finish)
        .add_node("review_gate", review_gate)
        .add_edge(START, "retrieve")
        .add_conditional_edges("retrieve", after_retrieval)
        .add_conditional_edges("draft_claims", after_draft)
        .add_conditional_edges("criticize", after_critique)
        .add_conditional_edges("finish", after_finish)
        .add_edge("review_gate", END)
        .compile(checkpointer=checkpointer)
    )
