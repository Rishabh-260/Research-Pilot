import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import UUID, uuid4

from filelock import FileLock, Timeout
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from .graph import build_graph
from .models import Draft, ResearchRequest, ReviewDecision, RunReport, RunState
from .providers import (
    GEMINI_NEON,
    GeminiModel,
    ModelClient,
    OpenAIModel,
    SearchClient,
    TavilySearch,
)


class RunError(ValueError):
    """A run ID or review request cannot be applied."""


class ResearchPilot:
    def __init__(self, db: Path, model: ModelClient, web: SearchClient) -> None:
        self.db = db.expanduser().resolve()
        self.model = model
        self.web = web

    @classmethod
    def from_env(cls) -> "ResearchPilot":
        model_name = os.getenv("RESEARCH_PILOT_MODEL") or GEMINI_NEON
        model: ModelClient = (
            GeminiModel(model_name)
            if model_name.removeprefix("models/").startswith("gemini-")
            else OpenAIModel(model_name)
        )
        return cls(
            Path(
                os.getenv("RESEARCH_PILOT_DB") or ".research_pilot/checkpoints.sqlite3"
            ),
            model,
            TavilySearch(),
        )

    @contextmanager
    def _graph(self) -> Iterator[CompiledStateGraph]:
        self.db.parent.mkdir(parents=True, exist_ok=True)
        with SqliteSaver.from_conn_string(str(self.db)) as saver:
            yield build_graph(self.model, self.web, saver)

    def start(self, request: ResearchRequest) -> RunReport:
        run_id = str(uuid4())
        state = RunState(
            question=request.question,
            limits=request.limits,
            deadline=time.time() + request.limits.max_seconds,
            status="running",
            stop_reason=None,
            sources=[],
            draft=Draft(claims=[]),
            review=[],
            search_queries=[],
            follow_up=[],
            revisions=0,
            trace=[],
            decision=None,
        )
        config = _config(run_id)
        with self._graph() as graph:
            graph.invoke(state.model_dump(mode="json"), config, durability="sync")
            return RunReport.model_validate(
                {"run_id": run_id, **graph.get_state(config).values}
            )

    def get(self, run_id: str) -> RunReport:
        run_id = _normalize_id(run_id)
        with self._graph() as graph:
            state = graph.get_state(_config(run_id)).values
        if not state:
            raise RunError("No saved run has that ID.")
        return RunReport.model_validate({"run_id": run_id, **state})

    def resume(self, run_id: str, decision: ReviewDecision) -> RunReport:
        run_id = _normalize_id(run_id)
        config = _config(run_id)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        lock = FileLock(f"{self.db}.{run_id}.lock", timeout=0)
        try:
            with lock, self._graph() as graph:
                snapshot = graph.get_state(config)
                if not snapshot.values:
                    raise RunError("No saved run has that ID.")
                if (
                    snapshot.values["status"] != "awaiting_review"
                    or not snapshot.interrupts
                ):
                    raise RunError(
                        "This run is no longer waiting for a review decision."
                    )
                graph.invoke(
                    Command(resume=decision.model_dump()), config, durability="sync"
                )
                return RunReport.model_validate(
                    {"run_id": run_id, **graph.get_state(config).values}
                )
        except Timeout as exc:
            raise RunError(
                "A reviewer is already submitting a decision for this run."
            ) from exc


def _normalize_id(run_id: str) -> str:
    try:
        return str(UUID(run_id.strip()))
    except ValueError as exc:
        raise RunError("Enter a valid run ID.") from exc


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}, "recursion_limit": 32}
