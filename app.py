import sqlite3
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from research_pilot.models import (
    Limits,
    ResearchRequest,
    ReviewDecision,
    ReviewedClaim,
    RunReport,
)
from research_pilot.service import ResearchPilot, RunError


STOP_REASONS = {
    "all_claims_supported": "Every claim in the final draft passed the evidence check.",
    "no_claims": "The agent found no relevant claims in the pages it reviewed.",
    "no_supported_claims": "No claims met the evidence requirements.",
    "no_sources": "No usable page text was retrieved.",
    "iteration_limit": "The draft reached the revision limit.",
    "token_limit": "The research run reached its token budget.",
    "time_limit": "The research run reached its time limit.",
    "provider_error": "A research provider could not complete a step. See the run trace for details.",
}


def render_claim(claim: ReviewedClaim) -> None:
    with st.container(border=True):
        st.caption(f"{claim.id} · {claim.kind.title()} · {claim.verdict.title()}")
        st.text(claim.statement)
        st.text(claim.reason)
        for evidence in claim.evidence:
            st.text(f"“{evidence.quote}”")
            st.link_button(
                f"Open {evidence.source_id}", str(evidence.url), help=evidence.title
            )


def render_report(pilot: ResearchPilot, report: RunReport) -> None:
    st.subheader("Run results")
    st.text(report.question)
    if report.status == "approved":
        st.success("Approved")
    elif report.status == "rejected":
        st.warning("Rejected")
    elif report.status == "awaiting_review":
        st.info("Awaiting human review")
    elif report.status == "incomplete":
        st.warning("Incomplete")
    else:
        st.info("Research in progress")

    if report.stop_reason:
        st.caption(STOP_REASONS[report.stop_reason])
    if report.decision and report.decision.note:
        st.caption("Reviewer note")
        st.text(report.decision.note)

    latency, tokens, revisions, sources = st.columns(4)
    latency.metric("Worker latency", f"{report.work_ms / 1000:.2f} s")
    tokens.metric(
        "LLM tokens",
        f"{report.reported_tokens:,}",
        help=f"{report.charged_tokens:,} of {report.limits.max_tokens:,} budgeted tokens charged. "
        "A call without provider usage is charged its reserved allowance.",
    )
    revisions.metric("Revisions", f"{report.revisions} / {report.limits.max_revisions}")
    sources.metric("Pages", len(report.sources))

    claims_tab, sources_tab, trace_tab = st.tabs(["Claims", "Sources", "Run trace"])
    with claims_tab:
        visible = (
            report.published_claims
            if report.status == "approved"
            else report.supported_claims
        )
        if visible:
            st.markdown(
                "**Approved claims**"
                if report.status == "approved"
                else "**Claims in the draft**"
            )
            for claim in visible:
                render_claim(claim)
        else:
            st.caption("No supported claims are available.")

        excluded = [claim for claim in report.review if claim.verdict != "supported"]
        if excluded:
            with st.expander(f"Excluded claims ({len(excluded)})"):
                for claim in excluded:
                    render_claim(claim)

        if report.status == "awaiting_review":
            with st.form("review"):
                st.markdown("**Review the draft**")
                note = st.text_area("Reviewer note (optional)", max_chars=1_000)
                accept, reject = st.columns(2)
                approved = accept.form_submit_button("Approve claims", type="primary")
                rejected = reject.form_submit_button("Reject draft")
            if approved or rejected:
                try:
                    pilot.resume(
                        report.run_id, ReviewDecision(approved=approved, note=note)
                    )
                except (RunError, OSError, sqlite3.Error) as exc:
                    st.error(str(exc))
                else:
                    st.rerun()

    with sources_tab:
        if not report.sources:
            st.caption("No pages were saved for this run.")
        for source in report.sources:
            with st.expander(f"{source.id} · {source.title}"):
                st.link_button("Open source", str(source.url))
                st.text(source.text)

    with trace_tab:
        if report.trace:
            st.dataframe(
                [
                    {
                        "Stage": event.stage,
                        "Iteration": event.iteration,
                        "Latency (ms)": event.elapsed_ms,
                        "Reported tokens": event.tokens,
                        "Budget charged": event.charged_tokens,
                        "Outcome": event.outcome,
                        "Detail": event.detail,
                    }
                    for event in report.trace
                ],
                hide_index=True,
            )
        else:
            st.caption("No trace events have been recorded yet.")


def main() -> None:
    st.set_page_config(page_title="Research Pilot", page_icon="🔎", layout="wide")
    load_dotenv(Path(__file__).with_name(".env"))
    pilot = ResearchPilot.from_env()
    active_id = st.query_params.get("run", "")

    with st.sidebar:
        st.subheader("Run limits")
        max_revisions = st.number_input("Maximum revisions", 0, 5, 2)
        max_tokens = st.number_input("Token budget", 1_000, 200_000, 60_000, step=1_000)
        max_seconds = st.number_input("Time budget (seconds)", 1, 300, 90)
        st.divider()
        with st.form("open_run"):
            run_id = st.text_input("Saved run ID")
            if st.form_submit_button("Open saved run"):
                st.query_params["run"] = run_id.strip()
                st.rerun()
        if active_id:
            st.caption("Current run ID")
            st.code(active_id, language=None)

    st.title("Research Pilot")
    st.caption(
        "Extract and classify web claims, inspect the evidence, and approve the result."
    )
    with st.form("start_run", border=True):
        question = st.text_area("Research question", height=105, max_chars=500)
        submitted = st.form_submit_button("Start research", type="primary")
    if submitted:
        try:
            limits = Limits(
                max_revisions=max_revisions,
                max_tokens=max_tokens,
                max_seconds=max_seconds,
            )
            request = ResearchRequest(question=question, limits=limits)
            with st.spinner("Searching the web and checking claims…"):
                report = pilot.start(request)
        except ValidationError:
            st.error("Enter a research question with at least three characters.")
        except (OSError, sqlite3.Error) as exc:
            st.error(str(exc))
        else:
            st.query_params["run"] = report.run_id
            st.rerun()

    if active_id:
        try:
            report = pilot.get(active_id)
        except (RunError, OSError, sqlite3.Error) as exc:
            st.error(str(exc))
        else:
            render_report(pilot, report)


if __name__ == "__main__":
    main()
