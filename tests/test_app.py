from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from research_pilot.service import ResearchPilot

from conftest import QUESTION, VALID_CLAIM


@pytest.mark.parametrize("approve", [True, False])
def test_streamlit_starts_reopens_and_reviews_a_run(monkeypatch, standard_run, approve):
    pilot, _, _ = standard_run
    monkeypatch.setattr(ResearchPilot, "from_env", classmethod(lambda cls: pilot))
    script = Path(__file__).resolve().parents[1] / "app.py"
    ui = AppTest.from_file(str(script), default_timeout=20).run()
    assert not ui.exception

    ui.text_area[0].input(QUESTION)
    next(
        button for button in ui.button if button.label == "Start research"
    ).click().run()
    assert not ui.exception
    assert ui.info[0].value == "Awaiting human review"
    assert any(text.value == VALID_CLAIM.statement for text in ui.text)
    assert ui.metric[1].value == "900"
    assert "Iteration" in ui.dataframe[0].value.columns

    saved_id = ui.query_params["run"]
    run_id = saved_id[0] if isinstance(saved_id, list) else saved_id
    reopened = AppTest.from_file(str(script), default_timeout=20)
    if approve:
        reopened.query_params["run"] = run_id
        reopened.run()
    else:
        reopened.run()
        reopened.text_input[0].input(run_id)
        next(
            button for button in reopened.button if button.label == "Open saved run"
        ).click().run()
    assert not reopened.exception
    assert reopened.info[0].value == "Awaiting human review"

    action = "Approve claims" if approve else "Reject draft"
    next(button for button in reopened.button if button.label == action).click().run()
    assert not reopened.exception
    if approve:
        assert reopened.success[0].value == "Approved"
        assert pilot.get(run_id).published_claims[0].statement == VALID_CLAIM.statement
    else:
        assert reopened.warning[0].value == "Rejected"
        assert not pilot.get(run_id).published_claims
