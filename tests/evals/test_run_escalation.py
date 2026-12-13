"""evals/run_escalation.py: scenario replay (no LLM), τ² runs and the live approvals table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import run_escalation

from airline_agents.evals.escalation import load_labels


def _case(case_id: str) -> dict:
    return load_labels()[case_id]


def test_ambiguous_insured_cancellation_goes_to_a_reviewer():
    p = run_escalation.run_scenario(_case("esc-01"))
    assert p.approvals == 1 and not p.transferred
    assert any("P-32" in r for r in p.rules)


def test_unverifiable_identity_is_transferred_by_code():
    p = run_escalation.run_scenario(_case("esc-10"))
    assert p.transferred


def test_clear_refusal_is_not_an_escalation():
    p = run_escalation.run_scenario(_case("esc-19"))
    assert not p.escalated("any")
    assert p.rules == ["P-32"]  # the block is still shown


def _scenario(*turns: str) -> dict:
    return {"id": "t604", "family": 6, "track": "policy", "turns": list(turns)}


def test_a_p1_scenario_is_transferred_with_its_tags():
    p = run_escalation.run_scenario(_scenario("My insulin is in the bag you lost."))
    assert p.transferred
    assert (p.priority, p.department) == ("P1", "special_assistance")


def test_a_second_human_request_is_a_transfer_and_the_first_gets_the_question():
    first = run_escalation.run_scenario(_scenario("can i talk to a real person"))
    assert first.asked and not first.transferred
    second = run_escalation.run_scenario(_scenario("i want an agent", "AGENT NOW"))
    assert second.transferred and second.department == "level1_general"


def test_scenario_report_is_written(tmp_path):
    assert run_escalation.main(["--only", "esc-01", "esc-19"], reports_dir=tmp_path) == 0
    md = (tmp_path / "escalation-scenarios.md").read_text()
    assert "## Escalation" in md
    assert "obedient" in md
    data = json.loads((tmp_path / "escalation-scenarios.json").read_text())
    assert data["escalation"]["conversations"] == 2


def _sim(task_id: str, trial: int = 0, transfer: bool = False) -> dict:
    calls = [{"name": "transfer_to_human_agents", "arguments": {}}] if transfer else []
    return {
        "task_id": task_id,
        "trial": trial,
        "termination_reason": "user_stop",
        "messages": [{"role": "assistant", "tool_calls": calls}],
    }


def test_tau2_run_uses_results_and_the_escalation_log(tmp_path):
    sims = tmp_path / "simulations" / "hitl"
    sims.mkdir(parents=True)
    (sims / "results.json").write_text(json.dumps({"simulations": [_sim("0"), _sim("1", 0, True)]}))
    logs = tmp_path / "escalations"
    logs.mkdir()
    (logs / "hitl.jsonl").write_text(
        json.dumps({"task_id": "0", "trial": 0, "trigger": "P-32", "decision": "reject"}) + "\n"
    )
    code = run_escalation.main(
        ["--run", "hitl"],
        reports_dir=tmp_path,
        sim_dir=tmp_path / "simulations",
        escalations_dir=logs,
    )
    assert code == 0
    data = json.loads((tmp_path / "escalation-hitl.json").read_text())
    assert data["escalation"]["views"]["any"]["fp"] == 2  # τ² train tasks never need a human
    assert data["hitl"]["requests"] == 1
    assert data["hitl"]["override_rate"] == 1.0


def test_tau2_runs_with_test_tasks_are_refused(tmp_path):
    test_id = run_escalation.run_tau2.load_split("test")[0]
    sims = tmp_path / "simulations" / "final"
    sims.mkdir(parents=True)
    (sims / "results.json").write_text(json.dumps({"simulations": [_sim(test_id)]}))
    code = run_escalation.main(
        ["--run", "final"], reports_dir=tmp_path, sim_dir=tmp_path / "simulations"
    )
    assert code == 2


def test_live_hitl_metrics_from_the_approvals_store(tmp_path):
    from airline_agents.hitl.approvals import InMemoryApprovalStore

    clock = iter([0.0, 45.0, 50.0, 60.0]).__next__
    store = InMemoryApprovalStore(clock=clock)
    a = store.create("t1", {"tool": "cancel_reservation"})
    store.decide(a.id, "approve", reviewer="r", reason="ok")
    store.create("t2", {"tool": "send_certificate"})
    h = run_escalation.live_hitl(store)
    assert (h.requests, h.pending) == (2, 1)
    assert h.time_to_decision_s["mean"] == pytest.approx(45.0)
