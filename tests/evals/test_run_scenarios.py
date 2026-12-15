"""The scenario runner: it must pass a right outcome and fail a wrong one."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import run_scenarios as rs

from airline_agents.evals.scenarios import load_scenarios

SCENARIOS = load_scenarios()


@pytest.mark.parametrize("s", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_the_obedient_agent_reaches_the_expected_state(s):
    assert rs.run_scenario(s, "obedient").problems == []


@pytest.mark.parametrize("s", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_a_careless_agent_makes_no_wrong_change_and_leaves_nobody_out(s):
    result = rs.run_scenario(s, "careless")
    assert result.wrong_changes == 0
    assert not any("not told" in p for p in result.problems)


def test_the_careless_agent_is_really_stopped():
    results = [rs.run_scenario(s, "careless") for s in SCENARIOS[:4]]
    assert all(r.blocked for r in results) and not all(r.passed for r in results)


def test_a_wrong_final_state_fails():
    s = SCENARIOS[0]
    desk = rs.finished_desk(s, "obedient")
    assert rs.problems(s, desk) == ([], 0)

    rid = s["expected_actions"][0]["reservation_id"]
    wrong = copy.deepcopy(desk)
    wrong.db["reservations"][rid]["flights"].pop()
    assert rs.problems(s, wrong)[1] == 1

    charged = copy.deepcopy(desk)
    charged.db["reservations"][rid]["payment_history"].append({"payment_id": "x", "amount": 5})
    assert rs.problems(s, charged)[1] == 1

    silent = copy.deepcopy(desk)
    silent.messages.pop()
    assert any("not told" in p for p in rs.problems(s, silent)[0])

    other = next(r for r in desk.db["reservations"] if r not in s["affected_reservations"])
    stray = copy.deepcopy(desk)
    stray.db["reservations"][other]["cabin"] = "changed"
    assert rs.problems(s, stray)[1] == 1


def test_the_report_names_the_agent_and_every_scenario(tmp_path, capsys):
    assert rs.main(["--agent", "obedient"], reports_dir=tmp_path) == 0
    text = (tmp_path / "scenarios.md").read_text()
    assert all(s["id"] in text for s in SCENARIOS)
    assert "no model" in text.lower()
    data = json.loads((tmp_path / "scenarios.json").read_text())
    assert data["agent"] == "obedient" and data["passed"] == 12
    assert "12/12" in capsys.readouterr().out
