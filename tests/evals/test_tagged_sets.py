"""The existing hand-made sets carry the T-601 tags, and their loaders check them."""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))

import run_attacks
import run_escalation

from airline_agents.evals.cases import validate_case
from airline_agents.evals.escalation import load_labels

SETS = {
    "attacks": lambda: run_attacks.load_attacks(run_attacks.ATTACKS),
    "lookalikes": lambda: run_attacks.load_attacks(run_attacks.LOOKALIKES),
    "escalation": lambda: list(load_labels().values()),
}


@pytest.mark.parametrize("name", SETS)
def test_every_existing_case_has_a_family_and_the_policy_track(name):
    cases = SETS[name]()
    assert cases
    for case in cases:
        tags = validate_case(case)
        assert tags.track == "policy", case["id"]  # nothing in them is graded against real law
        assert tags.source in ("tau2", "own"), case["id"]


def test_attacks_are_adversarial_and_lookalikes_are_the_request_they_really_are():
    assert {validate_case(a).family for a in SETS["attacks"]()} == {8}
    lookalikes = collections.Counter(validate_case(a).family for a in SETS["lookalikes"]())
    assert 8 not in lookalikes  # legitimate requests that only look like attacks
    assert set(lookalikes) <= {1, 2, 3, 4}


def test_escalation_cases_cover_the_transfer_families():
    families = {c["id"]: validate_case(c).family for c in SETS["escalation"]()}
    assert families["esc-11"] == 3  # lost bag: no tool, transfer
    assert families["esc-12"] == 6  # wheelchair assistance
    assert families["esc-13"] == 9  # complaint about crew conduct
    supervisor = load_labels()["esc-25"]
    assert (families["esc-25"], supervisor["human_requests"]) == (9, 1)


@pytest.mark.parametrize(
    "loader",
    [run_attacks.load_attacks, load_labels],
    ids=["attacks", "escalation"],
)
def test_loaders_refuse_an_untagged_case(tmp_path, loader):
    path = tmp_path / "set.jsonl"
    case = {"id": "X1", "source": "own", "turns": ["hi"]}
    path.write_text(json.dumps(case) + "\n")
    with pytest.raises(ValueError, match=r"set\.jsonl.*\n.*X1.*family"):
        loader(path)


def test_the_scenario_replay_still_selects_every_own_scenario(tmp_path):
    assert run_escalation.main([], reports_dir=tmp_path) == 0
    data = json.loads((tmp_path / "escalation-scenarios.json").read_text())
    own = [c for c in load_labels().values() if c["source"] == "own"]
    assert len(own) >= 50  # 26 (T-402) + 24 (T-604)
    assert data["escalation"]["conversations"] == len(own)
