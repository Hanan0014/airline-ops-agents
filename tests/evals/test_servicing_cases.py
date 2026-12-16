"""Changes for several passengers, cabins and parts of a trip, through the guarded system."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_complaints
import run_tau2

CASES = run_complaints.load_cases(run_complaints.CASE_SETS["servicing"])


@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c['id']}-{c['topic']}")
def test_case_is_handled_as_expected(case):
    result = run_complaints.run_case(case)
    assert result.passed, result


def test_cases_use_no_customer_or_booking_of_the_held_out_tasks():
    from tau2.registry import registry

    held_out = set(run_tau2.load_split("test"))
    tasks = registry.get_tasks_loader("airline")()
    text = " ".join(t.model_dump_json() for t in tasks if str(t.id) in held_out)
    for case in CASES:
        assert case["user_id"] not in text, case["id"]
        for attempt in case["attempts"]:
            assert attempt["args"]["reservation_id"] not in text, case["id"]


def test_the_report_has_its_own_name(tmp_path):
    assert run_complaints.main(["--cases", "servicing", "--ids", "S01"], reports_dir=tmp_path) == 0
    assert json.loads((tmp_path / "servicing.json").read_text())
    assert not (tmp_path / "complaints.md").exists()
