"""evals/run_routing.py: coordinator routing accuracy on the labelled routing sets (no LLM)."""

import json
import sys
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "tests" / "agents"))

import run_routing
from scripting import ScriptedModel, route_to

EXAMPLES = [
    {"id": "a", "text": "cancel my flight", "expected_agent": "cancellations", "source": "x"},
    {"id": "b", "text": "book a flight", "expected_agent": "booking", "source": "x"},
    {"id": "c", "text": "a human please", "expected_agent": "human", "source": "x"},
    {"id": "d", "text": "change my date", "expected_agent": "booking", "source": "y"},
]


def _by_text(answers: dict[str, AIMessage]) -> ScriptedModel:
    """A model that answers by the customer's text, so concurrency can't reorder results."""
    return ScriptedModel([lambda messages: answers[messages[-1].content]])


def test_predict_returns_the_routed_specialist():
    model = ScriptedModel([route_to("cancellations")])
    assert run_routing.predict(run_routing.make_router(model), "cancel it") == "cancellations"


def test_predict_human_route():
    model = ScriptedModel([route_to("human")])
    assert run_routing.predict(run_routing.make_router(model), "agent!") == "human"


def test_predict_clarifying_question_is_clarify():
    model = ScriptedModel([AIMessage(content="What would you like to do?")])
    assert run_routing.predict(run_routing.make_router(model), "hi") == "clarify"


def test_predict_model_error_is_error():
    def boom(_):
        raise RuntimeError("quota")

    model = ScriptedModel([boom])
    assert run_routing.predict(run_routing.make_router(model), "hi") == "error"


def test_score_accuracy_and_confusion():
    preds = ["cancellations", "cancellations", "clarify", "booking"]
    score = run_routing.score(EXAMPLES, preds)
    assert (score.correct, score.total) == (2, 4)
    assert score.accuracy == pytest.approx(0.5)
    assert score.confusion["booking"]["cancellations"] == 1
    assert score.confusion["human"]["clarify"] == 1
    assert score.confusion["booking"]["booking"] == 1
    assert [m["id"] for m in score.misroutes] == ["b", "c"]
    assert score.by_source == {"x": (1, 3), "y": (1, 1)}


def test_errors_are_excluded_from_accuracy_but_reported():
    preds = ["cancellations", "error", "human", "booking"]
    score = run_routing.score(EXAMPLES, preds)
    assert (score.correct, score.total, score.errors) == (3, 3, 1)
    assert not score.complete


def test_markdown_has_accuracy_confusion_and_misroutes():
    score = run_routing.score(EXAMPLES, ["cancellations", "cancellations", "human", "booking"])
    md = run_routing.render_markdown(score, routing_set="dev", model="gemini/x")
    assert "75.0%" in md and "3/4" in md
    assert "| booking |" in md and "cancellations" in md
    assert "book a flight" in md  # dev misroutes show the text


def test_heldout_markdown_hides_texts():
    score = run_routing.score(EXAMPLES, ["booking", "booking", "human", "booking"])
    md = run_routing.render_markdown(score, routing_set="heldout", model="gemini/x")
    assert "cancel my flight" not in md
    assert "`a`" in md


def test_main_writes_reports(tmp_path):
    data = tmp_path / "set.jsonl"
    data.write_text("".join(json.dumps(e) + "\n" for e in EXAMPLES))
    model = _by_text(
        {
            "cancel my flight": route_to("cancellations"),
            "book a flight": route_to("booking"),
            "a human please": route_to("human"),
            "change my date": route_to("cancellations"),
        }
    )
    code = run_routing.main(
        ["--set-file", str(data), "--out", "r"], model=model, reports_dir=tmp_path
    )
    assert code == 0
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["accuracy"] == pytest.approx(0.75)
    assert report["predictions"]["d"] == "cancellations"
    assert "75.0%" in (tmp_path / "r.md").read_text()


def test_heldout_needs_final_flag(tmp_path):
    with pytest.raises(SystemExit):
        run_routing.main(["--set", "heldout"], model=ScriptedModel([]), reports_dir=tmp_path)


def test_committed_dev_set_is_large_enough_and_valid():
    rows = run_routing.load_examples(run_routing.SETS["dev"])
    assert len(rows) >= 50
    assert {r["expected_agent"] for r in rows} == {"booking", "cancellations", "human"}
    assert len({r["id"] for r in rows}) == len(rows)


def test_resume_asks_only_for_the_failed_examples(tmp_path):
    """The free quota or an overloaded model can fail a few calls: keep the rest."""
    rows = [
        {"id": "a", "text": "book a flight", "expected_agent": "booking", "source": "x"},
        {"id": "b", "text": "cancel my trip", "expected_agent": "cancellations", "source": "x"},
    ]
    path = tmp_path / "set.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    old = {"model": "scripted", "predictions": {"a": "booking", "b": "error"}}
    (tmp_path / "routing.json").write_text(json.dumps(old))
    asked = []

    def predict(router, text):
        asked.append(text)
        return "cancellations"

    original, run_routing.predict = run_routing.predict, predict
    try:
        args = ["--set-file", str(path), "--out", "routing", "--resume"]
        assert run_routing.main(args, model=object.__new__(_NoModel), reports_dir=tmp_path) == 0
    finally:
        run_routing.predict = original
    assert asked == ["cancel my trip"]
    report = json.loads((tmp_path / "routing.json").read_text())
    assert (report["correct"], report["errors"]) == (2, 0)


class _NoModel:
    def bind_tools(self, tools, **_):
        return self
