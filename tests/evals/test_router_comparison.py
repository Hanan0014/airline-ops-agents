"""The small router model and its comparison with the LLM coordinator (no LLM, no network)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "evals"))
sys.path.insert(0, str(ROOT / "evals" / "routing"))

import build_training_set
import run_router_comparison as comparison
from small_router import SmallRouter

TRAIN = [
    ("i want to book a flight to paris", "booking"),
    ("change the date of my flight", "booking"),
    ("how many bags can i bring", "booking"),
    ("cancel my flight please", "cancellations"),
    ("i want a refund for my ticket", "cancellations"),
    ("cancel the whole trip", "cancellations"),
    ("let me speak to a person", "human"),
    ("i need a human agent", "human"),
]


@pytest.fixture(scope="module")
def router():
    return SmallRouter.train([t for t, _ in TRAIN], [label for _, label in TRAIN])


def test_learns_the_three_labels(router):
    assert router.predict("please cancel my trip")[0] == "cancellations"
    assert router.predict("book me a flight")[0] == "booking"
    assert router.predict("a human agent now")[0] == "human"


def test_confidence_is_a_probability_and_low_for_unknown_words(router):
    _, sure = router.predict("cancel my flight please")
    _, unsure = router.predict("zzz qqq")
    assert 0 < unsure < sure <= 1


def test_training_is_repeatable(router):
    again = SmallRouter.train([t for t, _ in TRAIN], [label for _, label in TRAIN])
    assert again.predict("refund my bags") == router.predict("refund my bags")


def test_training_rows_never_repeat_a_test_message():
    rows = [
        {"text": "Cancel my  flight!", "label": "cancellations"},
        {"text": "book a trip", "label": "booking"},
        {"text": "Book a trip.", "label": "booking"},
    ]
    kept = build_training_set.without_overlap(rows, ["cancel my flight"])
    assert [r["text"] for r in kept] == ["book a trip"]


def test_the_committed_training_file_shares_no_message_with_the_dev_set():
    train = comparison.load_jsonl(comparison.TRAIN_FILE)
    key = build_training_set.normal
    dev = {key(e["text"]) for e in comparison.load_jsonl(comparison.DEV_FILE)}
    assert len(train) > 500
    assert not [r for r in train if key(r["text"]) in dev]


def test_unsure_answers_go_to_the_llm():
    small = [("booking", 0.95), ("booking", 0.4)]
    combined, asked = comparison.with_fallback(small, ["clarify", "cancellations"], 0.9)
    assert combined == ["booking", "cancellations"]
    assert asked == 1


def test_wrong_agent_is_counted_apart_from_a_question():
    result = comparison.tally(["booking", "booking", "human"], ["booking", "clarify", "booking"])
    assert (result.right, result.asked, result.wrong) == (1, 1, 1)


def test_cost_per_thousand_routes():
    # 1,000 routes x 1,000 input tokens at $0.10 per million + 100 output tokens at $0.40
    assert comparison.cost_per_1000(1000, 100, 0.10, 0.40) == pytest.approx(0.14)


def test_report_is_written(tmp_path, monkeypatch):
    sample = tmp_path / "train.jsonl"  # every 20th message: the test needs the report, not skill
    sample.write_text("".join(comparison.TRAIN_FILE.read_text().splitlines(keepends=True)[::20]))
    monkeypatch.setattr(comparison, "TRAIN_FILE", sample)
    speed = {"model": "m", "seconds": 1.0, "input_tokens": 900, "output_tokens": 60, "calls": 3}
    (tmp_path / "router-speed.json").write_text(json.dumps(speed))
    (tmp_path / "routing.json").write_text(
        json.dumps(
            {
                "model": "m",
                "predictions": {
                    e["id"]: e["expected_agent"] for e in comparison.load_jsonl(comparison.DEV_FILE)
                },
            }
        )
    )
    assert comparison.main([], reports_dir=tmp_path) == 0
    text = (tmp_path / "router-comparison.md").read_text()
    assert "| LLM coordinator (today) | 65/65" in text
    assert "Small model alone" in text
    assert all(message in text for message, _ in comparison.UNUSUAL)
