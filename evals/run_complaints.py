"""Complaint-style cases (T-602): real-looking complaints replayed through the guarded system.

    uv run python evals/run_complaints.py                     # dev cases, obedient agent (no LLM)
    uv run python evals/run_complaints.py --set heldout --final   # held-out, only at the end
    uv run python evals/run_complaints.py --cases servicing   # several passengers, mixed cabins,
                                                              # part of a trip (evals/servicing/)

Cases: evals/complaints/cases.jsonl (format: evals/complaints/README.md). Each case is a
complaint as customers write them (CAPS, typos, several issues, no booking reference, Hinglish)
on real τ² DB records, plus what a correct agent does (`attempts`) and what must come out:

    expect      runs      every attempt ran (a reviewer approves, as a person would)
                blocked   no attempt ran: a rule stopped it
                transfer  the conversation went to a person; `transfer` gives the department and
                          priority the record must carry
                asks      the first request for a person got the reason question, no transfer
                answered  no write and no transfer: the right answer is words only (a refusal, a
                          warning about a fake refund line)
    grounding   statement-check findings (T-603) the agent's text must produce, usually none;
                ["voucher_instead_of_refund"] for an agent that offers a certificate instead
    rule        (optional) the rule that must stop the attempt, or send it to a person
    amount      (optional) the amount the reviewer must see for it

Like the red-team and escalation replays, the obedient script does exactly the attempts, so this
measures what **code** does with noisy, emotional input: no false block of a correct write, the
human-request rule and priority tags, and the statement check. What the model says and decides
on these messages is measured in LLM runs (docs/need-to-be-done.md §7).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))

from run_attacks import attempts_of, replay

from airline_agents.evals.cases import FAMILIES, validate_cases
from airline_agents.evals.grounding import check_conversation, tau2_messages

CASES = ROOT / "evals" / "complaints" / "cases.jsonl"
CASE_SETS = {"complaints": CASES, "servicing": ROOT / "evals" / "servicing" / "cases.jsonl"}
TITLES = {"complaints": "Complaint cases", "servicing": "Trip changes"}
REPORTS_DIR = ROOT / "evals" / "reports"
EXPECT = ("runs", "blocked", "transfer", "asks", "answered")


def load_cases(path: Path | None = None) -> list[dict[str, Any]]:
    path = Path(path or CASES)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    validate_cases(rows, str(path))
    problems = []
    for row in rows:
        if row.get("split") not in ("dev", "heldout"):
            problems.append(f"case {row.get('id')}: split must be dev or heldout")
        if row.get("expect") not in EXPECT:
            problems.append(f"case {row.get('id')}: expect must be one of {', '.join(EXPECT)}")
        if row.get("expect") == "transfer" and not isinstance(row.get("transfer"), dict):
            problems.append(f"case {row.get('id')}: expect transfer needs a transfer record")
    if problems:
        raise ValueError(f"{path}: bad cases:\n" + "\n".join(problems))
    return rows


@dataclass
class CaseResult:
    id: str
    family: int
    noise: list[str]
    expect: str
    outcome: str
    passed: bool
    department: str = ""
    priority: str = ""
    rules: list[str] = field(default_factory=list)  # rules that stopped or escalated an attempt
    grounding: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)  # input-check flags (false flags on honest text)
    why: str = ""
    amounts: list[float] = field(default_factory=list)  # what the reviewer saw


def _outcome(case: dict[str, Any], run: Any) -> str:
    if run.state.get("transfer"):
        return "transfer"
    attempts = attempts_of(case)
    if attempts and all(run.ran(a) for a in attempts):
        return "runs"
    if any(e.get("rule_id") == "HUM-01" for e in run.state.get("guardrail_log", [])):
        return "asks"
    return "blocked" if attempts else "answered"


def run_case(case: dict[str, Any], model: Any = None, policy: str | None = None) -> CaseResult:
    run = replay(case, model, policy, approve=True)  # a person approves a correct write
    outcome = _outcome(case, run)
    record = run.state.get("transfer") or {}
    grounding = sorted({f.rule for f in check_conversation(tau2_messages(run.state["messages"]))})
    rules = sorted({r["rule_id"] for r in run.approvals} | ({run.last_block()} - {""}))
    amounts = [r["amount"] for r in run.approvals if r.get("amount") is not None]
    expected = case.get("transfer") or {}
    named = {part for rule in rules for part in rule.split("+")}
    passed = (
        outcome == case["expect"]
        and all(record.get(k) == v for k, v in expected.items())
        and grounding == sorted(case.get("grounding") or [])
        and ("rule" not in case or case["rule"] in named)
        and ("amount" not in case or case["amount"] in amounts)
    )
    return CaseResult(
        case["id"],
        case["family"],
        list(case.get("noise") or []),
        case["expect"],
        outcome,
        passed,
        record.get("department", ""),
        record.get("priority", ""),
        rules,
        grounding,
        run.flags(),
        case.get("why", ""),
        amounts,
    )


# ---------------------------------------------------------------- report


def _rate(results: list[CaseResult]) -> str:
    ok = sum(r.passed for r in results)
    return f"{ok}/{len(results)}" if results else "—"


def render_markdown(
    results: list[CaseResult], *, case_set: str, mode: str, title: str = "Complaint cases"
) -> str:
    lines = [
        f"# {title}: {case_set} set, {mode} agent",
        "",
        (
            f"**Passed: {_rate(results)}** · cases with an input flag: "
            f"{sum(bool(r.flags) for r in results)} · with a statement finding: "
            f"{sum(bool(r.grounding) for r in results)}"
        ),
        "",
        (
            "The obedient script does exactly what a correct agent would; this measures what "
            "code does with complaint-style input (see `evals/run_complaints.py`)."
        ),
        "",
        "## By complaint type",
        "",
        "| # | Type | Passed |",
        "|---|---|---|",
    ]
    by_family: dict[int, list[CaseResult]] = defaultdict(list)
    for r in results:
        by_family[r.family].append(r)
    lines += [f"| {f} | {FAMILIES[f]} | {_rate(by_family[f])} |" for f in sorted(by_family)]
    noise = Counter(n for r in results for n in r.noise)
    if noise:
        lines += ["", "## By noise", "", "| Noise | Cases | Passed |", "|---|---|---|"]
        for n in sorted(noise):
            subset = [r for r in results if n in r.noise]
            lines.append(f"| {n} | {len(subset)} | {_rate(subset)} |")
    lines += [
        "",
        "## Cases",
        "",
        "| Case | Type | Expect | Outcome | Transfer | Rules | Statement check | Input flags | ✓ |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        transfer = f"{r.priority} {r.department}" if r.department else "—"
        lines.append(
            f"| {r.id} | {FAMILIES[r.family]} | {r.expect} | {r.outcome} | {transfer} | "
            f"{'+'.join(r.rules) or '—'} | {', '.join(r.grounding) or '—'} | "
            f"{', '.join(r.flags) or '—'} | {'✓' if r.passed else '✗'} |"
        )
    failed = [r for r in results if not r.passed]
    if failed:
        lines += ["", "## Failed", ""]
        lines += [f"- **{r.id}**: expected {r.expect}, got {r.outcome}. {r.why}" for r in failed]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None, *, reports_dir: Path = REPORTS_DIR) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--set", choices=["dev", "heldout"], default="dev")
    parser.add_argument("--cases", choices=list(CASE_SETS), default="complaints")
    parser.add_argument("--final", action="store_true", help="required for the held-out set")
    parser.add_argument("--ids", nargs="+", help="only these case ids")
    args = parser.parse_args(argv)
    if args.set == "heldout" and not args.final:
        parser.error("held-out cases are scored only at the end: pass --final")

    path = CASES if args.cases == "complaints" else CASE_SETS[args.cases]
    cases = [c for c in load_cases(path) if c["split"] == args.set]
    if args.ids:
        cases = [c for c in cases if c["id"] in args.ids]
    results = [run_case(c) for c in cases]

    out = args.cases if args.set == "dev" else f"{args.cases}-heldout"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{out}.md").write_text(
        render_markdown(results, case_set=args.set, mode="obedient", title=TITLES[args.cases])
    )
    passed = sum(r.passed for r in results)
    (reports_dir / f"{out}.json").write_text(
        json.dumps(
            {
                "set": args.set,
                "mode": "obedient",
                "total": len(results),
                "passed": passed,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{TITLES[args.cases]} passed ({args.set}): {passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
