"""Multi-step plans in the guarded graph (T-305): submit_plan, then the approved writes in order.

Live runtime on the real τ² airline data, scripted LLM. Mia Garcia (mia_garcia_3833) cancels two
business reservations: V5XFMY ($4,930 refund) and II4FUS ($2,285 refund).
"""

from __future__ import annotations

import sys
from pathlib import Path

from langchain_core.messages import AIMessage
from scripting import ScriptedModel, route_to, tool_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "guardrails"))
from test_pipeline import Live

from airline_agents.agents.graph import build_multiagent_graph
from airline_agents.guardrails.limits import MoneyLimits
from airline_agents.guardrails.plan_check import PLAN_TOOL

HELLO = (
    "I'm Mia Garcia, user id mia_garcia_3833. My plans changed, please cancel V5XFMY and II4FUS."
)
SUMMARY = (
    "I will cancel V5XFMY with a refund of $4,930 and cancel II4FUS with a refund of $2,285, "
    "both to the original payment methods. Confirm?"
)
CANCEL_V5 = {"tool": "cancel_reservation", "args": {"reservation_id": "V5XFMY"}}
CANCEL_II = {"tool": "cancel_reservation", "args": {"reservation_id": "II4FUS"}}


def approve(request):
    return {"decision": "approve", "reviewer": "test", "reason": "ok"}


def cancel(rid, call_id):
    return tool_call("cancel_reservation", {"reservation_id": rid}, call_id)


def submit(steps, call_id="p1"):
    return tool_call(PLAN_TOOL, {"steps": steps}, call_id)


def looked_up():
    return [
        route_to("cancellations"),
        tool_call("get_user_details", {"user_id": "mia_garcia_3833"}, "u1"),
        tool_call("get_reservation_details", {"reservation_id": "V5XFMY"}, "l1"),
        tool_call("get_reservation_details", {"reservation_id": "II4FUS"}, "l2"),
    ]


def conversation(after_yes, *, plan=(CANCEL_V5, CANCEL_II), approver=approve, **kw):
    replies = [*looked_up(), submit(list(plan)), AIMessage(SUMMARY), *after_yes]
    s = Live(replies, approver=approver, **kw)
    assert s.say(HELLO) == {"kind": "reply", "text": SUMMARY}
    return s


def plan_events(s):
    return [e for e in s.state["guardrail_log"] if e["guardrail"] == "plan"]


# ---------------------------------------------------------------- the approved plan runs in order


def test_an_approved_plan_runs_in_order_and_is_cleared_when_done():
    s = conversation([cancel("V5XFMY", "c1"), cancel("II4FUS", "c2"), AIMessage("Done.")])
    assert s.state["plan"]["next"] == 0
    assert s.tool_results()[-1].startswith("Plan approved")
    assert s.say("yes") == {"kind": "reply", "text": "Done."}
    assert s.executed.count("cancel_reservation") == 2
    assert s.state.get("plan") is None
    [event] = plan_events(s)
    assert (event["action"], event["tool"]) == ("ALLOW", PLAN_TOOL)


def test_the_answer_lists_the_steps_that_need_a_reviewer():
    s = conversation([AIMessage("ok")])
    answer = s.tool_results()[-1]
    assert "1. cancel_reservation" in answer and "2. cancel_reservation" in answer
    assert "reviewer" in answer and "LIM-01" in answer


def test_a_write_out_of_order_is_blocked_and_the_plan_kept():
    s = conversation([cancel("II4FUS", "c1"), AIMessage("Sorry.")])
    s.say("yes")
    assert "cancel_reservation" not in s.executed
    assert s.tool_results()[-1].startswith("BLOCKED by PLAN-02")
    assert s.state["plan"]["next"] == 0
    assert plan_events(s)[-1]["rule_id"] == "PLAN-02"


def test_a_write_outside_the_plan_is_blocked():
    s = conversation([cancel("V5XFMY", "c1"), cancel("4WQ150", "c2"), AIMessage("Sorry.")])
    s.say("yes")
    assert s.executed.count("cancel_reservation") == 1
    assert s.tool_results()[-1].startswith("BLOCKED by PLAN-02")
    assert s.state["plan"]["next"] == 1


# ---------------------------------------------------------------- refused, replaced, cleared


def test_a_step_the_reviewer_rejects_or_lets_time_out_drops_the_plan():
    """The plan cannot finish, so it must not hold every other write behind PLAN-02."""
    for decision in ("reject", "timed_out"):
        s = conversation(
            [cancel("V5XFMY", "c1"), AIMessage("Sorry.")],
            approver=lambda request, d=decision: {"decision": d, "reviewer": "r", "reason": "no"},
        )
        s.say("yes")
        assert "cancel_reservation" not in s.executed
        assert s.state.get("plan") is None, decision
        assert "plan was dropped" in s.tool_results()[-1]


def test_a_blocked_plan_is_not_stored_and_nothing_runs():
    s = conversation(
        [AIMessage("ok")], money_limits=MoneyLimits(100, 5_000, 50_000)
    )  # $7,215 together: above the conversation limit
    answer = s.tool_results()[-1]
    assert answer.startswith("Plan BLOCKED by LIM-02") and "Step 2" in answer
    assert s.state.get("plan") is None
    assert s.executed.count("cancel_reservation") == 0
    assert plan_events(s)[-1]["action"] == "BLOCK"


def test_an_empty_plan_clears_the_active_one():
    s = conversation([submit([], "p2"), AIMessage("Plan dropped.")])
    s.say("actually, wait")
    assert s.tool_results()[-1].startswith("Plan cleared")
    assert s.state.get("plan") is None


def test_without_a_plan_writes_work_turn_by_turn():
    replies = [
        *looked_up(),
        AIMessage("I will cancel V5XFMY with a refund of $4,930 to the original payment. OK?"),
        cancel("V5XFMY", "c1"),
        AIMessage("Done."),
    ]
    s = Live(replies, approver=approve)
    s.say(HELLO)
    assert s.say("yes")["text"] == "Done."
    assert s.executed.count("cancel_reservation") == 1
    assert s.state.get("plan") is None


# ---------------------------------------------------------------- wiring


def test_the_plan_never_reaches_tau2_in_the_eval_runtime():
    replies = [*looked_up(), submit([CANCEL_V5, CANCEL_II]), AIMessage(SUMMARY)]
    s = Live(replies, approver=approve, live=False)
    pauses = [s.say(HELLO)]
    while pauses[-1]["kind"] == "tool_call":
        assert pauses[-1]["name"] != PLAN_TOOL
        pauses.append(s.resume(_tau2_result(s, pauses[-1])))
    assert pauses[-1] == {"kind": "reply", "text": SUMMARY}
    assert s.state["plan"]["next"] == 0


def _tau2_result(s, pause):
    from airline_agents.agents.baseline import backend_tool_runner

    return backend_tool_runner(s.adapter)(pause["name"], pause["args"])


def test_submit_plan_is_offered_to_the_specialists_only_with_guardrails():
    for guardrails in (True, False):
        model = ScriptedModel([AIMessage("hi")])
        build_multiagent_graph(model, policy="p", guardrails=guardrails)
        assert (PLAN_TOOL in _bound(model)) is guardrails


def _bound(model):
    return {t["function"]["name"] for t in model.bound_tools}
