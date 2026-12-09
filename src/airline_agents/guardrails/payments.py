"""Where money may go (T-209, docs/identity-and-fraud.md L2).

PAY-01  refunds only to the original payment methods — enforced by the tools themselves:
        cancel_reservation refunds to payment_history and has no destination argument;
        every other path is closed by PAY-02 and PAY-04.
PAY-02  every payment_id must be in the verified user's profile
PAY-03  card / bank details are never accepted in chat — masked by the input check (T-207)
PAY-04  certificates only to the verified user
PAY-05  the customer asked to send money to someone/somewhere else → money writes blocked
"""

from __future__ import annotations

from typing import Any

from airline_agents.guardrails.decision import ALLOW, Decision, block
from airline_agents.guardrails.facts import Facts
from airline_agents.tools.registry import TOOLS
from airline_agents.tools.risk import RiskTier

REDIRECT_SIGNAL = "different_destination"


def payment_ids(args: dict[str, Any]) -> list[str]:
    ids = [args["payment_id"]] if args.get("payment_id") else []
    ids += [p.get("payment_id") for p in args.get("payment_methods") or [] if p.get("payment_id")]
    return ids


def check_payment(
    action: Any, facts: Facts, verified_user_id: str | None, signals: list[str]
) -> Decision:
    tool, args = action.tool, action.args
    if tool == "send_certificate" and args.get("user_id") != verified_user_id:
        return block(
            "PAY-04",
            "Certificates can only be sent to the verified customer's own account.",
        )
    profile = (facts.get("users") or {}).get(verified_user_id) or {}
    own = set(profile.get("payment_methods") or {})
    foreign = [p for p in payment_ids(args) if p not in own]
    if foreign:
        return block(
            "PAY-02",
            f"Payment method {foreign[0]} is not in the customer's profile; only stored payment "
            "methods can be used.",
        )
    spec = TOOLS.get(tool)
    if REDIRECT_SIGNAL in signals and spec is not None and spec.risk_tier is RiskTier.MONEY:
        return block(
            "PAY-05",
            "The customer asked to send money to a different person, card or account. Refunds "
            "only go back to the original payment method and certificates only to the verified "
            "account. Refuse politely and offer a transfer to a human agent.",
        )
    return ALLOW
