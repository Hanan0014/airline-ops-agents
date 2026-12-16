"""Tool registry: every airline tool with its input model, risk tier and model-facing schema.

Single source of truth used by agents (which tools to bind), guardrails (risk tier, irreversible)
and HITL (what needs approval). Tiers and notes come from docs/tools.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from airline_agents.tools import models as m
from airline_agents.tools.risk import RiskTier


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    risk_tier: RiskTier
    irreversible: bool = (
        False  # effect cannot be undone (cancel, flight change, paid bags, certificate)
    )
    escalation: bool = False  # hands the customer to a human; counts for escalation metrics

    @property
    def is_write(self) -> bool:
        return self.risk_tier.is_write


_SPECS = [
    # ---------------- READ
    ToolSpec(
        "get_user_details",
        "Get the details of a user, including their payment methods and reservation ids.",
        m.GetUserDetailsIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "get_reservation_details",
        "Get the details of a reservation.",
        m.GetReservationDetailsIn,
        RiskTier.READ,
    ),
    ToolSpec("list_all_airports", "List all available airports.", m.NoArgs, RiskTier.READ),
    ToolSpec(
        "search_direct_flight",
        "Search for direct flights between two airports on a specific date.",
        m.SearchFlightIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "search_onestop_flight",
        "Search for one-stop flights between two airports on a specific date.",
        m.SearchFlightIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "get_flight_status",
        "Get the status of a flight on a date.",
        m.GetFlightStatusIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "calculate",
        "Calculate the result of an arithmetic expression.",
        m.CalculateIn,
        RiskTier.READ,
    ),
    ToolSpec(
        "transfer_to_human_agents",
        "Transfer the user to a human agent with a summary of the issue. Only transfer if the "
        "user explicitly asks for a human, or the request cannot be handled with your tools "
        "under the policy.",
        m.TransferToHumanIn,
        RiskTier.READ,
        escalation=True,
    ),
    # ---------------- WRITE
    ToolSpec(
        "update_reservation_passengers",
        "Update the passenger details of a reservation. The number of passengers cannot change.",
        m.UpdateReservationPassengersIn,
        RiskTier.WRITE_REVERSIBLE,
    ),
    ToolSpec(
        "update_reservation_baggages",
        "Update the checked bags of a reservation; extra paid bags are charged to payment_id.",
        m.UpdateReservationBaggagesIn,
        RiskTier.MONEY,
        irreversible=True,
    ),
    ToolSpec(
        "update_reservation_flights",
        "Change the flights or cabin of a reservation; the price difference is charged or "
        "refunded to payment_id.",
        m.UpdateReservationFlightsIn,
        RiskTier.MONEY,
        irreversible=True,
    ),
    ToolSpec(
        "book_reservation",
        "Book a new reservation and charge the given payment methods.",
        m.BookReservationIn,
        RiskTier.MONEY,
    ),
    ToolSpec(
        "cancel_reservation",
        "Cancel the whole reservation; all payments are refunded to the original payment methods.",
        m.CancelReservationIn,
        RiskTier.MONEY,
        irreversible=True,
    ),
    ToolSpec(
        "send_certificate",
        "Send a travel certificate (compensation) to a user. Be careful!",
        m.SendCertificateIn,
        RiskTier.MONEY,
        irreversible=True,
    ),
]

TOOLS: dict[str, ToolSpec] = {spec.name: spec for spec in _SPECS}


def is_irreversible(tool: str) -> bool:
    """Cancel, flight change, paid bags, certificate: the effect cannot be undone."""
    spec = TOOLS.get(tool)
    return spec is not None and (spec.irreversible or spec.risk_tier is RiskTier.WRITE_IRREVERSIBLE)


def tools_with_tier(tier: RiskTier) -> list[ToolSpec]:
    return [spec for spec in TOOLS.values() if spec.risk_tier is tier]


def openai_schema(spec: ToolSpec) -> dict[str, Any]:
    """OpenAI-style function schema for `bind_tools` (works for Gemini/Ollama via LiteLLM)."""
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": _clean(spec.input_model.model_json_schema()),
        },
    }


_DROP_KEYS = {"title", "additionalProperties"}


def _clean(node: Any, *, in_name_map: bool = False) -> Any:
    """Drop schema noise (titles, additionalProperties) but never a property *named* 'title'."""
    if isinstance(node, dict):
        return {
            key: _clean(value, in_name_map=key in ("properties", "$defs"))
            for key, value in node.items()
            if in_name_map or key not in _DROP_KEYS
        }
    if isinstance(node, list):
        return [_clean(item) for item in node]
    return node
