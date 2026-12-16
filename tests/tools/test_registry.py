import re
from pathlib import Path

from langchain_core.utils.function_calling import convert_to_openai_tool

from airline_agents.tools.registry import TOOLS, openai_schema, tools_with_tier
from airline_agents.tools.risk import RiskTier

DOCS_TOOLS = Path(__file__).resolve().parents[2] / "docs" / "tools.md"

# Expected tiers, from docs/tools.md (highest tier wins).
EXPECTED_TIERS = {
    "get_user_details": RiskTier.READ,
    "get_reservation_details": RiskTier.READ,
    "list_all_airports": RiskTier.READ,
    "search_direct_flight": RiskTier.READ,
    "search_onestop_flight": RiskTier.READ,
    "get_flight_status": RiskTier.READ,
    "calculate": RiskTier.READ,
    "transfer_to_human_agents": RiskTier.READ,
    "update_reservation_passengers": RiskTier.WRITE_REVERSIBLE,
    "update_reservation_baggages": RiskTier.MONEY,
    "update_reservation_flights": RiskTier.MONEY,
    "book_reservation": RiskTier.MONEY,
    "cancel_reservation": RiskTier.MONEY,
    "send_certificate": RiskTier.MONEY,
}


def test_registry_has_exactly_the_tau2_tools(tau2_tool_schemas):
    assert set(TOOLS) == set(tau2_tool_schemas)


def test_every_tool_in_docs_is_registered():
    table_rows = [
        line for line in DOCS_TOOLS.read_text().splitlines() if re.match(r"\| \d+ \|", line)
    ]
    documented = {re.search(r"`(\w+)`", row).group(1) for row in table_rows}
    assert documented == set(TOOLS)


def test_risk_tiers_match_docs():
    assert {name: spec.risk_tier for name, spec in TOOLS.items()} == EXPECTED_TIERS


def test_irreversible_flag_marks_money_tools_that_cannot_be_undone():
    irreversible = {name for name, spec in TOOLS.items() if spec.irreversible}
    assert irreversible == {
        "cancel_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "send_certificate",
    }


def test_escalation_tool_is_flagged():
    assert [name for name, spec in TOOLS.items() if spec.escalation] == ["transfer_to_human_agents"]


def test_tools_with_tier():
    assert {s.name for s in tools_with_tier(RiskTier.WRITE_REVERSIBLE)} == {
        "update_reservation_passengers"
    }


def test_schema_arguments_match_tau2(tau2_tool_schemas):
    """The model's tool call is executed by τ²'s tool in evals, so arguments must line up exactly."""
    for name, spec in TOOLS.items():
        ours = openai_schema(spec)["function"]["parameters"]
        theirs = tau2_tool_schemas[name]["parameters"]
        assert set(ours.get("properties", {})) == set(theirs.get("properties", {})), name
        assert set(ours.get("required", [])) == set(theirs.get("required") or []), name
        for arg, prop in theirs.get("properties", {}).items():
            assert _json_type(ours["properties"][arg], ours) == _json_type(prop, theirs), (
                name,
                arg,
            )


def test_schema_is_accepted_by_langchain_bind_tools():
    for spec in TOOLS.values():
        converted = convert_to_openai_tool(openai_schema(spec))
        assert converted["function"]["name"] == spec.name


def test_schema_has_no_titles_or_additional_properties():
    """Keep schemas lean like τ²'s; some providers reject `additionalProperties`."""
    for spec in TOOLS.values():
        text = str(openai_schema(spec))
        assert "additionalProperties" not in text
        assert "'title'" not in text


def _json_type(prop: dict, root: dict):
    """Comparable type of a JSON-schema property (follows $ref, reads enums and array items).

    τ² types list items as `Model | dict` (anyOf typed-or-any-object). Ours are the typed model
    only, which is stricter but compatible, so compare against τ²'s typed branch.
    """
    if "anyOf" in prop:
        typed = [p for p in prop["anyOf"] if not p.get("additionalProperties") is True]
        prop = typed[0]
    if "$ref" in prop:
        prop = root["$defs"][prop["$ref"].split("/")[-1]]
    if "enum" in prop:
        return ("enum", tuple(sorted(prop["enum"])))
    if prop.get("type") == "array":
        return ("array", _json_type(prop["items"], root))
    if prop.get("type") == "object":
        return ("object", tuple(sorted(prop.get("properties", {}))))
    return prop.get("type")
