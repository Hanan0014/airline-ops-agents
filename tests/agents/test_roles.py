"""Which tools each agent may use (docs/architecture.md §2)."""

from airline_agents.agents.roles import AGENT_TOOLS, SHARED_READS, tools_for
from airline_agents.tools.registry import TOOLS


def test_specialists_together_cover_every_tool():
    covered = {name for names in AGENT_TOOLS.values() for name in names}
    assert covered == set(TOOLS)


def test_no_write_tool_belongs_to_two_agents():
    writes = {
        agent: {n for n in names if TOOLS[n].is_write} for agent, names in AGENT_TOOLS.items()
    }
    assert writes["booking"] == {
        "book_reservation",
        "update_reservation_flights",
        "update_reservation_baggages",
        "update_reservation_passengers",
    }
    assert writes["cancellations"] == {"cancel_reservation", "send_certificate"}
    assert not writes["booking"] & writes["cancellations"]


def test_both_specialists_share_the_read_tools():
    assert all(not TOOLS[n].is_write for n in SHARED_READS)
    for names in AGENT_TOOLS.values():
        assert set(SHARED_READS) <= set(names)


def test_the_coordinator_has_no_airline_tools():
    assert "coordinator" not in AGENT_TOOLS


def test_tools_for_returns_specs_in_registry_order():
    names = [spec.name for spec in tools_for("cancellations")]
    assert names == [n for n in TOOLS if n in AGENT_TOOLS["cancellations"]]
