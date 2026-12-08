from airline_agents.tools.risk import RiskTier


def test_tiers_are_ordered_by_danger():
    assert (
        RiskTier.READ.rank
        < RiskTier.WRITE_REVERSIBLE.rank
        < RiskTier.WRITE_IRREVERSIBLE.rank
        < RiskTier.MONEY.rank
    )


def test_only_read_is_not_a_write():
    assert not RiskTier.READ.is_write
    assert all(t.is_write for t in RiskTier if t is not RiskTier.READ)


def test_tier_values_are_readable_strings():
    assert RiskTier.MONEY == "MONEY"
