"""Shared fixtures for the tool-layer tests.

Tests may import tau2 (to check we stay compatible with it); in src/airline_agents/tools only
tau2_adapter.py may.
"""

import json
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def tau2_db() -> dict:
    from tau2.utils.utils import DATA_DIR

    path = Path(DATA_DIR) / "tau2" / "domains" / "airline" / "db.json"
    return json.loads(path.read_text())


@pytest.fixture(scope="session")
def tau2_tool_schemas() -> dict[str, dict]:
    """τ² airline tool name -> OpenAI function schema, as τ² sends it to the model."""
    from tau2.domains.airline.environment import get_environment

    return {t.name: t.openai_schema["function"] for t in get_environment().get_tools()}
