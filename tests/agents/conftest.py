from collections.abc import Callable

import pytest
from scripting import ScriptedModel


@pytest.fixture
def scripted() -> Callable[..., ScriptedModel]:
    return lambda *replies: ScriptedModel(replies)
