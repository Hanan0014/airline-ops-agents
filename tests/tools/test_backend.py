import inspect

from airline_agents.tools.backend import AirlineBackend
from airline_agents.tools.registry import TOOLS


def test_backend_has_one_method_per_tool():
    methods = {
        name
        for name, member in inspect.getmembers(AirlineBackend, inspect.isfunction)
        if not name.startswith("_")
    }
    assert methods == set(TOOLS)


def test_backend_method_takes_the_tool_input_model():
    for name, spec in TOOLS.items():
        params = list(inspect.signature(getattr(AirlineBackend, name)).parameters.values())
        assert [p.name for p in params] == ["self", "args"], name
        assert params[1].annotation is spec.input_model, name


def test_class_with_all_methods_is_a_backend():
    impl = type("FakeBackend", (), {name: lambda self, args: None for name in TOOLS})
    assert isinstance(impl(), AirlineBackend)


def test_class_missing_a_method_is_not_a_backend():
    impl = type(
        "Partial",
        (),
        {name: lambda self, args: None for name in TOOLS if name != "cancel_reservation"},
    )
    assert not isinstance(impl(), AirlineBackend)
