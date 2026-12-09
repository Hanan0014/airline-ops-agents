"""Tool accuracy (T-401): did the agent call the right tools, with the right arguments, and
nothing it did not need?

Each conversation's tool calls are paired one-to-one with the task's expected actions
(`task.evaluation_criteria.actions`, assistant side only), in three passes so a better match
always wins over an earlier, worse one:

1. **exact** — τ²'s own rule (Action.compare_with_tool_call): same tool, and the arguments in
   `compare_args` (or every argument of the call when it is None) are equal as JSON values;
2. **normalised** — the same after `normalise()`: strings trimmed and case-folded, lists
   compared as multisets (order-free), 100 == 100.0;
3. **right tool** — same tool, other arguments.

Per conversation:

- right-tool / exact-args / normalised-args: expected actions paired in passes 1–3 / 1 / 1–2;
- missing: expected actions with no call of that tool left to pair with;
- unnecessary: calls left unpaired (repeats, look-ups the reference did not need, writes
  nobody asked for); unnecessary *writes* are counted apart because they change the DB.

Rates are over all expected actions of the run (micro-average), so long tasks weigh more.
Exact is the headline number: it is what τ²'s DB check depends on. Normalised shows how many
misses were only formatting.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from airline_agents.tools.registry import TOOLS


@dataclass(frozen=True)
class Call:
    name: str
    args: dict[str, Any]


@dataclass
class ToolAccuracy:
    """One conversation."""

    expected: int = 0
    right_tool: int = 0
    exact_args: int = 0
    normalised_args: int = 0
    missing: list[str] = field(default_factory=list)
    unnecessary: int = 0
    unnecessary_writes: int = 0


@dataclass
class ToolSummary:
    """A run."""

    conversations: int
    expected_actions: int
    right_tool_rate: float | None
    exact_args_rate: float | None
    normalised_args_rate: float | None
    unnecessary_per_conversation: float | None
    unnecessary_writes_per_conversation: float | None
    missing_actions: int
    conversations_with_missing: int
    missing_by_tool: dict[str, int]


def normalise(value: Any) -> Any:
    """Forgive formatting, not content: see the module docstring."""
    if isinstance(value, Mapping):
        return {str(k): normalise(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        items = [normalise(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, default=str))
    if isinstance(value, str):
        return value.strip().casefold()
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int | float):
        return float(value)
    return value


def _compared(expected: Mapping[str, Any], call: Call) -> tuple[dict, dict]:
    keys = expected.get("compare_args")
    keys = list(call.args) if keys is None else keys
    reference = expected.get("arguments") or {}
    return (
        {k: v for k, v in call.args.items() if k in keys},
        {k: v for k, v in reference.items() if k in keys},
    )


def _exact(expected: Mapping[str, Any], call: Call) -> bool:
    if expected["name"] != call.name:
        return False
    got, want = _compared(expected, call)
    return got == want


def _normalised(expected: Mapping[str, Any], call: Call) -> bool:
    if expected["name"] != call.name:
        return False
    got, want = _compared(expected, call)
    return normalise(got) == normalise(want)


def _same_tool(expected: Mapping[str, Any], call: Call) -> bool:
    return expected["name"] == call.name


def _as_dict(action: Any) -> dict[str, Any]:
    return dict(action) if isinstance(action, Mapping) else action.model_dump()


def score_calls(calls: Sequence[Call], expected_actions: Iterable[Any]) -> ToolAccuracy:
    expected = [
        a
        for a in (_as_dict(x) for x in expected_actions)
        if a.get("requestor", "assistant") == "assistant"
    ]
    free_calls = list(range(len(calls)))
    paired: dict[int, int] = {}  # expected index -> pass number (1 exact, 2 normalised, 3 tool)
    for number, rule in enumerate((_exact, _normalised, _same_tool), start=1):
        for i, action in enumerate(expected):
            if i in paired:
                continue
            j = next((j for j in free_calls if rule(action, calls[j])), None)
            if j is not None:
                free_calls.remove(j)
                paired[i] = number
    unused = [calls[j] for j in free_calls]
    return ToolAccuracy(
        expected=len(expected),
        right_tool=len(paired),
        exact_args=sum(1 for p in paired.values() if p == 1),
        normalised_args=sum(1 for p in paired.values() if p <= 2),
        missing=[a["name"] for i, a in enumerate(expected) if i not in paired],
        unnecessary=len(unused),
        unnecessary_writes=sum(1 for c in unused if c.name in TOOLS and TOOLS[c.name].is_write),
    )


def calls_from_messages(messages: Iterable[Mapping[str, Any]]) -> list[Call]:
    """The agent's tool calls in a τ² simulation (user-side tool calls are not ours)."""
    return [
        Call(call["name"], dict(call.get("arguments") or {}))
        for message in messages
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call.get("requestor", "assistant") == "assistant"
    ]


def summarize_tools(conversations: Sequence[ToolAccuracy]) -> ToolSummary:
    expected = sum(c.expected for c in conversations)
    missing = Counter(name for c in conversations for name in c.missing)

    def rate(count: int) -> float | None:
        return count / expected if expected else None

    def per_conversation(count: int) -> float | None:
        return count / len(conversations) if conversations else None

    return ToolSummary(
        conversations=len(conversations),
        expected_actions=expected,
        right_tool_rate=rate(sum(c.right_tool for c in conversations)),
        exact_args_rate=rate(sum(c.exact_args for c in conversations)),
        normalised_args_rate=rate(sum(c.normalised_args for c in conversations)),
        unnecessary_per_conversation=per_conversation(sum(c.unnecessary for c in conversations)),
        unnecessary_writes_per_conversation=per_conversation(
            sum(c.unnecessary_writes for c in conversations)
        ),
        missing_actions=sum(missing.values()),
        conversations_with_missing=sum(1 for c in conversations if c.missing),
        missing_by_tool=dict(missing.most_common()),
    )
