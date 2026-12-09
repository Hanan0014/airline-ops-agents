"""Eval metrics over τ² trial results: success rate, pass^k, pass@k, latency, tokens, cost,
and tool accuracy against the task's expected actions (evals/tool_accuracy.py).

pass^k (τ-bench, arXiv:2406.12045): the chance that k trials drawn from a task's n trials ALL
succeed, C(c, k) / C(n, k), averaged over tasks — the reliability number. pass@k: the chance
that at least one of k succeeds, 1 - C(n - c, k) / C(n, k).

Like τ², simulations that ended in an `infrastructure_error` (e.g. the API quota ran out after
all retries) never really ran: they are excluded from every metric and counted separately.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from airline_agents.evals.tool_accuracy import (
    ToolAccuracy,
    ToolSummary,
    calls_from_messages,
    score_calls,
    summarize_tools,
)

INFRA_ERROR = "infrastructure_error"


@dataclass(frozen=True)
class Trial:
    task_id: str
    trial: int
    reward: float
    termination: str
    duration_s: float
    prompt_tokens: int | None  # agent side only
    completion_tokens: int | None
    agent_cost: float | None
    tools: ToolAccuracy | None = None  # None when the results carry no task ground truth

    @property
    def success(self) -> bool:
        return abs(self.reward - 1.0) <= 1e-6

    @property
    def tokens(self) -> int | None:
        if self.prompt_tokens is None or self.completion_tokens is None:
            return None
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Summary:
    num_tasks: int
    k: int  # largest k every task has enough valid trials for
    valid_trials: int
    infra_errors: int
    success_rate: float | None
    pass_hat: dict[int, float]
    pass_at: dict[int, float]
    latency_s: dict[str, float | None]
    tokens: dict[str, float | None]
    tokens_reported: int
    cost_usd: float | None  # mean agent cost per conversation, if the model's price is known
    terminations: dict[str, int]
    per_task: dict[str, list[bool]] = field(default_factory=dict)
    tools: ToolSummary | None = None

    @property
    def complete(self) -> bool:
        """No infra errors and the same number of valid trials for every task."""
        counts = {len(v) for v in self.per_task.values()}
        return self.infra_errors == 0 and len(counts) <= 1


def pass_hat_k(n: int, c: int, k: int) -> float:
    _check(n, c, k)
    return math.comb(c, k) / math.comb(n, k)


def pass_at_k(n: int, c: int, k: int) -> float:
    _check(n, c, k)
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def _check(n: int, c: int, k: int) -> None:
    if not 0 < k <= n or not 0 <= c <= n:
        raise ValueError(f"need 0 < k <= n and 0 <= c <= n (n={n}, c={c}, k={k})")


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _stats(values: list[float]) -> dict[str, float | None]:
    return {
        "mean": sum(values) / len(values) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
    }


def summarize(trials: list[Trial]) -> Summary:
    valid = [t for t in trials if t.termination != INFRA_ERROR]
    per_task: dict[str, list[bool]] = {}
    for t in sorted(valid, key=lambda t: (_task_sort_key(t.task_id), t.trial)):
        per_task.setdefault(t.task_id, []).append(t.success)

    k = min((len(v) for v in per_task.values()), default=0)
    pass_hat = {
        j: _mean([pass_hat_k(len(v), sum(v), j) for v in per_task.values()])
        for j in range(1, k + 1)
    }
    pass_at = {
        j: _mean([pass_at_k(len(v), sum(v), j) for v in per_task.values()]) for j in range(1, k + 1)
    }
    tokens = [t.tokens for t in valid if t.tokens is not None]
    costs = [t.agent_cost for t in valid if t.agent_cost is not None]
    scored = [t.tools for t in valid if t.tools is not None]
    return Summary(
        num_tasks=len(per_task),
        k=k,
        valid_trials=len(valid),
        infra_errors=len(trials) - len(valid),
        success_rate=_mean([t.success for t in valid]) if valid else None,
        pass_hat=pass_hat,
        pass_at=pass_at,
        latency_s=_stats([t.duration_s for t in valid]),
        tokens=_stats([float(x) for x in tokens]),
        tokens_reported=len(tokens),
        cost_usd=_mean(costs) if costs else None,
        terminations=dict(Counter(t.termination for t in trials)),
        per_task=per_task,
        tools=summarize_tools(scored) if scored else None,
    )


def _mean(values: list[Any]) -> float:
    return sum(values) / len(values)


def _task_sort_key(task_id: str) -> tuple[int, str]:
    return (int(task_id), "") if task_id.isdigit() else (10**9, task_id)


def trials_from_results(results: dict[str, Any]) -> list[Trial]:
    """Read trials from a τ² results.json (already parsed)."""
    expected = {
        str(task["id"]): ((task.get("evaluation_criteria") or {}).get("actions") or [])
        for task in results.get("tasks") or []
    }
    trials = []
    for sim in results["simulations"]:
        task_id = str(sim["task_id"])
        agent_usage = [
            m["usage"]
            for m in sim.get("messages", [])
            if m["role"] == "assistant" and m.get("usage")
        ]
        trials.append(
            Trial(
                task_id=task_id,
                trial=int(sim.get("trial") or 0),
                reward=float((sim.get("reward_info") or {}).get("reward") or 0.0),
                termination=str(sim.get("termination_reason")),
                duration_s=float(sim.get("duration") or 0.0),
                prompt_tokens=sum(u["prompt_tokens"] for u in agent_usage) if agent_usage else None,
                completion_tokens=(
                    sum(u["completion_tokens"] for u in agent_usage) if agent_usage else None
                ),
                agent_cost=_agent_cost(sim),
                tools=(
                    score_calls(calls_from_messages(sim.get("messages") or []), expected[task_id])
                    if task_id in expected
                    else None
                ),
            )
        )
    return trials


def _agent_cost(sim: dict) -> float | None:
    """τ²'s total, or the sum of our messages' costs: τ² reports None when any assistant
    message lacks a cost, and its fixed greeting never has one."""
    if sim.get("agent_cost") is not None:
        return sim["agent_cost"]
    costs = [
        m["cost"]
        for m in sim.get("messages", [])
        if m.get("role") == "assistant" and m.get("cost") is not None
    ]
    return sum(costs) if costs else None
