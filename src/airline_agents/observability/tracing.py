"""Langfuse tracing for agent conversations (plan §8).

One Langfuse **trace per conversation**; every graph invoke (one customer turn) is a `turn`
span under it, and LangGraph/LangChain callbacks add the nodes, LLM generations and tool calls:

    trace  "airline_ops_baseline · task 7 · trial 1"   session = run name, tags task:/trial:/...
      turn → specialist → generation (model, tokens, cost)
           → tools      → tool "cancel_reservation" (input, output, risk tier, ERROR if failed)

Tracing is optional: without LANGFUSE_PUBLIC_KEY/SECRET_KEY (or with
LANGFUSE_TRACING_ENABLED=false) everything here is a no-op, so tests and CI need no Langfuse.
All exported data passes through `masking` twice: field-aware on inputs/outputs/metadata, then
as text over every span attribute (catches API keys inside error messages).
"""

from __future__ import annotations

import json
import os
import random
import secrets
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import get_callback_manager_for_config
from langfuse import Langfuse, propagate_attributes
from langfuse.langchain import CallbackHandler
from langfuse.types import MaskOtelSpansParams, MaskOtelSpansResult, OtelSpanPatch
from opentelemetry.sdk.trace.id_generator import IdGenerator

from airline_agents.observability.masking import mask_data, mask_text
from airline_agents.tools.registry import TOOLS, ToolSpec

# ---------------------------------------------------------------- masking hooks


def _mask(*, data: Any, **_: Any) -> Any:
    return mask_data(data)


def _mask_spans(*, params: MaskOtelSpansParams) -> MaskOtelSpansResult | None:
    """Export-stage safety net: mask every string attribute of every span as plain text."""
    patches = {}
    for identifier, span in params.spans.items():
        updates = {}
        for key, value in span.attributes.items():
            if isinstance(value, str):
                masked = mask_text(value)
                if masked != value:
                    updates[key] = masked
            elif isinstance(value, tuple) and all(isinstance(v, str) for v in value):
                masked_items = tuple(mask_text(v) for v in value)
                if masked_items != value:
                    updates[key] = masked_items
        if updates:
            patches[identifier] = OtelSpanPatch(set_attributes=updates)
    return MaskOtelSpansResult(span_patches=patches)


class UniqueIdGenerator(IdGenerator):
    """Ids from the operating system. The default takes them from Python's `random`, which τ² seeds
    with the same number for every run: different conversations then share ids and get mixed up."""

    def generate_span_id(self) -> int:
        return secrets.randbits(64) or 1  # 0 is not a valid id

    def generate_trace_id(self) -> int:
        return secrets.randbits(128) or 1


def make_client(**kwargs: Any) -> Langfuse:
    """A Langfuse client with our masking and ids installed (kwargs go to `Langfuse(...)`)."""
    return Langfuse(
        mask=_mask, mask_otel_spans=_mask_spans, id_generator=UniqueIdGenerator(), **kwargs
    )


# ---------------------------------------------------------------- what a trace is tagged with


@dataclass(frozen=True)
class TraceInfo:
    agent: str
    model: str
    task_id: str | None = None
    trial: int | None = None
    seed: int | None = None
    run: str | None = None  # τ² --save-to name; becomes the Langfuse session

    def name(self) -> str:
        parts = [self.agent]
        if self.task_id is not None:
            parts.append(f"task {self.task_id}")
        if self.trial is not None:
            parts.append(f"trial {self.trial}")
        return " · ".join(parts)

    def tags(self) -> list[str]:
        tags = [f"agent:{self.agent}", f"model:{self.model}"]
        if self.task_id is not None:
            tags.append(f"task:{self.task_id}")
        if self.trial is not None:
            tags.append(f"trial:{self.trial}")
        return tags

    def metadata(self) -> dict[str, str]:
        fields = {
            "agent": self.agent,
            "model": self.model,
            "task_id": self.task_id,
            "trial": self.trial,
            "seed": self.seed,
            "run": self.run,
        }
        return {key: str(value) for key, value in fields.items() if value is not None}


def trial_for_seed(run_seed: int, seed: int, max_trials: int = 100) -> int | None:
    """τ² gives agents only the per-trial seed; recover the trial index the way τ² made it."""
    rng = random.Random(run_seed)
    for trial in range(max_trials):
        if rng.randint(0, 1000000) == seed:
            return trial
    return None


# ---------------------------------------------------------------- tracer & conversation


class ConversationTrace:
    def __init__(self, client: Langfuse | None, public_key: str | None, info: TraceInfo) -> None:
        self.info = info
        self._client = client
        self._public_key = public_key
        self.trace_id = f"{UniqueIdGenerator().generate_trace_id():032x}" if client else None
        self._scored: set[str] = set()

    @contextmanager
    def turn(self) -> Iterator[dict[str, Any]]:
        """Context for one graph invoke; yields config entries to merge into the invoke config."""
        if self._client is None:
            yield {}
            return
        handler = CallbackHandler(
            public_key=self._public_key, trace_context={"trace_id": self.trace_id}
        )
        with propagate_attributes(
            session_id=self.info.run,
            tags=self.info.tags(),
            metadata=self.info.metadata(),
            trace_name=self.info.name(),
        ):
            yield {"callbacks": [handler], "run_name": "turn"}

    def report_guardrails(self, events: list[dict[str, str]]) -> None:
        """Make a conversation with BLOCK / NEEDS_APPROVAL filterable in Langfuse.

        A BOOLEAN score per kind (`guardrail_block`, `guardrail_needs_approval`; once per
        conversation, the comment lists the rules) and a `guardrail.summary` span that adds
        `guardrail:*` and `rule:*` tags to the trace.
        """
        if self._client is None or self.trace_id is None:
            return
        flagged = [e for e in events if e.get("action") in FLAGGED_OUTCOMES]
        if not flagged:
            return
        for outcome in FLAGGED_OUTCOMES:
            hits = [e for e in flagged if e["action"] == outcome]
            if not hits or outcome in self._scored:
                continue
            self._scored.add(outcome)
            rules = sorted({e.get("rule_id", "") for e in hits} - {""})
            self._client.create_score(
                name=f"guardrail_{outcome.lower()}",
                value=1,
                data_type="BOOLEAN",
                trace_id=self.trace_id,
                comment=", ".join(rules),
            )
        with propagate_attributes(
            session_id=self.info.run,
            tags=self.info.tags() + guardrail_tags(flagged),
            metadata=self.info.metadata(),
            trace_name=self.info.name(),
        ):
            span = self._client.start_observation(
                trace_context={"trace_id": self.trace_id},
                name="guardrail.summary",
                as_type="span",
                metadata={
                    "decisions": [
                        f"{e['guardrail']}:{e['action']}:{e.get('rule_id', '')}" for e in flagged
                    ]
                },
            )
            span.end()


class Tracer:
    def __init__(self, client: Langfuse | None, public_key: str | None = None) -> None:
        self._client = client
        self._public_key = public_key

    @classmethod
    def from_env(cls, env_file: str | None = ".env") -> Tracer:
        if env_file:
            load_dotenv(env_file, override=False)
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        enabled = os.getenv("LANGFUSE_TRACING_ENABLED", "true").strip().lower() != "false"
        if not (public_key and secret_key and enabled):
            return cls(None)
        return cls(make_client(public_key=public_key, secret_key=secret_key), public_key)

    @property
    def enabled(self) -> bool:
        return self._client is not None

    @property
    def client(self) -> Langfuse | None:
        return self._client

    def conversation(self, info: TraceInfo) -> ConversationTrace:
        return ConversationTrace(self._client, self._public_key, info)

    def flush(self) -> None:
        if self._client is not None:
            self._client.flush()


_tracer: Tracer | None = None


def get_tracer() -> Tracer:
    """Process-wide tracer from .env (one Langfuse client per process)."""
    global _tracer
    if _tracer is None:
        _tracer = Tracer.from_env()
    return _tracer


# ---------------------------------------------------------------- tool spans


class ToolCallFailedError(Exception):
    """Marks a tool span as ERROR; the agent still receives the error text as the tool result."""


def record_tool_call(
    config: RunnableConfig,
    name: str,
    args: dict[str, Any],
    result: str,
    tools: Mapping[str, ToolSpec] = TOOLS,
) -> None:
    """Emit a `tool` span (input, output, risk tier) under the current graph node.

    Pure LangChain callbacks: with no tracer attached this does nothing.
    """
    manager = get_callback_manager_for_config(config).copy()
    spec = tools.get(name)
    manager.add_metadata(
        {
            "risk_tier": spec.risk_tier.value if spec else "unknown",
            "irreversible": bool(spec and spec.irreversible),
        },
        inherit=False,
    )
    run = manager.on_tool_start({"name": name}, json.dumps(args), inputs=args, name=name)
    if result.startswith("Error:"):
        run.on_tool_error(ToolCallFailedError(result))
    else:
        run.on_tool_end(result)


class GuardrailBlockedError(Exception):
    """Marks a guardrail span as ERROR in Langfuse so blocked actions are easy to find."""


def record_guardrail_event(
    config: RunnableConfig, event: dict[str, str], args: dict[str, Any] | None = None
) -> None:
    """Emit a `guardrail.<layer>` span: metadata layer, outcome, rule_id, reason, agent, tool
    (and reviewer for approvals); input = tool + PII-masked args.

    BLOCK ends the span as an error; other outcomes end it normally. No tracer → no-op.
    """
    manager = get_callback_manager_for_config(config).copy()
    metadata = {
        "layer": event["guardrail"],
        "outcome": event["action"],
        "rule_id": event.get("rule_id", ""),
        "reason": event.get("reason", ""),
        "agent": event.get("agent", ""),
        "tool": event.get("tool", ""),
    }
    if "reviewer" in event:
        metadata["reviewer"] = event["reviewer"]
    manager.add_metadata(metadata, inherit=False)
    name = f"guardrail.{event['guardrail']}"
    run = manager.on_chain_start(
        {"name": name}, {"tool": event.get("tool"), "args": mask_data(args or {})}, name=name
    )
    if event["action"] == "BLOCK":
        run.on_chain_error(GuardrailBlockedError(event.get("reason", "blocked")))
    else:
        run.on_chain_end({"outcome": event["action"]})


# ---------------------------------------------------------------- filtering traces by guardrail

FLAGGED_OUTCOMES = ("BLOCK", "NEEDS_APPROVAL")


def guardrail_tags(events: list[dict[str, str]]) -> list[str]:
    """Trace tags for BLOCK / NEEDS_APPROVAL decisions: `guardrail:block`, `rule:P-20`, ..."""
    tags: set[str] = set()
    for event in events:
        if event.get("action") in FLAGGED_OUTCOMES:
            tags.add(f"guardrail:{event['action'].lower()}")
            tags.update(f"rule:{r}" for r in event.get("rule_id", "").split("+") if r)
    return sorted(tags)
