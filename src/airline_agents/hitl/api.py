"""Approval API (T-306): reviewers list pending approvals and send decisions that resume runs.

    GET  /approvals?status=pending
    GET  /approvals/{id}
    POST /approvals/{id}/decision   {"decision": "approve"|"edit"|"reject", "edited_args"?,
                                     "reason", "reviewer"}   → resumes the paused run

Every request needs the header `X-Approval-Secret` equal to APPROVAL_API_SECRET; with no secret
configured every request is refused (fail closed). Responses include `time_to_decision_s`.

Timeout (T-308): while the service runs, a background task resolves approvals left pending for
APPROVAL_TIMEOUT_MINUTES (default 15) as timed out: no write, a follow-up message for the
customer, and the case listed under `GET /approvals?status=timed_out`.

Run the live service:  uv run uvicorn --factory airline_agents.hitl.api:create_app_from_env
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import os
from collections.abc import AsyncIterator
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, model_validator

from airline_agents.hitl.approvals import AlreadyDecided
from airline_agents.hitl.runtime import LiveRuntime, NotPending

SECRET_HEADER = "X-Approval-Secret"
DEFAULT_TIMEOUT_MINUTES = 15.0
SWEEP_EVERY_S = 30.0
log = logging.getLogger(__name__)


def timeout_from_env() -> float:
    """APPROVAL_TIMEOUT_MINUTES in seconds. Missing, unparsable or non-positive values fall back
    to the default: a bad setting must never switch the timeout off."""
    raw = os.getenv("APPROVAL_TIMEOUT_MINUTES", "")
    try:
        minutes = float(raw)
    except ValueError:
        minutes = DEFAULT_TIMEOUT_MINUTES
    if not minutes > 0:
        minutes = DEFAULT_TIMEOUT_MINUTES
    return minutes * 60


async def _sweep(runtime: LiveRuntime, timeout_s: float, every_s: float) -> None:
    while True:
        try:
            for record, _ in await asyncio.to_thread(runtime.time_out_overdue, timeout_s):
                log.warning("approval %s timed out (thread %s)", record.id, record.thread_id)
        except Exception:  # keep sweeping: one failing run must not stop the others' timeouts
            log.exception("approval timeout sweep failed")
        await asyncio.sleep(every_s)


class DecisionIn(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    reviewer: str
    reason: str = ""
    edited_args: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _edit_needs_args(self) -> DecisionIn:
        if self.decision == "edit" and not self.edited_args:
            raise ValueError("an edit needs edited_args")
        return self


def create_app(
    runtime: LiveRuntime,
    secret: str | None,
    *,
    timeout_s: float | None = None,
    sweep_every_s: float = SWEEP_EVERY_S,
) -> FastAPI:
    """The approval API; with `timeout_s`, overdue approvals are timed out in the background."""

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        task = None
        if timeout_s is not None:
            task = asyncio.create_task(_sweep(runtime, timeout_s, sweep_every_s))
        yield
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    app = FastAPI(title="airline-ops approvals", lifespan=lifespan)

    def authorized(x_approval_secret: str | None = Header(default=None)) -> None:
        if (
            not secret
            or not x_approval_secret
            or not hmac.compare_digest(x_approval_secret, secret)
        ):
            raise HTTPException(status_code=401, detail="missing or wrong approval secret")

    guarded = [Depends(authorized)]

    @app.get("/approvals", dependencies=guarded)
    def list_approvals(status: str | None = "pending") -> list[dict[str, Any]]:
        return [r.as_dict() for r in runtime.approvals.list(status=status)]

    @app.get("/approvals/{approval_id}", dependencies=guarded)
    def get_approval(approval_id: int) -> dict[str, Any]:
        record = runtime.approvals.get(approval_id)
        if record is None:
            raise HTTPException(status_code=404, detail="no such approval")
        return record.as_dict()

    @app.post("/approvals/{approval_id}/decision", dependencies=guarded)
    def decide(approval_id: int, body: DecisionIn) -> dict[str, Any]:
        try:
            record, nxt = runtime.decide(
                approval_id,
                body.decision,
                reviewer=body.reviewer,
                reason=body.reason,
                edited_args=body.edited_args,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="no such approval") from exc
        except (AlreadyDecided, NotPending) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"approval": record.as_dict(), "next": nxt}

    return app


def create_app_from_env() -> FastAPI:
    """The live service: guarded multi-agent graph on Postgres with the configured agent model."""
    from airline_agents.config import Role, get_model_config
    from airline_agents.hitl.runtime import build_live_runtime
    from airline_agents.llm import build_chat_model

    model = build_chat_model(get_model_config(Role.AGENT))
    return create_app(
        build_live_runtime(model),
        os.getenv("APPROVAL_API_SECRET"),
        timeout_s=timeout_from_env(),
    )
