"""Approval API (T-306): reviewers list pending approvals and send decisions that resume runs.

    GET  /approvals?status=pending
    GET  /approvals/{id}
    POST /approvals/{id}/decision   {"decision": "approve"|"edit"|"reject", "edited_args"?,
                                     "reason", "reviewer"}   → resumes the paused run

Every request needs the header `X-Approval-Secret` equal to APPROVAL_API_SECRET; with no secret
configured every request is refused (fail closed). Responses include `time_to_decision_s`.

Timeout (T-308): while the service runs, a background task resolves approvals left pending for
APPROVAL_TIMEOUT_MINUTES (default 15) as timed out: no write, a follow-up message for the
customer, and the case listed under `GET /approvals?status=timed_out`. The same task finishes
runs whose decision is stored but whose resume failed (LiveRuntime.resume_stuck).

Telegram (T-307): with TELEGRAM_BOT_TOKEN and TELEGRAM_REVIEWER_CHAT_ID set, every new approval
is also sent as a card with Approve / Reject buttons to the reviewer chat, and the service
long-polls Telegram for button presses (no public URL needed). Without them, Telegram is off.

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

from airline_agents.hitl.approvals import AlreadyDecidedError
from airline_agents.hitl.runtime import STUCK_WINDOW_S, LiveRuntime, NotPendingError
from airline_agents.hitl.telegram import TelegramBotApi, TelegramChannel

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


def telegram_from_env() -> TelegramChannel | None:
    """The Telegram channel when both settings are present and the chat id is a number."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.getenv("TELEGRAM_REVIEWER_CHAT_ID", "").strip()
    if not token or not chat:
        return None
    try:
        chat_id = int(chat)
    except ValueError:
        log.warning("TELEGRAM_REVIEWER_CHAT_ID is not a number: Telegram approvals are off")
        return None
    return TelegramChannel(TelegramBotApi(token), chat_id)


async def _poll(channel: TelegramChannel, runtime: LiveRuntime, timeout: int) -> None:
    offset: int | None = None
    while True:
        try:
            offset = await asyncio.to_thread(channel.poll_once, runtime, offset, timeout)
        except Exception:  # Telegram unreachable: try again shortly; approvals keep working
            log.exception("telegram polling failed")
            await asyncio.sleep(5)
        await asyncio.sleep(0.01)  # never a busy loop, even if Telegram answers at once


async def _sweep(runtime: LiveRuntime, timeout_s: float, every_s: float) -> None:
    while True:
        try:
            for record, _ in await asyncio.to_thread(runtime.time_out_overdue, timeout_s):
                log.warning("approval %s timed out (thread %s)", record.id, record.thread_id)
            since = runtime.clock() - STUCK_WINDOW_S
            for record, _ in await asyncio.to_thread(runtime.resume_stuck, since):
                log.warning("approval %s resumed after a failed run", record.id)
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
    telegram: TelegramChannel | None = None,
    poll_timeout: int = 25,
) -> FastAPI:
    """The approval API. With `timeout_s`, overdue approvals are timed out in the background;
    with `telegram`, button presses from the reviewer chat are polled in the background."""

    @contextlib.asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        tasks = []
        if timeout_s is not None:
            tasks.append(asyncio.create_task(_sweep(runtime, timeout_s, sweep_every_s)))
        if telegram is not None:
            tasks.append(asyncio.create_task(_poll(telegram, runtime, poll_timeout)))
        yield
        for task in tasks:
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
            record, next_pause = runtime.decide(
                approval_id,
                body.decision,
                reviewer=body.reviewer,
                reason=body.reason,
                edited_args=body.edited_args,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="no such approval") from exc
        except (AlreadyDecidedError, NotPendingError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"approval": record.as_dict(), "next": next_pause}

    return app


def create_app_from_env() -> FastAPI:
    """The live service: guarded multi-agent graph on Postgres with the configured agent model."""
    from airline_agents.config import Role, get_model_config
    from airline_agents.hitl.runtime import build_live_runtime
    from airline_agents.llm import build_chat_model

    model = build_chat_model(get_model_config(Role.AGENT))
    runtime = build_live_runtime(model)
    telegram = telegram_from_env()
    if telegram is not None:
        runtime.listeners.append(telegram)
    return create_app(
        runtime,
        os.getenv("APPROVAL_API_SECRET"),
        timeout_s=timeout_from_env(),
        telegram=telegram,
    )
