"""Approval API (T-306): reviewers list pending approvals and send decisions that resume runs.

    GET  /approvals?status=pending
    GET  /approvals/{id}
    POST /approvals/{id}/decision   {"decision": "approve"|"edit"|"reject", "edited_args"?,
                                     "reason", "reviewer"}   → resumes the paused run

Every request needs the header `X-Approval-Secret` equal to APPROVAL_API_SECRET; with no secret
configured every request is refused (fail closed). Responses include `time_to_decision_s`.

Run the live service:  uv run uvicorn --factory airline_agents.hitl.api:create_app_from_env
"""

from __future__ import annotations

import hmac
import os
from typing import Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, model_validator

from airline_agents.hitl.approvals import AlreadyDecided
from airline_agents.hitl.runtime import LiveRuntime, NotPending

SECRET_HEADER = "X-Approval-Secret"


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


def create_app(runtime: LiveRuntime, secret: str | None) -> FastAPI:
    app = FastAPI(title="airline-ops approvals")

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
    return create_app(build_live_runtime(model), os.getenv("APPROVAL_API_SECRET"))
