"""The MCP side of `gateway.py`: lists the tools, asks the person, returns the results.

Before a change the server asks the person through MCP's elicitation. Newer clients (2026-07-28)
get the question as the result and call again with the answer; older ones are asked during the
call. A client that cannot show a question cannot change anything.

The answer is as good as the program that shows the question: one that answers by itself gets
past the customer's yes, but not past the identity, policy, money and approval checks.
"""

from __future__ import annotations

import uuid
from typing import Any

import anyio.to_thread
from mcp import types
from mcp.server import Server
from mcp.server.context import ServerRequestContext
from mcp_types.version import MODERN_PROTOCOL_VERSIONS
from pydantic import BaseModel, ValidationError

from airline_agents.mcp_server.gateway import Answer, Gateway, Question, Reason, Reply
from airline_agents.tools.registry import TOOLS, ToolSpec, openai_schema

CHECK_APPROVAL = "check_approval"
INSTRUCTIONS = """\
Airline tools for one customer, who is already identified. Look a booking up before changing it.
Before a change the server itself asks the customer to confirm. Some changes also need a reviewer:
then you get a request number for check_approval. If a call is BLOCKED, explain the reason to the
customer and do not repeat it."""


class _ReasonAnswer(BaseModel):
    confirm: bool
    reason: Reason


class _YesNo(BaseModel):
    confirm: bool


def _tool(spec: ToolSpec) -> types.Tool:
    return types.Tool(
        name=spec.name,
        description=spec.description,
        input_schema=openai_schema(spec)["function"]["parameters"],
        annotations=types.ToolAnnotations(
            read_only_hint=not spec.is_write, destructive_hint=spec.is_write
        ),
        _meta={
            "airline-ops/risk_tier": spec.risk_tier.value,
            "airline-ops/irreversible": spec.irreversible,
        },
    )


APPROVAL_TOOL = types.Tool(
    name=CHECK_APPROVAL,
    description="Ask whether a reviewer has decided. If they approved, the change is made now.",
    input_schema={
        "type": "object",
        "properties": {"approval_id": {"type": "integer", "description": "The request number"}},
        "required": ["approval_id"],
    },
    annotations=types.ToolAnnotations(read_only_hint=False, destructive_hint=True),
)


def _result(reply: Reply) -> types.CallToolResult:
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=reply.text)], is_error=reply.error
    )


def _form(question: Question) -> types.ElicitRequest:
    fields: dict[str, Any] = {"confirm": {"type": "boolean", "title": "Yes, do this"}}
    if question.asks_reason:
        fields["reason"] = {
            "type": "string",
            "title": "Why are you cancelling?",
            "enum": list(Reason.__args__),
        }
    return types.ElicitRequest(
        params=types.ElicitRequestFormParams(
            message=question.text,
            requested_schema={"type": "object", "properties": fields, "required": list(fields)},
        )
    )


def _answer(question: Question, result: Any) -> Answer | None:
    """None: no usable answer, which counts as a no."""
    if not isinstance(result, types.ElicitResult) or result.action != "accept":
        return None
    try:
        form = _ReasonAnswer if question.asks_reason else _YesNo
        return Answer(**form.model_validate(result.content or {}, strict=True).model_dump())
    except ValidationError:
        return None


def build_server(gateway: Gateway) -> Server[Any]:
    asked: dict[str, Question] = {}  # questions waiting for an answer, each used once

    async def list_tools(ctx: Any, params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[*map(_tool, gateway.tools()), APPROVAL_TOOL])

    async def call_tool(
        ctx: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult | types.InputRequiredResult:
        name, args = params.name, params.arguments or {}

        async def run(work: Any, *given: Any) -> types.CallToolResult:
            return _result(await anyio.to_thread.run_sync(work, *given))

        if name == CHECK_APPROVAL:
            number = args.get("approval_id")
            if type(number) is not int:
                return _result(Reply("Error: approval_id must be a number.", True))
            return await run(gateway.check_approval, number)
        if name not in TOOLS or not TOOLS[name].is_write:
            return await run(gateway.run, name, args)

        if params.request_state is not None:  # the call again, with the person's answer
            question = asked.pop(params.request_state, None)
            answer = question and _answer(question, (params.input_responses or {}).get("confirm"))
            return await run(gateway.run, name, args, question, answer)

        question = await anyio.to_thread.run_sync(gateway.question, name, args)
        if isinstance(question, Reply):
            return _result(question)
        can = ctx.session.client_capabilities
        if can is None or can.elicitation is None:
            return await run(gateway.run, name, args)  # nobody to ask: refused and logged
        if ctx.protocol_version in MODERN_PROTOCOL_VERSIONS:
            token = uuid.uuid4().hex
            asked[token] = question
            return types.InputRequiredResult(
                input_requests={"confirm": _form(question)}, request_state=token
            )
        form = _form(question).params
        result = await ctx.session.elicit_form(
            form.message, form.requested_schema, related_request_id=ctx.request_id
        )
        return await run(gateway.run, name, args, question, _answer(question, result))

    return Server(
        "airline-ops",
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=call_tool,
    )
