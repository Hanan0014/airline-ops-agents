"""Start the MCP server on stdin/stdout, for one customer.

    uv run python -m airline_agents.mcp_server --user emma_kim_9957

With DATABASE_URL set, approvals, the daily money limit, duplicate checks and the audit log use
the same Postgres as the live service, and reviewers decide in its approval API (no Telegram card yet).
Without it (or with --no-database) changes that need a reviewer are refused. Bookings live in a
copy of the τ² airline DB that ends with the process.
"""

from __future__ import annotations

import argparse
import os

import anyio
from dotenv import load_dotenv
from mcp.server.stdio import stdio_server

from airline_agents.agents.baseline import backend_tool_runner
from airline_agents.mcp_server.gateway import Gateway, UnknownCustomerError
from airline_agents.mcp_server.server import build_server
from airline_agents.tools.tau2_adapter import Tau2Adapter


def shared_stores(dsn: str) -> dict:
    from airline_agents.db import connection_pool
    from airline_agents.guardrails.audit import PostgresAuditLog
    from airline_agents.guardrails.idempotency import PostgresIdempotencyStore
    from airline_agents.guardrails.limits import PostgresLedger
    from airline_agents.hitl.api import timeout_from_env
    from airline_agents.hitl.approvals import PostgresApprovalStore

    pool = connection_pool(dsn)
    return {
        "approvals": PostgresApprovalStore(dsn, pool=pool),
        "ledger": PostgresLedger(dsn, pool=pool),
        "idempotency": PostgresIdempotencyStore(dsn, pool=pool),
        "audit": PostgresAuditLog(dsn, pool=pool),
        "timeout_s": timeout_from_env(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="airline_agents.mcp_server")
    parser.add_argument("--user", help="the logged-in customer; without it only public tools work")
    parser.add_argument("--no-database", action="store_true", help="do not use DATABASE_URL")
    options = parser.parse_args()
    load_dotenv()
    dsn = "" if options.no_database else os.getenv("DATABASE_URL", "")
    try:
        gateway = Gateway(
            backend_tool_runner(Tau2Adapter()), options.user, **(shared_stores(dsn) if dsn else {})
        )
    except UnknownCustomerError as exc:
        parser.error(str(exc))
    server = build_server(gateway)

    async def serve() -> None:
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())

    anyio.run(serve)


if __name__ == "__main__":
    main()
