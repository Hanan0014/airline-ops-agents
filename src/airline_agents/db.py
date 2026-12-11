"""Postgres connections for the live runtime: pools shared by every conversation.

One pool per row format: the LangGraph checkpointer reads rows as dicts, the stores (approvals,
money ledger, idempotency keys, audit log) as tuples. A connection is checked before it is handed
out, so a database restart costs a reconnect, not the service. Without a pool (tests, scripts)
each call opens and closes its own connection, as before.

`DB_POOL_SIZE` (default 20) caps each pool; the approval API runs up to 40 requests at once, and a
request needs a connection only for single statements, so callers rarely wait.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import Any

import psycopg
from psycopg_pool import ConnectionPool

DEFAULT_POOL_SIZE = 20

Connect = Callable[[], AbstractContextManager[psycopg.Connection[Any]]]


def database_url(dsn: str | None = None) -> str:
    return dsn or os.environ["DATABASE_URL"]


def pool_size_from_env() -> int:
    raw = os.getenv("DB_POOL_SIZE", "")
    try:
        size = int(raw)
    except ValueError:
        return DEFAULT_POOL_SIZE
    return size if size > 0 else DEFAULT_POOL_SIZE


def connection_pool(
    dsn: str | None = None, *, max_size: int | None = None, **connect_kwargs: Any
) -> ConnectionPool:
    """An open pool of autocommit connections, each checked before use."""
    return ConnectionPool(
        database_url(dsn),
        min_size=1,
        max_size=max_size or pool_size_from_env(),
        kwargs={"autocommit": True, **connect_kwargs},
        check=ConnectionPool.check_connection,
        open=True,
    )


def connector(dsn: str | None = None, pool: ConnectionPool | None = None) -> Connect:
    """`with connect() as conn:` — a pooled connection, or a fresh one closed afterwards."""
    if pool is not None:
        return pool.connection
    return lambda: psycopg.connect(database_url(dsn), autocommit=True)
