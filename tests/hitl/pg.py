"""Shared helper: the project Postgres DSN, or None when it is not reachable."""

from __future__ import annotations

import os


def postgres_dsn() -> str | None:
    dsn = os.getenv("DATABASE_URL")
    if not dsn:
        return None
    try:
        import psycopg

        with psycopg.connect(dsn, connect_timeout=2):
            return dsn
    except Exception:  # noqa: BLE001 - any connection problem: skip
        return None
