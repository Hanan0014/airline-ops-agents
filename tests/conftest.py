"""Test-wide setup: only DATABASE_URL is taken from .env, so the Postgres tests run when the
project Postgres is up (docker compose up -d postgres) and skip when it isn't. Nothing else from
.env is loaded: tests never reach Langfuse or an LLM."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

# Empty, not removed: an empty value also keeps the keys in .env from being loaded later.
for _key in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
    os.environ[_key] = ""

_env = Path(__file__).resolve().parents[1] / ".env"
if "DATABASE_URL" not in os.environ and _env.exists():
    url = dotenv_values(_env).get("DATABASE_URL")
    if url:
        os.environ["DATABASE_URL"] = url
