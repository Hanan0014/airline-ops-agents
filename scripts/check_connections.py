"""Check every external connection the project depends on. Never prints secrets.

uv run python scripts/check_connections.py          # all checks
uv run python scripts/check_connections.py --no-llm # skip LLM calls (saves free-tier quota)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

from dotenv import load_dotenv

SECRET_PATTERNS = [
    r"key=[^&\s\"']+",
    r"AIza[0-9A-Za-z_\-]{20,}",
    r"AQ\.[0-9A-Za-z_\-]{20,}",
    r"sk-[0-9A-Za-z_\-]{10,}",
    r"sk-lf-[0-9A-Za-z_\-]+",
    r"pk-lf-[0-9A-Za-z_\-]+",
    r"bot\d+:[0-9A-Za-z_\-]+",
]


def redact(text: str) -> str:
    for pattern in SECRET_PATTERNS:
        text = re.sub(pattern, "<redacted>", text)
    for name, value in os.environ.items():
        if value and len(value) > 12 and any(s in name for s in ("KEY", "TOKEN", "SECRET")):
            text = text.replace(value, "<redacted>")
    return text


RESULTS: list[tuple[str, str, str]] = []


def check(name: str):
    def wrap(fn):
        def run(*args, **kwargs):
            t0 = time.time()
            try:
                detail = fn(*args, **kwargs) or ""
                status = "SKIP" if detail.startswith("skip") else "OK"
            except Exception as e:  # noqa: BLE001 - report any failure
                status, detail = "FAIL", f"{type(e).__name__}: {e}"
            detail = redact(str(detail)).replace("\n", " ")[:150]
            RESULTS.append((status, name, f"{detail} ({time.time() - t0:.1f}s)"))

        return run

    return wrap


@check("Postgres")
def postgres():
    import psycopg

    with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=5) as conn:
        return conn.execute("select version()").fetchone()[0].split(" on ")[0]


@check("Langfuse")
def langfuse():
    from langfuse import get_client

    if not os.getenv("LANGFUSE_PUBLIC_KEY"):
        return "skip: LANGFUSE_PUBLIC_KEY not set"
    ok = get_client().auth_check()
    if not ok:
        raise RuntimeError("auth_check returned False")
    return f"auth ok · {os.getenv('LANGFUSE_BASE_URL') or os.getenv('LANGFUSE_HOST')}"


@check("tau2-bench airline domain")
def tau2():
    from tau2.domains.airline.environment import get_environment

    env = get_environment()
    tools = env.get_tools() if hasattr(env, "get_tools") else []
    return f"loaded · {len(tools)} tools"


def llm_check(role_label: str, model: str):
    @check(f"LLM {role_label}: {model}")
    def run():
        import litellm

        from airline_agents.config import is_local

        kwargs = {}
        if is_local(model):
            kwargs["api_base"] = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_user_details",
                    "description": "Get user details",
                    "parameters": {
                        "type": "object",
                        "properties": {"user_id": {"type": "string"}},
                        "required": ["user_id"],
                    },
                },
            }
        ]
        r = litellm.completion(
            model=model,
            messages=[{"role": "user", "content": "Look up user sara_doe_496"}],
            tools=tools,
            num_retries=0,
            timeout=60,
            **kwargs,
        )
        called = bool(r.choices[0].message.tool_calls)
        if not called:
            raise RuntimeError("model answered but did not call the tool")
        return "tool calling ok"

    run()


@check("Ollama (local models)")
def ollama():
    import httpx

    base = os.getenv("OLLAMA_API_BASE", "http://localhost:11434")
    try:
        tags = httpx.get(f"{base}/api/tags", timeout=3).json().get("models", [])
    except httpx.HTTPError:
        return "skip: not running (only needed for local models)"
    return f"{len(tags)} models: " + ", ".join(m["name"] for m in tags[:5])


@check("Telegram bot (stretch)")
def telegram():
    import httpx

    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        return "skip: TELEGRAM_BOT_TOKEN not set"
    r = httpx.get(f"https://api.telegram.org/bot{token}/getMe", timeout=10).json()
    if not r.get("ok"):
        raise RuntimeError(r.get("description", "getMe failed"))
    chat = "set" if os.getenv("TELEGRAM_REVIEWER_CHAT_ID") else "NOT set"
    return f"@{r['result']['username']} · reviewer chat id {chat}"


@check("GitHub (ssh)")
def github():
    out = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-T", "git@github.com"],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    msg = (out.stderr or out.stdout).strip()
    if "successfully authenticated" not in msg:
        raise RuntimeError(msg[:120])
    return msg.split("!")[0]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-llm", action="store_true", help="skip LLM calls")
    args = parser.parse_args()
    load_dotenv(".env", override=False)

    postgres()
    langfuse()
    tau2()
    if not args.no_llm:
        from airline_agents.config import Role, get_model_config

        seen = set()
        for role in (Role.AGENT, Role.USER_SIM, Role.EVAL):
            model = get_model_config(role, env_file=None).model
            if model not in seen:
                seen.add(model)
                llm_check(role.value, model)
    ollama()
    telegram()
    github()

    width = max(len(n) for _, n, _ in RESULTS)
    for status, name, detail in RESULTS:
        print(f"{status:4}  {name:<{width}}  {detail}")
    return 1 if any(s == "FAIL" for s, _, _ in RESULTS) else 0


if __name__ == "__main__":
    sys.exit(main())
