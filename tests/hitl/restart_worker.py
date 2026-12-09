"""Process 1 of the restart test: run a conversation until it pauses for approval, then die.

Usage: python restart_worker.py <thread_id>   (DATABASE_URL set; prints the customer-facing pause)
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from script_model import INTRO, ConversationScript

from airline_agents.hitl.runtime import build_live_runtime

thread = sys.argv[1]
runtime = build_live_runtime(
    ConversationScript(), dsn=os.environ["DATABASE_URL"], policy="# policy"
)
runtime.start(thread)
runtime.send(thread, INTRO)
shown = runtime.send(thread, "yes")
print(json.dumps(shown), flush=True)
os._exit(0)  # no cleanup, no graceful shutdown: like a crash
