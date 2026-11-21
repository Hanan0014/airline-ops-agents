# Running with a local model (Ollama)

The project picks its LLMs from `.env` only. Every call goes through **LiteLLM** — our agents via
`airline_agents.llm.get_chat_model()`, τ²-bench natively — so moving from Gemini to a local model is
an `.env` change. No code changes.

```
.env  ──►  airline_agents/config.py  ──►  llm.get_chat_model()   (our LangGraph agents)
                                     └──►  scripts/run_tau2.py    (tau2 agent + simulated user)
```

## 1. Choose the laptop / model size

τ² airline needs a model that does **reliable tool calling** with a long prompt (policy + 14 tools
+ conversation ≈ 8–16k tokens). Rough guide (4-bit quantised models):

| Machine | Model size that runs well | Notes |
|---|---|---|
| 16 GB RAM, no GPU | 7–8B | Works, but slow (tens of seconds per turn). Fine for code testing, weak scores. |
| 32 GB RAM / Apple M-series 32 GB | 14B | Good dev setup. |
| NVIDIA GPU 16–24 GB VRAM, or Mac 48–64 GB unified memory | 27–32B | Best local quality; closest to cloud models. |

Memory matters more than CPU speed. On a Mac, unified memory is shared with the GPU, so 32 GB+ is
the sweet spot. On Windows/Linux, VRAM of the NVIDIA GPU is what counts.

Pick models tagged **tools** on https://ollama.com/search?c=tools (e.g. the Qwen, Llama, Mistral or
Gemma families). Newer is usually better; check the tag supports tool calling.

## 2. Install Ollama

**Native (recommended, especially macOS):** download from https://ollama.com/download, then:

```bash
ollama serve                 # if it isn't already running as an app/service
ollama pull qwen3:14b        # agent model (example)
ollama pull qwen3:8b         # simulated user (example; can be the same model)
ollama run qwen3:8b "hi"     # sanity check
```

**Docker (Linux with NVIDIA GPU):** uncomment the GPU block in `docker-compose.yml`, then:

```bash
docker compose --profile local-llm up -d
docker compose exec ollama ollama pull qwen3:14b
```

## 3. Switch `.env` to local

Comment Profile A and uncomment Profile B:

```bash
# DEV_MODEL=gemini/gemini-flash-lite-latest
# USER_SIM_MODEL=gemini/gemma-4-31b-it
DEV_MODEL=ollama_chat/qwen3:14b
USER_SIM_MODEL=ollama_chat/qwen3:8b
OLLAMA_API_BASE=http://localhost:11434
OLLAMA_NUM_CTX=16384
```

- Use the `ollama_chat/` prefix (not `ollama/`) — it uses Ollama's chat API, which supports tool calls.
- `OLLAMA_NUM_CTX` matters: Ollama's default context is small and silently truncates the policy.
- Mixed is fine: e.g. local agent + Gemini user simulator, to save local compute.
- Ollama on another machine on your network: set `OLLAMA_API_BASE=http://<ip>:11434`.

## 4. Check it works

```bash
uv run python scripts/run_tau2.py --dry-run          # shows which models will be used
uv run python scripts/run_tau2.py --num-tasks 1 --save-to local-smoke
uv run pytest tests/test_config.py
```

## 5. Report results honestly

Scores depend heavily on the model. When you switch, record the model name, quantisation and machine
in every report in `evals/reports/`, and re-run the baseline before comparing experiments — never
compare a Gemini run against a local run.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Ollama is not reachable` | Start `ollama serve`; check `curl http://localhost:11434/api/tags`. |
| Agent never calls tools / writes JSON as text | Model lacks tool support → pick one tagged *tools*; or use `ollama_chat/` prefix. |
| Agent forgets policy rules mid-conversation | Context truncated → raise `OLLAMA_NUM_CTX` (needs more RAM). |
| Timeouts | Raise `LOCAL_LLM_TIMEOUT_S`; keep `--max-concurrency 1`. |
| Very slow | Use a smaller model for `USER_SIM_MODEL`, or keep the user simulator on Gemini. |
