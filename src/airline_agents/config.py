"""Model configuration — the single place that decides which LLM each role uses.

Every model is a LiteLLM model string ``<provider>/<model>``, read from ``.env``:

    gemini/gemini-flash-lite-latest   (Google, cloud)
    ollama_chat/qwen3:14b             (local, via Ollama)
    anthropic/<model> · openai/<model> · groq/<model> · openrouter/<model> ...

Switching cloud <-> local is an ``.env`` change only; no code changes. See ``docs/local-models.md``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import StrEnum

from dotenv import load_dotenv

LOCAL_PROVIDERS = ("ollama/", "ollama_chat/")
DEFAULT_OLLAMA_API_BASE = "http://localhost:11434"


class Role(StrEnum):
    """Who is calling the model."""

    AGENT = "agent"  # our agents during development
    USER_SIM = "user_sim"  # tau2 simulated customer
    EVAL = "eval"  # our agents during final eval runs


# Which .env variable holds the model for each role.
ROLE_ENV = {
    Role.AGENT: "DEV_MODEL",
    Role.USER_SIM: "USER_SIM_MODEL",
    Role.EVAL: "EVAL_MODEL",
}


def is_local(model: str) -> bool:
    return model.startswith(LOCAL_PROVIDERS)


@dataclass(frozen=True)
class ModelConfig:
    """Everything needed to call one model through LiteLLM."""

    model: str
    temperature: float = 0.0
    timeout_s: float = 120.0
    max_retries: int = 3
    api_base: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def local(self) -> bool:
        return is_local(self.model)

    def litellm_kwargs(self) -> dict:
        """Keyword args for ``litellm.completion`` / tau2 ``--agent-llm-args``."""
        kwargs: dict = {"temperature": self.temperature, **self.extra}
        if self.api_base:
            kwargs["api_base"] = self.api_base
        return kwargs


def get_model_config(role: Role = Role.AGENT, *, env_file: str | None = ".env") -> ModelConfig:
    """Resolve the model for a role from the environment.

    Fallbacks: EVAL -> DEV_MODEL, USER_SIM -> DEV_MODEL, so a single DEV_MODEL is enough to start.
    Local models get a longer timeout and the Ollama base URL.
    """
    if env_file:
        load_dotenv(env_file, override=False)

    model = os.getenv(ROLE_ENV[role], "").strip() or os.getenv("DEV_MODEL", "").strip()
    if not model:
        raise RuntimeError(
            f"No model configured for role '{role}'. Set {ROLE_ENV[role]} (or DEV_MODEL) in .env, "
            "e.g. DEV_MODEL=gemini/gemini-flash-lite-latest or DEV_MODEL=ollama_chat/qwen3:8b"
        )

    temperature = float(os.getenv("LLM_TEMPERATURE", "0"))
    if is_local(model):
        return ModelConfig(
            model=model,
            temperature=temperature,
            timeout_s=float(os.getenv("LOCAL_LLM_TIMEOUT_S", "600")),
            max_retries=1,
            api_base=os.getenv("OLLAMA_API_BASE", DEFAULT_OLLAMA_API_BASE),
            extra={"num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "16384"))},
        )
    return ModelConfig(
        model=model,
        temperature=temperature,
        timeout_s=float(os.getenv("LLM_TIMEOUT_S", "120")),
    )
