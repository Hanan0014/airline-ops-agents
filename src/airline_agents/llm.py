"""Build the LangChain chat model used by our LangGraph agents.

All agents call ``get_chat_model(role)`` — never a provider class directly — so the provider
(Gemini, Ollama, Anthropic, ...) is chosen only by ``.env``.
"""

from __future__ import annotations

from langchain_litellm import ChatLiteLLM

from airline_agents.config import ModelConfig, Role, get_model_config


def build_chat_model(cfg: ModelConfig) -> ChatLiteLLM:
    return ChatLiteLLM(
        model=cfg.model,
        api_base=cfg.api_base,
        temperature=cfg.temperature,
        request_timeout=cfg.timeout_s,
        max_retries=cfg.max_retries,
        model_kwargs=dict(cfg.extra),
    )


def get_chat_model(role: Role = Role.AGENT) -> ChatLiteLLM:
    return build_chat_model(get_model_config(role))
