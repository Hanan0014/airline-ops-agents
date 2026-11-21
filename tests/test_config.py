import pytest

from airline_agents.config import Role, get_model_config
from airline_agents.llm import build_chat_model

ENV_VARS = [
    "DEV_MODEL",
    "USER_SIM_MODEL",
    "EVAL_MODEL",
    "OLLAMA_API_BASE",
    "OLLAMA_NUM_CTX",
    "LOCAL_LLM_TIMEOUT_S",
    "LLM_TEMPERATURE",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for var in ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_cloud_model(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "gemini/gemini-flash-lite-latest")
    cfg = get_model_config(Role.AGENT, env_file=None)
    assert cfg.model == "gemini/gemini-flash-lite-latest"
    assert not cfg.local
    assert cfg.api_base is None
    assert "api_base" not in cfg.litellm_kwargs()


def test_local_model_gets_ollama_settings(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "ollama_chat/qwen3:8b")
    cfg = get_model_config(Role.AGENT, env_file=None)
    assert cfg.local
    assert cfg.api_base == "http://localhost:11434"
    assert cfg.timeout_s == 600
    assert cfg.litellm_kwargs()["num_ctx"] == 16384


def test_custom_ollama_host(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "ollama_chat/qwen3:8b")
    monkeypatch.setenv("OLLAMA_API_BASE", "http://192.168.1.20:11434")
    assert get_model_config(env_file=None).api_base == "http://192.168.1.20:11434"


def test_roles_fall_back_to_dev_model(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "gemini/a")
    assert get_model_config(Role.USER_SIM, env_file=None).model == "gemini/a"
    assert get_model_config(Role.EVAL, env_file=None).model == "gemini/a"
    monkeypatch.setenv("USER_SIM_MODEL", "ollama_chat/b")
    assert get_model_config(Role.USER_SIM, env_file=None).model == "ollama_chat/b"


def test_missing_model_raises():
    with pytest.raises(RuntimeError, match="DEV_MODEL"):
        get_model_config(env_file=None)


def test_build_chat_model_local(monkeypatch):
    monkeypatch.setenv("DEV_MODEL", "ollama_chat/qwen3:8b")
    chat = build_chat_model(get_model_config(env_file=None))
    assert chat.model == "ollama_chat/qwen3:8b"
    assert chat.api_base == "http://localhost:11434"
