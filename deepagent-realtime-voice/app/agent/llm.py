"""Chat model for the Deep Agent, chosen by ``LLM_PROVIDER``.

``ollama`` (default): a local Ollama server (``OLLAMA_BASE_URL``) running
``OLLAMA_MODEL``, which must support tool calling (e.g. ``llama3.1:8b``).

``azure``: the org's shared ``llm_service.py``, loaded by file path
(``LLM_SERVICE_PATH``) rather than via ``sys.path`` so the FleetAgent2
project's other modules can't shadow ours. Its ``build_azure_llm``
authenticates with the compute's managed identity and reads
AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_DEPLOYMENT / AZURE_OPENAI_API_VERSION /
AZURE_OAI_CLIENT_ID from the environment.
"""

import importlib.util
import json
import urllib.error
import urllib.request
from pathlib import Path

from langchain_core.language_models import BaseChatModel

from app import config


def build_llm() -> BaseChatModel:
    if config.LLM_PROVIDER == "ollama":
        return _build_ollama()
    if config.LLM_PROVIDER == "azure":
        return _build_azure()
    raise ValueError(f"LLM_PROVIDER must be 'ollama' or 'azure', got {config.LLM_PROVIDER!r}")


def _build_ollama() -> BaseChatModel:
    from langchain_ollama import ChatOllama

    base = config.OLLAMA_BASE_URL.rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as resp:
            models = {m["name"] for m in json.load(resp).get("models", [])}
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Ollama server not reachable at {base} ({exc}); start it with `ollama serve`") from exc
    if config.OLLAMA_MODEL not in models and f"{config.OLLAMA_MODEL}:latest" not in models:
        raise RuntimeError(f"Ollama model {config.OLLAMA_MODEL!r} not pulled; run `ollama pull {config.OLLAMA_MODEL}`")
    return ChatOllama(
        model=config.OLLAMA_MODEL,
        base_url=base,
        num_ctx=config.OLLAMA_NUM_CTX,
        temperature=config.OLLAMA_TEMPERATURE,
        keep_alive=config.OLLAMA_KEEP_ALIVE,
    )


def _build_azure() -> BaseChatModel:
    path = Path(config.LLM_SERVICE_PATH)
    if not path.is_file():
        raise FileNotFoundError(f"LLM_SERVICE_PATH does not exist: {path}")
    spec = importlib.util.spec_from_file_location("org_llm_service", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_azure_llm()
