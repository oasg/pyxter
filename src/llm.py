from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI

load_dotenv()

DEFAULT_MODEL = "deepseek-chat"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"

# DeepSeek context limits per model
_MODEL_TOKEN_LIMITS: dict[str, int] = {
    "deepseek-chat": 128_000,
    "deepseek-reasoner": 64_000,
}


def get_llm(model: str = DEFAULT_MODEL, tools: Optional[list[BaseTool]] = None) -> BaseChatModel:
    """Create a ChatOpenAI instance pointed at DeepSeek, optionally with tools bound."""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    llm = ChatOpenAI(
        model=model,
        base_url=DEEPSEEK_BASE_URL,
        api_key=api_key,
    )
    if tools:
        return llm.bind_tools(tools)
    return llm


def get_token_limit(model: str = DEFAULT_MODEL) -> int:
    """Return the context window size for a given model."""
    return _MODEL_TOKEN_LIMITS.get(model, 128_000)


def get_auto_compact_threshold(model: str = DEFAULT_MODEL) -> int:
    """Return the token count at which compaction should be triggered."""
    limit = get_token_limit(model)
    return int(limit * 0.7)


def get_provider_name(_model: str = DEFAULT_MODEL) -> str:
    """Return a human-readable provider name."""
    return "DeepSeek"
