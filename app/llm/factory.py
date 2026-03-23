from __future__ import annotations

from app.core.config import Settings
from app.core.errors import ConfigurationError
from app.llm.base import LLMProvider
from app.llm.mock_provider import MockLLMProvider
from app.llm.openai_provider import OpenAIProvider


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "mock":
        return MockLLMProvider()
    if not settings.effective_openai_key:
        raise ConfigurationError(
            "OPENAI_API_KEY is required when LLM_PROVIDER=openai. "
            "Use LLM_PROVIDER=mock for a local no-key mode."
        )
    return OpenAIProvider(settings)
