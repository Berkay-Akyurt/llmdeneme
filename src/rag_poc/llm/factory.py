"""Konfigurasyona gore LLM istemcisi ureten fabrika."""

from __future__ import annotations

import logging
import os

from ..config import LLMConfig
from ..exceptions import ConfigError
from .base import LLMClient

logger = logging.getLogger(__name__)


def create_llm_client(config: LLMConfig) -> LLMClient:
    if config.provider == "mock":
        from .mock_client import MockLLMClient
        logger.info("Mock LLM istemcisi kullaniliyor (offline, deterministik)")
        return MockLLMClient()

    if config.provider == "anthropic":
        if not (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise ConfigError(
                "Anthropic saglayicisi secildi ama kimlik bilgisi yok. "
                "ANTHROPIC_API_KEY tanimlayin ya da RAG_POC_LLM_PROVIDER=mock ile "
                "offline modda calistirin."
            )
        from .anthropic_client import AnthropicClient
        logger.info("Anthropic istemcisi kullaniliyor (model=%s)", config.model)
        return AnthropicClient(
            model=config.model,
            max_tokens=config.max_tokens,
            timeout_seconds=config.timeout_seconds,
        )

    raise ConfigError(f"Bilinmeyen saglayici: {config.provider}")
