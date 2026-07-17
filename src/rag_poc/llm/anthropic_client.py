"""Anthropic Claude API istemcisi.

Resmi `anthropic` SDK'sini kullanir. SDK 429/5xx/ag hatalarini kendisi
ussel geri cekilmeyle yeniden dener (max_retries); burada tipli hatalari
uygulamanin LLMError'ina cevirip retryable bayragini isaretliyoruz.
Sistem promptu sabit oldugu icin prompt caching ile isaretlenir: ayni
oturumdaki ardil sorgularda girdi maliyeti dusurur.
"""

from __future__ import annotations

import logging

import anthropic

from ..exceptions import LLMError
from .base import LLMResponse

logger = logging.getLogger(__name__)


class AnthropicClient:
    def __init__(
        self,
        model: str = "claude-opus-4-8",
        max_tokens: int = 1024,
        timeout_seconds: float = 120.0,
        max_retries: int = 3,
    ) -> None:
        self._model = model
        self._max_tokens = max_tokens
        # API anahtari/ profil cozunurlugu SDK'ya birakilir (ANTHROPIC_API_KEY vb.)
        self._client = anthropic.Anthropic(timeout=timeout_seconds, max_retries=max_retries)

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, user: str) -> LLMResponse:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                system=[{
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }],
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.AuthenticationError as exc:
            raise LLMError(f"Kimlik dogrulama basarisiz: {exc.message}") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Model bulunamadi ({self._model}): {exc.message}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Hiz limiti asildi (SDK yeniden denemeleri tukendi)",
                           retryable=True) from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"API hatasi {exc.status_code}: {exc.message}",
                           retryable=exc.status_code >= 500) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Ag hatasi: {exc}", retryable=True) from exc

        if response.stop_reason == "refusal":
            raise LLMError("Model istegi guvenlik nedeniyle reddetti (stop_reason=refusal)")

        text = "".join(block.text for block in response.content if block.type == "text")
        if response.stop_reason == "max_tokens":
            logger.warning("Cevap max_tokens sinirinda kesildi (model=%s)", self._model)

        return LLMResponse(
            text=text,
            model=response.model,
            input_tokens=response.usage.input_tokens
            + (response.usage.cache_creation_input_tokens or 0)
            + (response.usage.cache_read_input_tokens or 0),
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
        )
