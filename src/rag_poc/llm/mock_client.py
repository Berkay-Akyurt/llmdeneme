"""Deterministik offline LLM: baglamdan cikarimsal (extractive) cevap uretir.

Amaci iki katli:
1. Birim/entegrasyon testleri ag ve API anahtari olmadan kosabilsin.
2. Degerlendirme harness'i ucuz sekilde smoke-test edilebilsin.

Strateji: prompt'un "Soru:" satirindaki terimleri iceren cumleleri baglam
chunk'larindan secip birlestirir. Token sayimlari karakter/4 sezgiseliyle
YAKLASIKTIR ve tokens_estimated=True ile isaretlenir.
"""

from __future__ import annotations

import re
import time

from ..retrieval import tokenize
from .base import LLMResponse

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_QUESTION_RE = re.compile(r"Soru:\s*(.+)$", re.MULTILINE)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockLLMClient:
    def __init__(self, model: str = "mock-extractive", latency_seconds: float = 0.0,
                 max_sentences: int = 6) -> None:
        self._model = model
        self._latency = latency_seconds
        self._max_sentences = max_sentences

    @property
    def model(self) -> str:
        return self._model

    def generate(self, system: str, user: str) -> LLMResponse:
        if self._latency:
            time.sleep(self._latency)

        # Prompt sablonundan soruyu ve baglami ayir
        match = _QUESTION_RE.search(user)
        question = match.group(1) if match else user
        context = user[: match.start()] if match else user
        # Markdown'daki satir kirilmalarini duzles: cumleler tek satira insin
        context = re.sub(r"\s+", " ", context)
        query_terms = set(tokenize(question))

        selected: list[str] = []
        for sentence in _SENTENCE_SPLIT.split(context):
            sentence = sentence.strip()
            if len(sentence) < 20 or sentence in selected:
                continue
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap >= 2:
                selected.append(sentence)
            if len(selected) >= self._max_sentences:
                break

        text = " ".join(selected) if selected else "Baglamda bu soruya dair bilgi bulamadim."
        return LLMResponse(
            text=text,
            model=self._model,
            input_tokens=_estimate_tokens(system + user),
            output_tokens=_estimate_tokens(text),
            stop_reason="end_turn",
            tokens_estimated=True,
        )
