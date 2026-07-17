"""LLM saglayicilarinin ortak arayuzu.

Pipeline bu protokole karsi yazilir; Anthropic yerine mock (ya da ileride
baska bir saglayici) koymak tek satirlik konfigurasyondur. Bu ayrim hem
test edilebilirligin hem de "model degisirse ne olur" analizinin temeli.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class LLMResponse:
    """Tek bir uretim cagrisinin sonucu ve olcumleri."""

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None = None
    tokens_estimated: bool = False  # mock'ta True: sayimlar yaklasik


class LLMClient(Protocol):
    """Tum saglayicilarin uygulamasi gereken minimal arayuz."""

    @property
    def model(self) -> str: ...

    def generate(self, system: str, user: str) -> LLMResponse: ...
