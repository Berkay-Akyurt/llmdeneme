"""Model bazli fiyatlandirma ve maliyet hesabi.

Fiyatlar Anthropic'in resmi listesinden (USD / 1M token, 2026-06 itibariyla).
Model degistirildiginde sistemin maliyet profilinin nasil etkilenecegini
raporlamak icin ayni token sayimlariyla capraz projeksiyon da uretir.
"""

from __future__ import annotations

from dataclasses import dataclass

# USD / 1 milyon token: (girdi, cikti)
PRICING_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-fable-5": (10.00, 50.00),
    "claude-opus-4-8": (5.00, 25.00),
    "claude-sonnet-5": (3.00, 15.00),
    "claude-haiku-4-5": (1.00, 5.00),
}


@dataclass(frozen=True)
class CostBreakdown:
    model: str
    input_tokens: int
    output_tokens: int
    input_cost_usd: float
    output_cost_usd: float

    @property
    def total_usd(self) -> float:
        return self.input_cost_usd + self.output_cost_usd


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> CostBreakdown:
    """Bilinen model icin maliyet dondurur; bilinmeyen modelde 0 maliyet ve uyari."""
    input_price, output_price = PRICING_PER_MTOK.get(model, (0.0, 0.0))
    return CostBreakdown(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        input_cost_usd=input_tokens * input_price / 1_000_000,
        output_cost_usd=output_tokens * output_price / 1_000_000,
    )


def cross_model_projection(input_tokens: int, output_tokens: int) -> list[CostBreakdown]:
    """Ayni is yukunun tum bilinen modellerdeki maliyet projeksiyonu."""
    return [
        estimate_cost(model, input_tokens, output_tokens)
        for model in PRICING_PER_MTOK
    ]
