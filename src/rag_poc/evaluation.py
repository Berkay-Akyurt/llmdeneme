"""Degerlendirme harness'i.

Golden QA setindeki her soru pipeline'dan gecirilir ve uc eksende olculur:

1. Retrieval kalitesi  : hit@k (beklenen dokuman ilk k icinde mi) ve MRR.
2. Cevap dogrulugu     : beklenen anahtar kelimelerin cevaptaki kapsami
                         (keyword coverage); esik ustu ise "dogru" sayilir.
3. Operasyonel metrik  : gecikme (ort/p95, retrieval vs uretim ayrik),
                         token kullanimi ve USD maliyet.

Anahtar kelime kapsami LLM-as-judge'a gore kaba ama deterministik, ucuz ve
offline calisabilir bir vekildir; raporda sinirlari tartisilir.
"""

from __future__ import annotations

import json
import logging
import statistics
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from .costs import CostBreakdown, cross_model_projection
from .exceptions import EvaluationError
from .pipeline import RAGPipeline, RAGResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QAItem:
    item_id: str
    question: str
    expected_source: str          # dogru cevabin bulundugu dosya
    expected_keywords: list[str]  # cevapta gecmesi beklenen ifadeler


@dataclass(frozen=True)
class ItemEvaluation:
    item: QAItem
    result: RAGResult
    retrieval_hit: bool
    reciprocal_rank: float
    keyword_coverage: float
    correct: bool


@dataclass(frozen=True)
class EvaluationReport:
    items: list[ItemEvaluation]
    model: str
    tokens_estimated: bool

    # --- retrieval ---
    @property
    def hit_rate(self) -> float:
        return _mean([1.0 if i.retrieval_hit else 0.0 for i in self.items])

    @property
    def mrr(self) -> float:
        return _mean([i.reciprocal_rank for i in self.items])

    # --- dogruluk ---
    @property
    def accuracy(self) -> float:
        return _mean([1.0 if i.correct else 0.0 for i in self.items])

    @property
    def mean_keyword_coverage(self) -> float:
        return _mean([i.keyword_coverage for i in self.items])

    # --- operasyonel ---
    @property
    def mean_latency_seconds(self) -> float:
        return _mean([i.result.total_seconds for i in self.items])

    @property
    def p95_latency_seconds(self) -> float:
        latencies = sorted(i.result.total_seconds for i in self.items)
        if not latencies:
            return 0.0
        index = max(0, int(round(0.95 * len(latencies))) - 1)
        return latencies[index]

    @property
    def mean_retrieval_ms(self) -> float:
        return _mean([i.result.retrieval_seconds * 1000 for i in self.items])

    @property
    def total_input_tokens(self) -> int:
        return sum(i.result.llm_response.input_tokens for i in self.items)

    @property
    def total_output_tokens(self) -> int:
        return sum(i.result.llm_response.output_tokens for i in self.items)

    @property
    def total_cost_usd(self) -> float:
        return sum(i.result.cost.total_usd for i in self.items)

    def cost_projection(self) -> list[CostBreakdown]:
        """Ayni token hacmiyle diger modellerin maliyet projeksiyonu."""
        return cross_model_projection(self.total_input_tokens, self.total_output_tokens)


def _mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def _normalize(text: str) -> str:
    """Buyuk/kucuk harf ve aksan farklarini esitler (I/ı, İ/i tuzaklari dahil)."""
    text = text.replace("İ", "i").replace("I", "ı").lower()
    return unicodedata.normalize("NFC", text)


def load_dataset(path: Path) -> list[QAItem]:
    if not path.exists():
        raise EvaluationError(f"Degerlendirme veri seti bulunamadi: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Veri seti JSON olarak ayristirilamadi: {exc}") from exc

    items: list[QAItem] = []
    for entry in raw:
        try:
            items.append(QAItem(
                item_id=entry["id"],
                question=entry["question"],
                expected_source=entry["expected_source"],
                expected_keywords=list(entry["expected_keywords"]),
            ))
        except (KeyError, TypeError) as exc:
            raise EvaluationError(f"Veri seti kaydi eksik alan iceriyor: {entry}") from exc
    if not items:
        raise EvaluationError("Veri seti bos")
    return items


def evaluate_item(pipeline: RAGPipeline, item: QAItem, keyword_threshold: float) -> ItemEvaluation:
    result = pipeline.ask(item.question)

    sources = result.sources
    retrieval_hit = item.expected_source in sources
    reciprocal_rank = 0.0
    if retrieval_hit:
        reciprocal_rank = 1.0 / (sources.index(item.expected_source) + 1)

    answer_normalized = _normalize(result.answer)
    matched = [kw for kw in item.expected_keywords if _normalize(kw) in answer_normalized]
    coverage = len(matched) / len(item.expected_keywords) if item.expected_keywords else 0.0

    return ItemEvaluation(
        item=item,
        result=result,
        retrieval_hit=retrieval_hit,
        reciprocal_rank=reciprocal_rank,
        keyword_coverage=coverage,
        correct=coverage >= keyword_threshold,
    )


def run_evaluation(
    pipeline: RAGPipeline, dataset: list[QAItem], keyword_threshold: float = 0.5
) -> EvaluationReport:
    evaluations: list[ItemEvaluation] = []
    for item in dataset:
        try:
            evaluation = evaluate_item(pipeline, item, keyword_threshold)
        except Exception:
            logger.exception("Degerlendirme kalemi basarisiz: %s", item.item_id)
            raise
        logger.info(
            "[%s] hit=%s rr=%.2f coverage=%.0f%% dogru=%s",
            item.item_id, evaluation.retrieval_hit, evaluation.reciprocal_rank,
            evaluation.keyword_coverage * 100, evaluation.correct,
        )
        evaluations.append(evaluation)

    tokens_estimated = any(
        e.result.llm_response.tokens_estimated for e in evaluations
    )
    return EvaluationReport(
        items=evaluations,
        model=pipeline.llm.model,
        tokens_estimated=tokens_estimated,
    )
