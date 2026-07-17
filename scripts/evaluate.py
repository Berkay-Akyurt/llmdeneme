#!/usr/bin/env python3
"""Degerlendirme kosucusu: golden set uzerinden tum metrikleri olcer.

Kullanim:
    python scripts/evaluate.py --provider mock
    python scripts/evaluate.py                      # config'teki saglayici (anthropic)
    python scripts/evaluate.py --output results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_poc.config import load_config
from rag_poc.evaluation import EvaluationReport, load_dataset, run_evaluation
from rag_poc.exceptions import RagPocError
from rag_poc.ingestion import load_corpus
from rag_poc.llm import create_llm_client
from rag_poc.logging_setup import setup_logging
from rag_poc.pipeline import RAGPipeline
from rag_poc.retrieval import BM25Index


def _print_report(report: EvaluationReport) -> None:
    note = " (token sayimlari yaklasik - mock)" if report.tokens_estimated else ""
    print("\n================ DEGERLENDIRME RAPORU ================")
    print(f"Model                 : {report.model}{note}")
    print(f"Soru sayisi           : {len(report.items)}")
    print("--- Retrieval ---")
    print(f"Hit rate @k           : {report.hit_rate:.0%}")
    print(f"MRR                   : {report.mrr:.3f}")
    print("--- Cevap dogrulugu ---")
    print(f"Dogruluk (esik ustu)  : {report.accuracy:.0%}")
    print(f"Ort. keyword kapsami  : {report.mean_keyword_coverage:.0%}")
    print("--- Operasyonel ---")
    print(f"Ort. gecikme          : {report.mean_latency_seconds*1000:.0f} ms")
    print(f"p95 gecikme           : {report.p95_latency_seconds*1000:.0f} ms")
    print(f"Ort. retrieval suresi : {report.mean_retrieval_ms:.1f} ms")
    print(f"Toplam girdi tokeni   : {report.total_input_tokens}")
    print(f"Toplam cikti tokeni   : {report.total_output_tokens}")
    print(f"Toplam maliyet        : ${report.total_cost_usd:.5f}")
    print("--- Ayni is yuku icin model bazli maliyet projeksiyonu ---")
    for cost in report.cost_projection():
        print(f"  {cost.model:<18} ${cost.total_usd:.5f}")
    print("--- Kalem detayi ---")
    for item in report.items:
        status = "DOGRU " if item.correct else "YANLIS"
        hit = "hit" if item.retrieval_hit else "MISS"
        print(f"  [{item.item.item_id}] {status} {hit} rr={item.reciprocal_rank:.2f} "
              f"coverage={item.keyword_coverage:.0%} "
              f"latency={item.result.total_seconds*1000:.0f}ms")


def _report_to_dict(report: EvaluationReport) -> dict:
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": report.model,
        "tokens_estimated": report.tokens_estimated,
        "num_items": len(report.items),
        "retrieval": {"hit_rate": report.hit_rate, "mrr": report.mrr},
        "accuracy": {
            "accuracy": report.accuracy,
            "mean_keyword_coverage": report.mean_keyword_coverage,
        },
        "latency": {
            "mean_seconds": report.mean_latency_seconds,
            "p95_seconds": report.p95_latency_seconds,
            "mean_retrieval_ms": report.mean_retrieval_ms,
        },
        "tokens": {
            "input": report.total_input_tokens,
            "output": report.total_output_tokens,
        },
        "cost_usd": report.total_cost_usd,
        "cost_projection": [
            {"model": c.model, "total_usd": c.total_usd} for c in report.cost_projection()
        ],
        "items": [
            {
                "id": item.item.item_id,
                "correct": item.correct,
                "retrieval_hit": item.retrieval_hit,
                "reciprocal_rank": item.reciprocal_rank,
                "keyword_coverage": item.keyword_coverage,
                "latency_seconds": item.result.total_seconds,
                "input_tokens": item.result.llm_response.input_tokens,
                "output_tokens": item.result.llm_response.output_tokens,
                "answer": item.result.answer,
            }
            for item in report.items
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG PoC degerlendirme")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--provider", choices=["anthropic", "mock"])
    parser.add_argument("--model", help="Konfigurasyondaki modeli ez")
    parser.add_argument("--output", help="JSON sonuc dosyasi yolu")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        setup_logging(config.logging.level)
        llm_config = config.llm
        if args.provider:
            llm_config = replace(llm_config, provider=args.provider)
        if args.model:
            llm_config = replace(llm_config, model=args.model)

        chunks = load_corpus(config.corpus_dir, config.chunking)
        index = BM25Index(chunks, config.retrieval)
        llm = create_llm_client(llm_config)
        pipeline = RAGPipeline(index=index, llm=llm, top_k=config.retrieval.top_k)
        dataset = load_dataset(config.eval_dataset)

        report = run_evaluation(pipeline, dataset, config.evaluation.keyword_threshold)
    except RagPocError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1

    _print_report(report)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(_report_to_dict(report), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nSonuclar yazildi: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
