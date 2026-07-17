#!/usr/bin/env python3
"""Tek soru sorma CLI'i.

Kullanim:
    python scripts/ask.py "RAG mimarisi halusinasyonu nasil azaltir?"
    python scripts/ask.py --provider mock "Golden set nedir?"
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag_poc.config import load_config
from rag_poc.exceptions import RagPocError
from rag_poc.ingestion import load_corpus
from rag_poc.llm import create_llm_client
from rag_poc.logging_setup import setup_logging
from rag_poc.pipeline import RAGPipeline
from rag_poc.retrieval import BM25Index


def main() -> int:
    parser = argparse.ArgumentParser(description="RAG PoC - soru sor")
    parser.add_argument("question", help="Sorulacak soru")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--provider", choices=["anthropic", "mock"],
                        help="Konfigurasyondaki saglayiciyi ez")
    parser.add_argument("--model", help="Konfigurasyondaki modeli ez")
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

        result = pipeline.ask(args.question)
    except RagPocError as exc:
        print(f"HATA: {exc}", file=sys.stderr)
        return 1

    print(f"\nSoru : {result.question}")
    print(f"Cevap: {result.answer}\n")
    print("Getirilen kaynaklar:")
    for retrieved in result.retrieved:
        print(f"  - {retrieved.chunk.chunk_id} (skor {retrieved.score:.2f})")
    estimated = " (yaklasik)" if result.llm_response.tokens_estimated else ""
    print(
        f"\nOlcumler: retrieval {result.retrieval_seconds*1000:.0f} ms | "
        f"uretim {result.generation_seconds*1000:.0f} ms | "
        f"girdi {result.llm_response.input_tokens} / "
        f"cikti {result.llm_response.output_tokens} token{estimated} | "
        f"maliyet ${result.cost.total_usd:.5f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
