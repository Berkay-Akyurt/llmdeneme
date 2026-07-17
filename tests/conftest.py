from pathlib import Path

import pytest

from rag_poc.config import AppConfig, ChunkingConfig, RetrievalConfig
from rag_poc.ingestion import Chunk

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def chunking_config() -> ChunkingConfig:
    return ChunkingConfig(max_chars=300, min_chars=50)


@pytest.fixture
def retrieval_config() -> RetrievalConfig:
    return RetrievalConfig(top_k=2)


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    return [
        Chunk("a.md:0", "a.md", "BM25 leksik arama kelime eslesmesine dayanir ve hizlidir."),
        Chunk("b.md:0", "b.md", "Embedding vektorleri kosinus benzerligi ile karsilastirilir."),
        Chunk("c.md:0", "c.md", "Prompt caching girdi maliyetini dusurur ve gecikmeyi azaltir."),
    ]


@pytest.fixture
def project_config() -> AppConfig:
    """Gercek korpusla calisan konfigurasyon (yollari repo kokune sabitler)."""
    return AppConfig(
        corpus_dir=PROJECT_ROOT / "data" / "corpus",
        eval_dataset=PROJECT_ROOT / "data" / "eval" / "golden_qa.json",
    )
