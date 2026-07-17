import json

import pytest

from rag_poc.evaluation import load_dataset, run_evaluation
from rag_poc.exceptions import EvaluationError
from rag_poc.ingestion import load_corpus
from rag_poc.llm.mock_client import MockLLMClient
from rag_poc.pipeline import RAGPipeline
from rag_poc.retrieval import BM25Index


def test_load_dataset_missing_file(tmp_path):
    with pytest.raises(EvaluationError, match="bulunamadi"):
        load_dataset(tmp_path / "yok.json")


def test_load_dataset_invalid_json(tmp_path):
    path = tmp_path / "bozuk.json"
    path.write_text("{gecersiz", encoding="utf-8")
    with pytest.raises(EvaluationError, match="ayristirilamadi"):
        load_dataset(path)


def test_load_dataset_missing_field(tmp_path):
    path = tmp_path / "eksik.json"
    path.write_text(json.dumps([{"id": "x", "question": "soru?"}]), encoding="utf-8")
    with pytest.raises(EvaluationError, match="eksik alan"):
        load_dataset(path)


def test_full_evaluation_with_mock(project_config):
    """Uctan uca: gercek korpus + gercek golden set + mock LLM.

    Mock cikarimsal oldugu icin mutlak kalite dusuk olabilir; burada
    harness'in dogru calistigini ve retrieval'in isabetli oldugunu test ediyoruz.
    """
    chunks = load_corpus(project_config.corpus_dir, project_config.chunking)
    index = BM25Index(chunks, project_config.retrieval)
    pipeline = RAGPipeline(index=index, llm=MockLLMClient(),
                           top_k=project_config.retrieval.top_k)
    dataset = load_dataset(project_config.eval_dataset)

    report = run_evaluation(pipeline, dataset,
                            project_config.evaluation.keyword_threshold)

    assert len(report.items) == len(dataset)
    assert report.hit_rate >= 0.8            # retrieval golden set'te isabetli olmali
    assert report.mrr > 0.5
    assert report.accuracy >= 0.7            # mock bile esigi cogunlukla gecmeli
    assert report.tokens_estimated is True
    assert report.total_input_tokens > 0
    assert report.total_cost_usd == 0.0      # mock model fiyat tablosunda yok

    projection = report.cost_projection()
    models = {c.model for c in projection}
    assert "claude-opus-4-8" in models and "claude-haiku-4-5" in models
    # Ayni token hacminde haiku, opus'tan ucuz olmali
    by_model = {c.model: c.total_usd for c in projection}
    assert by_model["claude-haiku-4-5"] < by_model["claude-opus-4-8"]
