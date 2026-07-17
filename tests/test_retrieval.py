import pytest

from rag_poc.exceptions import RetrievalError
from rag_poc.retrieval import BM25Index, tokenize


def test_tokenize_turkish_lowercase():
    assert tokenize("BM25 Leksik ÇĞİÖŞÜ arama!") == ["bm25", "leksik", "çğiöşü", "arama"]


def test_search_ranks_relevant_chunk_first(sample_chunks, retrieval_config):
    index = BM25Index(sample_chunks, retrieval_config)
    results = index.search("leksik arama BM25")
    assert results[0].chunk.source == "a.md"
    assert results[0].score > 0


def test_search_respects_top_k(sample_chunks, retrieval_config):
    index = BM25Index(sample_chunks, retrieval_config)
    results = index.search("arama benzerligi maliyet", top_k=1)
    assert len(results) == 1


def test_unknown_terms_return_empty(sample_chunks, retrieval_config):
    index = BM25Index(sample_chunks, retrieval_config)
    assert index.search("xylophone zeppelin") == []


def test_empty_query_raises(sample_chunks, retrieval_config):
    index = BM25Index(sample_chunks, retrieval_config)
    with pytest.raises(RetrievalError, match="terim"):
        index.search("!!! ???")


def test_empty_corpus_raises(retrieval_config):
    with pytest.raises(RetrievalError, match="Bos"):
        BM25Index([], retrieval_config)
