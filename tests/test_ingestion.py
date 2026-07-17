import pytest

from rag_poc.config import ChunkingConfig
from rag_poc.exceptions import IngestionError
from rag_poc.ingestion import chunk_text, load_corpus


def test_chunk_respects_max_chars(chunking_config):
    text = " ".join(f"Cumle numarasi {i} burada bitiyor." for i in range(60))
    chunks = chunk_text(text, chunking_config)
    assert len(chunks) > 1
    assert all(len(c) <= chunking_config.max_chars for c in chunks)


def test_short_paragraphs_merged(chunking_config):
    text = "Kisa bir satir.\n\nBir kisa satir daha.\n\nUcuncu kisa satir burada."
    chunks = chunk_text(text, chunking_config)
    # 3 kisa paragraf min_chars altinda kaldigi icin birlesmeli
    assert len(chunks) < 3


def test_empty_text_produces_no_chunks(chunking_config):
    assert chunk_text("   \n\n  ", chunking_config) == []


def test_load_corpus_missing_dir(tmp_path, chunking_config):
    with pytest.raises(IngestionError, match="bulunamadi"):
        load_corpus(tmp_path / "yok", chunking_config)


def test_load_corpus_empty_dir(tmp_path, chunking_config):
    with pytest.raises(IngestionError, match="dosyasi yok"):
        load_corpus(tmp_path, chunking_config)


def test_load_corpus_assigns_ids(tmp_path, chunking_config):
    (tmp_path / "doc.md").write_text(
        "Bu birinci paragraf ve yeterince uzun bir metin icermektedir burada.",
        encoding="utf-8",
    )
    chunks = load_corpus(tmp_path, chunking_config)
    assert chunks[0].chunk_id == "doc.md:0"
    assert chunks[0].source == "doc.md"
