import pytest

from rag_poc.config import load_config
from rag_poc.exceptions import ConfigError


def _write_config(tmp_path, body: str):
    path = tmp_path / "config.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_default_values(tmp_path):
    config = load_config(_write_config(tmp_path, "corpus_dir: data/corpus\n"))
    assert config.llm.provider == "anthropic"
    assert config.llm.model == "claude-opus-4-8"
    assert config.retrieval.top_k == 3


def test_missing_file_raises():
    with pytest.raises(ConfigError, match="bulunamadi"):
        load_config("yok/boyle/bir/dosya.yaml")


def test_invalid_provider_rejected(tmp_path):
    with pytest.raises(ConfigError, match="provider"):
        load_config(_write_config(tmp_path, "llm:\n  provider: openai\n"))


def test_invalid_top_k_rejected(tmp_path):
    with pytest.raises(ConfigError, match="top_k"):
        load_config(_write_config(tmp_path, "retrieval:\n  top_k: 0\n"))


def test_broken_yaml_raises(tmp_path):
    with pytest.raises(ConfigError, match="YAML"):
        load_config(_write_config(tmp_path, "llm: [gecersiz\n"))


def test_env_override(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_POC_LLM_PROVIDER", "mock")
    monkeypatch.setenv("RAG_POC_LLM_MODEL", "claude-haiku-4-5")
    config = load_config(_write_config(tmp_path, "llm:\n  provider: anthropic\n"))
    assert config.llm.provider == "mock"
    assert config.llm.model == "claude-haiku-4-5"


def test_threshold_bounds(tmp_path):
    with pytest.raises(ConfigError, match="keyword_threshold"):
        load_config(_write_config(tmp_path, "evaluation:\n  keyword_threshold: 1.5\n"))
