"""Konfigurasyon yonetimi.

YAML dosyasindan tipli dataclass'lara yukler, ortam degiskenleriyle ezmeye
izin verir (RAG_POC_LLM_MODEL, RAG_POC_LLM_PROVIDER, RAG_POC_RETRIEVAL_TOP_K)
ve yukleme aninda dogrular. Gecersiz konfigurasyonda ConfigError firlatir —
hata calisma zamaninin ortasinda degil, uygulama acilirken yakalanir.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .exceptions import ConfigError


@dataclass(frozen=True)
class ChunkingConfig:
    max_chars: int = 1200
    min_chars: int = 200


@dataclass(frozen=True)
class RetrievalConfig:
    top_k: int = 3
    k1: float = 1.5
    b: float = 0.75


@dataclass(frozen=True)
class LLMConfig:
    provider: str = "anthropic"
    model: str = "claude-opus-4-8"
    max_tokens: int = 1024
    timeout_seconds: float = 120.0


@dataclass(frozen=True)
class EvaluationConfig:
    keyword_threshold: float = 0.5


@dataclass(frozen=True)
class LoggingConfig:
    level: str = "INFO"


@dataclass(frozen=True)
class AppConfig:
    corpus_dir: Path = Path("data/corpus")
    eval_dataset: Path = Path("data/eval/golden_qa.json")
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)


_ENV_PREFIX = "RAG_POC_"
_VALID_PROVIDERS = {"anthropic", "mock"}


def _env_override(data: dict) -> dict:
    """RAG_POC_<BOLUM>_<ALAN> ortam degiskenlerini config sozlugune isler."""
    for key, value in os.environ.items():
        if not key.startswith(_ENV_PREFIX):
            continue
        parts = key[len(_ENV_PREFIX):].lower().split("_", 1)
        if len(parts) != 2:
            continue
        section, field_name = parts
        if section in data and isinstance(data[section], dict):
            data[section][field_name] = value
    return data


def _coerce(value, target_type):
    if isinstance(value, target_type):
        return value
    try:
        return target_type(value)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Deger '{value}' {target_type.__name__} tipine cevrilemedi") from exc


def load_config(path: str | Path = "configs/default.yaml") -> AppConfig:
    """YAML + ortam degiskenlerinden dogrulanmis AppConfig uretir."""
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Konfigurasyon dosyasi bulunamadi: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML ayristirilamiyor ({config_path}): {exc}") from exc

    if not isinstance(raw, dict):
        raise ConfigError(f"Konfigurasyon bir sozluk olmali, {type(raw).__name__} bulundu")

    raw.setdefault("chunking", {})
    raw.setdefault("retrieval", {})
    raw.setdefault("llm", {})
    raw.setdefault("evaluation", {})
    raw.setdefault("logging", {})
    raw = _env_override(raw)

    llm_raw = raw["llm"]
    config = AppConfig(
        corpus_dir=Path(raw.get("corpus_dir", "data/corpus")),
        eval_dataset=Path(raw.get("eval_dataset", "data/eval/golden_qa.json")),
        chunking=ChunkingConfig(
            max_chars=_coerce(raw["chunking"].get("max_chars", 1200), int),
            min_chars=_coerce(raw["chunking"].get("min_chars", 200), int),
        ),
        retrieval=RetrievalConfig(
            top_k=_coerce(raw["retrieval"].get("top_k", 3), int),
            k1=_coerce(raw["retrieval"].get("k1", 1.5), float),
            b=_coerce(raw["retrieval"].get("b", 0.75), float),
        ),
        llm=LLMConfig(
            provider=str(llm_raw.get("provider", "anthropic")).lower(),
            model=str(llm_raw.get("model", "claude-opus-4-8")),
            max_tokens=_coerce(llm_raw.get("max_tokens", 1024), int),
            timeout_seconds=_coerce(llm_raw.get("timeout_seconds", 120), float),
        ),
        evaluation=EvaluationConfig(
            keyword_threshold=_coerce(raw["evaluation"].get("keyword_threshold", 0.5), float),
        ),
        logging=LoggingConfig(level=str(raw["logging"].get("level", "INFO"))),
    )
    _validate(config)
    return config


def _validate(config: AppConfig) -> None:
    if config.llm.provider not in _VALID_PROVIDERS:
        raise ConfigError(
            f"Gecersiz llm.provider '{config.llm.provider}'; "
            f"gecerli degerler: {sorted(_VALID_PROVIDERS)}"
        )
    if config.retrieval.top_k < 1:
        raise ConfigError("retrieval.top_k en az 1 olmali")
    if config.chunking.max_chars <= config.chunking.min_chars:
        raise ConfigError("chunking.max_chars, chunking.min_chars'tan buyuk olmali")
    if not 0.0 <= config.evaluation.keyword_threshold <= 1.0:
        raise ConfigError("evaluation.keyword_threshold 0-1 araliginda olmali")
    if config.llm.max_tokens < 1:
        raise ConfigError("llm.max_tokens pozitif olmali")
