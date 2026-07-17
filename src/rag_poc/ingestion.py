"""Korpus yukleme ve chunk'lama.

Markdown dosyalarini okur, basliklara/paragraflara gore boler, cok kisa
paragraflari komsulariyla birlestirir ve max_chars sinirini asan paragraflari
cumle sinirlarindan boler. Her chunk kaynak dosyasini ve sirasini tasir ki
degerlendirmede "dogru dokuman getirildi mi" olculebilsin.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .config import ChunkingConfig
from .exceptions import IngestionError

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    """Indekslenebilir en kucuk metin birimi."""

    chunk_id: str      # "<dosya>:<sira>"
    source: str        # kaynak dosya adi, orn. "01_rag.md"
    text: str


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """max_chars'i asan paragrafi cumle sinirlarindan parcalara boler."""
    sentences = _SENTENCE_SPLIT.split(paragraph)
    parts: list[str] = []
    current = ""
    for sentence in sentences:
        candidate = f"{current} {sentence}".strip()
        if len(candidate) > max_chars and current:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts


def chunk_text(text: str, config: ChunkingConfig) -> list[str]:
    """Bir dokumani paragraf temelli chunk'lara boler."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    merged: list[str] = []
    buffer = ""
    for paragraph in paragraphs:
        buffer = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(buffer) >= config.min_chars:
            merged.append(buffer)
            buffer = ""
    if buffer:
        # Artakalan kisa kuyruk: son chunk'a ekle ya da tek basina birak
        if merged and len(merged[-1]) + len(buffer) <= config.max_chars:
            merged[-1] = f"{merged[-1]}\n\n{buffer}"
        else:
            merged.append(buffer)

    chunks: list[str] = []
    for block in merged:
        if len(block) <= config.max_chars:
            chunks.append(block)
        else:
            chunks.extend(_split_long_paragraph(block, config.max_chars))
    return chunks


def load_corpus(corpus_dir: Path, config: ChunkingConfig) -> list[Chunk]:
    """Dizindeki tum .md/.txt dosyalarini okuyup chunk listesi dondurur."""
    if not corpus_dir.is_dir():
        raise IngestionError(f"Korpus dizini bulunamadi: {corpus_dir}")

    files = sorted(
        p for p in corpus_dir.iterdir() if p.suffix.lower() in {".md", ".txt"}
    )
    if not files:
        raise IngestionError(f"Korpus dizininde .md/.txt dosyasi yok: {corpus_dir}")

    chunks: list[Chunk] = []
    for file_path in files:
        try:
            text = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise IngestionError(f"Dosya okunamadi: {file_path}") from exc
        for index, piece in enumerate(chunk_text(text, config)):
            chunks.append(
                Chunk(chunk_id=f"{file_path.name}:{index}", source=file_path.name, text=piece)
            )

    logger.info("Korpus yuklendi: %d dosya, %d chunk", len(files), len(chunks))
    return chunks
