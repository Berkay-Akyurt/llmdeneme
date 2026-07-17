"""Sifirdan BM25 (Okapi) leksik retrieval.

Harici embedding servisi gerektirmez: indeks tamamen yerelde kurulur,
deterministiktir ve birim testle dogrulanabilir. Skorlama klasik BM25:

    score(q, d) = sum_t IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*|d|/avgdl))
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from dataclasses import dataclass

from .config import RetrievalConfig
from .exceptions import RetrievalError
from .ingestion import Chunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-zçğıöşü0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    """Kucuk harfe indirip Turkce karakterleri koruyarak kelimelere boler.

    'İ'.lower() Python'da 'i' + birlesik nokta (U+0307) urettigi icin
    Turkce I/İ donusumu regex'ten once elle yapilir.
    """
    text = text.replace("İ", "i").replace("I", "ı")
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


class BM25Index:
    """Bellek ici BM25 indeksi. Kurulum O(korpus), sorgu O(sorgu terimleri)."""

    def __init__(self, chunks: list[Chunk], config: RetrievalConfig) -> None:
        if not chunks:
            raise RetrievalError("Bos chunk listesiyle indeks kurulamaz")
        self._chunks = chunks
        self._config = config
        self._doc_tokens = [tokenize(c.text) for c in chunks]
        self._doc_freqs = [Counter(tokens) for tokens in self._doc_tokens]
        self._doc_lengths = [len(tokens) for tokens in self._doc_tokens]
        self._avg_doc_length = sum(self._doc_lengths) / len(self._doc_lengths)

        # Terim -> kac dokumanda gectigi (IDF icin)
        document_frequency: Counter[str] = Counter()
        for freqs in self._doc_freqs:
            document_frequency.update(freqs.keys())
        total_docs = len(chunks)
        self._idf = {
            term: math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in document_frequency.items()
        }
        logger.info(
            "BM25 indeksi kuruldu: %d chunk, %d benzersiz terim, ort. uzunluk %.1f token",
            total_docs, len(self._idf), self._avg_doc_length,
        )

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Sorguya gore en yuksek skorlu top_k chunk'i dondurur."""
        top_k = top_k or self._config.top_k
        query_terms = tokenize(query)
        if not query_terms:
            raise RetrievalError(f"Sorgudan hicbir terim cikartilamadi: {query!r}")

        k1, b = self._config.k1, self._config.b
        scores = [0.0] * len(self._chunks)
        for term in query_terms:
            idf = self._idf.get(term)
            if idf is None:
                continue  # korpus disi terim skora katki yapmaz
            for doc_index, freqs in enumerate(self._doc_freqs):
                tf = freqs.get(term)
                if not tf:
                    continue
                norm = 1 - b + b * self._doc_lengths[doc_index] / self._avg_doc_length
                scores[doc_index] += idf * tf * (k1 + 1) / (tf + k1 * norm)

        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [
            RetrievedChunk(chunk=self._chunks[i], score=scores[i])
            for i in ranked[:top_k]
            if scores[i] > 0.0
        ]
