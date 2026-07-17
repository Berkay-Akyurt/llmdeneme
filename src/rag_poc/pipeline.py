"""RAG orkestrasyon katmani: retrieval -> prompt insasi -> uretim -> olcum.

Pipeline, LLMClient protokolune ve BM25Index'e bagimlidir; her ikisi de
kurulumda enjekte edilir. Boylece testte mock LLM + kucuk korpusla, uretimde
Anthropic + gercek korpusla ayni kod calisir.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .costs import CostBreakdown, estimate_cost
from .llm.base import LLMClient, LLMResponse
from .retrieval import BM25Index, RetrievedChunk

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "Sen AI Engineering ders notlari uzerinde calisan bir soru-cevap asistanisin. "
    "SADECE sana verilen baglam parcalarindaki bilgiyi kullanarak Turkce cevap ver. "
    "Baglamda cevap yoksa bunu acikca soyle; tahmin etme, uydurma. "
    "Cevabin sonunda kullandigin kaynaklari [kaynak: dosya_adi] biciminde belirt."
)

_PROMPT_TEMPLATE = """Baglam parcalari:

{context}

---

Soru: {question}"""


@dataclass(frozen=True)
class RAGResult:
    """Tek bir sorgunun cevabi ve tum gozlemlenebilirlik verisi."""

    question: str
    answer: str
    retrieved: list[RetrievedChunk]
    llm_response: LLMResponse
    retrieval_seconds: float
    generation_seconds: float
    cost: CostBreakdown

    @property
    def total_seconds(self) -> float:
        return self.retrieval_seconds + self.generation_seconds

    @property
    def sources(self) -> list[str]:
        return [r.chunk.source for r in self.retrieved]


@dataclass
class RAGPipeline:
    index: BM25Index
    llm: LLMClient
    top_k: int = 3
    _system_prompt: str = field(default=SYSTEM_PROMPT, repr=False)

    def ask(self, question: str) -> RAGResult:
        """Soruyu cevaplar; retrieval ve uretim surelerini ayri ayri olcer."""
        retrieval_start = time.perf_counter()
        retrieved = self.index.search(question, top_k=self.top_k)
        retrieval_seconds = time.perf_counter() - retrieval_start
        logger.debug(
            "Retrieval %.1f ms, %d chunk: %s",
            retrieval_seconds * 1000, len(retrieved),
            [r.chunk.chunk_id for r in retrieved],
        )

        context = "\n\n".join(
            f"[{r.chunk.chunk_id}]\n{r.chunk.text}" for r in retrieved
        ) or "(baglam bulunamadi)"
        user_prompt = _PROMPT_TEMPLATE.format(context=context, question=question)

        generation_start = time.perf_counter()
        llm_response = self.llm.generate(self._system_prompt, user_prompt)
        generation_seconds = time.perf_counter() - generation_start

        cost = estimate_cost(
            llm_response.model, llm_response.input_tokens, llm_response.output_tokens
        )
        logger.info(
            "Soru cevaplandi: retrieval=%.0fms uretim=%.0fms girdi=%d cikti=%d token maliyet=$%.5f",
            retrieval_seconds * 1000, generation_seconds * 1000,
            llm_response.input_tokens, llm_response.output_tokens, cost.total_usd,
        )
        return RAGResult(
            question=question,
            answer=llm_response.text,
            retrieved=retrieved,
            llm_response=llm_response,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            cost=cost,
        )
