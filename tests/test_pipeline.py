from rag_poc.llm.base import LLMResponse
from rag_poc.llm.mock_client import MockLLMClient
from rag_poc.pipeline import RAGPipeline
from rag_poc.retrieval import BM25Index


class StubLLM:
    """Verilen promptlari kaydeden sabit cevapli istemci."""

    def __init__(self):
        self.calls = []

    @property
    def model(self):
        return "stub"

    def generate(self, system, user):
        self.calls.append((system, user))
        return LLMResponse(text="sabit cevap", model="stub",
                           input_tokens=100, output_tokens=10)


def test_pipeline_injects_context(sample_chunks, retrieval_config):
    stub = StubLLM()
    pipeline = RAGPipeline(index=BM25Index(sample_chunks, retrieval_config),
                           llm=stub, top_k=2)
    result = pipeline.ask("prompt caching maliyeti dusurur mu?")

    assert result.answer == "sabit cevap"
    system, user = stub.calls[0]
    assert "baglam" in system.lower()
    assert "c.md:0" in user                 # ilgili chunk prompt'a girmis
    assert "Soru: prompt caching" in user


def test_pipeline_measures_latency_and_cost(sample_chunks, retrieval_config):
    pipeline = RAGPipeline(index=BM25Index(sample_chunks, retrieval_config),
                           llm=StubLLM(), top_k=2)
    result = pipeline.ask("embedding kosinus benzerligi")
    assert result.retrieval_seconds >= 0
    assert result.generation_seconds >= 0
    assert result.cost.input_tokens == 100
    assert result.cost.total_usd == 0.0     # bilinmeyen model -> 0 fiyat


def test_mock_client_extracts_from_context(sample_chunks, retrieval_config):
    pipeline = RAGPipeline(index=BM25Index(sample_chunks, retrieval_config),
                           llm=MockLLMClient(), top_k=2)
    result = pipeline.ask("Prompt caching girdi maliyetini dusurur mu?")
    assert "prompt caching" in result.answer.lower()
    assert result.llm_response.tokens_estimated


def test_mock_client_handles_no_match():
    client = MockLLMClient()
    response = client.generate("sistem", "Soru: tamamen alakasiz bir konu")
    assert "bulamadim" in response.text
