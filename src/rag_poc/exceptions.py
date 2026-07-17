"""Uygulamaya ozel hata hiyerarsisi.

Tum hatalar RagPocError'dan turer; cagiran kod tek bir `except RagPocError`
ile uygulama hatalarini altyapi hatalarindan (KeyboardInterrupt, MemoryError vb.)
ayirabilir.
"""


class RagPocError(Exception):
    """Projedeki tum ozel hatalarin taban sinifi."""


class ConfigError(RagPocError):
    """Konfigurasyon dosyasi eksik, bozuk veya gecersiz deger iceriyor."""


class IngestionError(RagPocError):
    """Korpus okunamadi veya bos."""


class RetrievalError(RagPocError):
    """Indeks kurulamadi veya sorgu islenemedi."""


class LLMError(RagPocError):
    """LLM saglayicisindan donen hata (kimlik, kota, ag, gecersiz istek)."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class EvaluationError(RagPocError):
    """Degerlendirme veri seti bozuk veya kosum basarisiz."""
