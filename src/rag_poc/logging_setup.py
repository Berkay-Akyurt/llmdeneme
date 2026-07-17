"""Merkezi loglama kurulumu.

Konsola insan-okunur format, istege bagli dosyaya da yazar. Modul bazli
logger'lar `logging.getLogger(__name__)` ile alinir; kurulum yalnizca
uygulama giris noktalarinda (scripts/) bir kez cagrilir.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s - %(message)s"


def setup_logging(level: str = "INFO", log_file: str | None = None) -> None:
    """Root logger'i yapilandirir. Tekrarli cagrilarda handler'lari yenler."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Onceki handler'lari temizle (testlerde/tekrarli cagrilarda cift log olmasin)
    for handler in list(root.handlers):
        root.removeHandler(handler)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(_FORMAT))
    root.addHandler(console)

    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(logging.Formatter(_FORMAT))
        root.addHandler(file_handler)

    # SDK'nin http debug loglarini kis
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("anthropic").setLevel(logging.WARNING)
