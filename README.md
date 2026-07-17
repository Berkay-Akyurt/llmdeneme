# RAG PoC — AI Engineering Proof of Concept

[aiengineeringfromscratch.com](https://aiengineeringfromscratch.com/) müfredatındaki
**RAG (Retrieval-Augmented Generation)** konusunu temel alan, uçtan uca çalışan bir
soru-cevap PoC'si:

- **Veri kaynağı:** `data/corpus/` altındaki AI Engineering ders notları (markdown)
- **Retrieval:** sıfırdan yazılmış BM25 (Okapi) indeksi — harici servis gerektirmez
- **Harici servis:** Anthropic Claude API (`claude-opus-4-8` varsayılan)
- **Değerlendirme:** golden QA seti üzerinde hit rate, MRR, keyword coverage,
  gecikme, token ve maliyet ölçümü

Detaylı performans analizi, tasarım kararları ve production yol haritası için:
**[reports/RAPOR.md](reports/RAPOR.md)**

## Kurulum

```bash
pip install -e ".[dev]"        # veya: pip install anthropic pyyaml pytest
```

## Kullanım

```bash
# API anahtarıyla (gerçek model)
export ANTHROPIC_API_KEY=sk-ant-...
python scripts/ask.py "RAG mimarisi halusinasyonu nasil azaltir?"

# Anahtarsız / offline (deterministik mock LLM)
python scripts/ask.py --provider mock "Golden set nedir?"

# Değerlendirme koşumu (tüm metrikler + JSON çıktı)
python scripts/evaluate.py --provider mock --output reports/eval_mock.json
python scripts/evaluate.py --model claude-haiku-4-5   # model değiştirerek A/B

# Testler
python -m pytest
```

## Konfigürasyon

`configs/default.yaml` — chunk boyutu, top_k, BM25 parametreleri, sağlayıcı/model,
değerlendirme eşiği. Her alan `RAG_POC_<BOLUM>_<ALAN>` ortam değişkeniyle ezilebilir
(örn. `RAG_POC_LLM_MODEL=claude-haiku-4-5`).

## Proje yapısı

```
configs/            YAML konfigürasyon
data/corpus/        Bilgi kaynağı (6 markdown dokümanı)
data/eval/          Golden QA seti (13 soru)
src/rag_poc/
  config.py         Tipli config + doğrulama + env override
  ingestion.py      Korpus yükleme ve chunk'lama
  retrieval.py      Sıfırdan BM25 indeksi
  llm/              LLMClient protokolü, Anthropic istemcisi, offline mock
  pipeline.py       RAG orkestrasyonu + gecikme/token/maliyet ölçümü
  evaluation.py     Değerlendirme harness'ı (hit rate, MRR, coverage, maliyet)
  costs.py          Model bazlı fiyatlandırma ve çapraz projeksiyon
scripts/            ask.py (tek soru), evaluate.py (benchmark)
tests/              27 birim/entegrasyon testi (ağ ve anahtar gerektirmez)
reports/            RAPOR.md + değerlendirme çıktıları
```
