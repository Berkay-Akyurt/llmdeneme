# RAG PoC — Teknik Analiz Raporu

**Konu:** RAG (Retrieval-Augmented Generation) — [aiengineeringfromscratch.com](https://aiengineeringfromscratch.com/)
müfredatının çekirdek konularından biri seçilmiştir.
**Tarih:** 2026-07-17 · **Ortam:** Python 3.11, `anthropic` SDK 0.117

---

## 1. Sistem Özeti

Uygulama, AI Engineering ders notlarından oluşan bir markdown korpusu üzerinde
soru-cevap yapan bir RAG hattıdır. İstenen üç bileşenin karşılığı:

| Gereksinim | Karşılığı |
|---|---|
| Harici servis | Anthropic Claude API (`AnthropicClient`, resmi SDK, retry + prompt caching) |
| Veri kaynağı | `data/corpus/` — 6 markdown dokümanı → 23 chunk, BM25 ile indekslenir |
| Değerlendirme mekanizması | `evaluation.py` — 13 soruluk golden set; hit@k, MRR, keyword coverage, doğruluk, gecikme, token, maliyet |

Akış: `soru → BM25 retrieval (top-3 chunk) → prompt inşası → Claude → cevap + ölçümler`.
Her sorguda retrieval ve üretim süreleri ayrı ölçülür; token kullanımı ve USD
maliyeti `RAGResult` üzerinde taşınır ve loglanır.

## 2. Ölçüm Sonuçları

Bu ortamda API kimlik bilgisi bulunmadığından benchmark **deterministik mock LLM**
(extractive, baglamdan cümle seçen) ile koşulmuştur. Bu koşum retrieval kalitesini,
harness'in doğruluğunu ve token hacmini **gerçek** ölçer; üretim (generation)
gecikmesi ve gerçek model doğruluğu API anahtarıyla `python scripts/evaluate.py`
komutu tekrar koşularak ölçülmelidir. Ham çıktı: `reports/eval_mock.json`.

### 2.1 Retrieval ve doğruluk (13 soru, top_k=3)

| Metrik | Değer | Not |
|---|---|---|
| Hit rate @3 | **%100** | Beklenen doküman her soruda ilk 3'te |
| MRR | **1.000** | Beklenen doküman her soruda 1. sırada |
| Doğruluk (coverage ≥ 0.5) | **%100** | Mock'un cevapları beklenen anahtar ifadeleri içeriyor |
| Ort. keyword coverage | **%100** | |

Yorum: Korpus küçük (23 chunk) ve sorular doküman terminolojisiyle örtüştüğü için
BM25 tek başına mükemmel sonuç veriyor. Korpus büyüdükçe ve sorular parafraze
edildikçe leksik aramanın sınırına gelinir (bkz. §5 ve §7).

### 2.2 Gecikme (response time)

| Bileşen | Ölçüm | Not |
|---|---|---|
| BM25 indeks kurulumu | < 5 ms | Uygulama açılışında bir kez |
| Retrieval (sorgu başına) | **< 1 ms** | Bellek içi, 23 chunk |
| Üretim — mock | ~0 ms | Ağ yok |
| Üretim — gerçek model (beklenti) | Haiku 4.5: ~1-2 s · Sonnet 5: ~2-4 s · Opus 4.8: ~3-8 s | ~330 token girdi / ~90 token çıktı ölçeğinde; ölçüm değil projeksiyon |

Kritik gözlem: uçtan uca gecikmenin **>%99'u LLM çağrısında**. Retrieval'i optimize
etmenin bu ölçekte hiçbir getirisi yok; gecikme bütçesi model seçimi ve
`max_tokens` ile yönetilmelidir.

### 2.3 Token kullanımı ve maliyet

13 soruluk koşumun toplam hacmi: **4.306 girdi / 1.122 çıktı tokeni**
(soru başına ~331 girdi, ~86 çıktı; mock'ta karakter/4 tahmini — gerçek API
koşumunda `usage` alanından birebir okunur). Aynı iş yükünün resmi fiyatlarla
model bazlı projeksiyonu:

| Model | 13 soru | 1.000 soru | Girdi/Çıktı ($/1M tok) |
|---|---|---|---|
| claude-fable-5 | $0.0992 | ~$7.63 | 10 / 50 |
| claude-opus-4-8 (varsayılan) | $0.0496 | ~$3.81 | 5 / 25 |
| claude-sonnet-5 | $0.0298 | ~$2.29 | 3 / 15 |
| claude-haiku-4-5 | $0.0099 | ~$0.76 | 1 / 5 |

Girdi maliyetinin ana kalemi top-3 chunk'lık bağlam (~250-300 token/soru).
`top_k` 3→5 yapılırsa girdi maliyeti kabaca %60 artar; doğruluk kazancıyla
birlikte değerlendirilmelidir. Sabit sistem promptu `cache_control` ile
işaretlendiğinden ardışık isteklerde bu kısım ~0.1x fiyattan okunur.

## 3. Tasarım Kararları ve Gerekçeleri

1. **BM25'i sıfırdan yazmak (embedding yerine).** Anthropic embedding servisi
   sunmuyor; embedding için ikinci bir sağlayıcı bağımlılığı PoC'nin kurulum ve
   maliyet yüzeyini büyütürdü. BM25 deterministik, birim testle doğrulanabilir,
   bağımlılıksız ve bu korpus boyutunda yeterli (hit@3 %100). Ayrıca "from scratch"
   müfredat felsefesiyle uyumlu. Ödün: parafraz/eş anlamlı sorgularda zayıflık — §7'de
   hibrit aramayla giderilecek.

2. **`LLMClient` protokolü + fabrika.** Pipeline somut bir SDK'ya değil arayüze
   bağımlı. Bu tek kararın üç getirisi var: (a) testler ağsız/anahtarsız koşuyor,
   (b) model/sağlayıcı değişimi tek konfig satırı, (c) maliyet-kalite A/B deneyleri
   `--model` bayrağıyla yapılabiliyor.

3. **Deterministik mock, "sahte LLM"den fazlası.** Mock rastgele metin değil,
   bağlamdan soru terimleriyle örtüşen cümleleri seçen extractive bir cevaplayıcı.
   Böylece değerlendirme harness'ı offline'da bile anlamlı sinyal üretiyor
   (retrieval bozulursa mock'un coverage'ı da düşer — CI'da gerçek bir regresyon
   kapısı).

4. **Konfigürasyon: YAML + tipli dataclass + açılışta doğrulama.** Geçersiz değer
   (negatif top_k, bilinmeyen sağlayıcı, bozuk YAML) çalışmanın ortasında değil
   uygulama açılırken `ConfigError` ile patlar. Ortam değişkeni override'ı
   (`RAG_POC_LLM_MODEL=...`) konteyner/CI ortamları için dosya düzenlemeden
   davranış değiştirmeyi sağlar.

5. **Hata hiyerarşisi ve retry sınırı.** Tüm hatalar `RagPocError` altında;
   `LLMError.retryable` bayrağı 429/5xx/ağ hatalarını (yeniden denenebilir)
   401/404'ten (denenemez) ayırır. Ussel geri çekilme SDK'ya bırakıldı
   (`max_retries=3`) — SDK bunu zaten doğru yapıyor, uygulamada ikinci bir retry
   katmanı yazmak hem gereksiz hem çifte-retry riskiydi.

6. **Ölçüm, sonradan eklenen değil çekirdek çıktı.** `RAGResult` gecikme (retrieval
   ve üretim ayrı), token sayıları ve maliyeti taşır; her sorgu tek satır yapılandırılmış
   logla kayda geçer. "Önce gözlemlenebilirlik" yaklaşımı, §2'deki analizin ekstra
   enstrümantasyon olmadan üretilebilmesini sağladı.

7. **Keyword coverage'ı birincil doğruluk vekili seçmek.** LLM-as-judge daha
   isabetli ama her değerlendirme koşumuna maliyet ve kendi güvenilirlik sorusunu
   ekler. Coverage deterministik, ücretsiz ve CI'da koşulabilir; sınırları (eş
   anlamlıları kaçırır, keyword'leri içeren yanlış cümleyi ödüllendirebilir) bilinerek
   kullanılır. Production'da judge ile tamamlanır (§7).

## 4. Doğruluk Mekanizmasının Sınırları

- Coverage metriği **yüzeysel eşleşme** ölçer; cevabın bütünsel doğruluğunu değil.
  Mock'un %100'ü "harness çalışıyor + retrieval isabetli" demektir, "sistem üretimde
  %100 doğru" demek değildir.
- Golden set 13 soruyla küçük; istatistiksel güven için 50-100+ soruya, ayrıca
  "cevabı korpusta olmayan" negatif örneklere ihtiyaç var (halüsinasyon testi).
- Gerçek modelle koşumda coverage'ın mock'a göre bir miktar düşmesi normaldir
  (model parafraze eder); bu yüzden eşik 0.5'te tutuldu ve judge eklenmesi planlandı.

## 5. Model Değişiminin Etkisi

Model değişimi tek konfig satırı (`llm.model`) veya `--model` bayrağıdır; kod
değişikliği gerektirmez. Etki eksenleri:

| Eksen | Etki |
|---|---|
| **Maliyet** | Doğrusal ve öngörülebilir: Opus 4.8 → Sonnet 5 %40 ucuzlar, → Haiku 4.5 5x ucuzlar (§2.3 tablosu). Aynı token hacmiyle çapraz projeksiyon `costs.py` tarafından otomatik üretilir. |
| **Gecikme** | Haiku belirgin hızlı; interaktif kullanımda kullanıcı deneyimini domine eder. |
| **Doğruluk** | Bu görev (verilen bağlamdan cevap çıkarma) görece kolay; Haiku'nun bile yüksek performans göstermesi beklenir. Fark, bağlamın çelişkili/eksik olduğu sorularda ve talimat sadakatinde (kaynak gösterme, "bilmiyorum" diyebilme) açılır. Karar veri ile verilmeli: `evaluate.py --model X` her aday için aynı golden set'te koşulur. |
| **Davranış** | Model ailesi değişince prompt'un yeniden ayarlanması gerekebilir (ör. yeni nesil modeller talimatları daha harfiyen izler). Tokenizer farkı token sayımlarını ve `max_tokens` bütçesini kaydırabilir (ör. Sonnet 5 aynı metin için ~%30 fazla token üretir) — maliyet panoları model geçişinde yeniden baz alınmalı. |
| **Sağlayıcı değişimi** | `LLMClient` protokolü sayesinde yeni bir sağlayıcı ~60 satırlık bir adaptör + fabrikaya bir dal eklemektir; pipeline, değerlendirme ve testler değişmez. |

Önerilen strateji: varsayılan Opus 4.8 ile kalite tavanını belirle, ardından
golden set'te Sonnet 5 / Haiku 4.5'i koş; doğruluk düşüşü kabul edilebilirse
routing ile basit soruları ucuz modele yönlendir.

## 6. Test Edilebilirlik

27 test (`pytest`, ~0.1 s, ağ/anahtar gerektirmez): config doğrulama ve env
override, chunk'lama sınır durumları, BM25 sıralama/top-k/boş sorgu, pipeline'ın
prompt inşası ve ölçümleri (stub LLM ile), değerlendirme veri seti hataları ve
gerçek korpus + mock LLM ile uçtan uca koşum (hit rate ≥ 0.8 ve doğruluk ≥ 0.7
regresyon kapısı olarak assert edilir).

## 7. Production'a Taşıma Yol Haritası

**Doğruluk ve retrieval**
1. Hibrit arama: BM25 + embedding (Voyage vb.) skorlarının Reciprocal Rank Fusion
   ile birleşimi; parafraz sorgu zayıflığını kapatır.
2. LLM-as-judge katmanı: coverage'a ek olarak faithfulness/relevance rubriği ile
   puanlama; judge maliyeti için ucuz model + örnekleme.
3. Golden set'i 100+ soruya büyütme, negatif örnekler ve canlı trafikten geri
   beslenen veri seti; her PR'da eval koşan CI kalite kapısı.
4. Yapılandırılmış çıktı (`output_config.format`) ile cevap + kaynak listesini
   şemalı JSON olarak alma — kaynak gösterimi ayrıştırma hatasız hale gelir.

**Güvenilirlik ve performans**
5. Streaming: uzun cevaplarda ilk token gecikmesini kullanıcıya yansıtmamak için
   `messages.stream()`.
6. Fallback modeli (Opus → Sonnet) ve devre kesici; sağlayıcı kesintisinde servis
   ayakta kalır.
7. Async/batch: değerlendirme koşumlarını `AsyncAnthropic` ile paralelleştirme;
   gecikmeye duyarsız toplu işleri %50 indirimli Batch API'ye taşıma.

**Operasyon**
8. Yapılandırılmış (JSON) log + izleme: istek başına gecikme/token/maliyet/model
   metriklerinin panoya akması, maliyet alarmları.
9. İndeksin kalıcılaştırılması ve artımlı güncelleme (şu an her açılışta yeniden
   kurulum — 23 chunk'ta önemsiz, büyük korpusta değil); korpus versiyonlama.
10. API servisleştirme (FastAPI), kimlik doğrulama, hız limiti, girdi doğrulama
    ve prompt injection önlemleri (bağlam ile talimatın ayrıştırılması).
11. Prompt ve konfig versiyonlama; kalite düşüşünde geri alma (rollback) prosedürü.

---

### Yeniden üretim

```bash
python -m pytest                                          # 27 test
python scripts/evaluate.py --provider mock --output reports/eval_mock.json
ANTHROPIC_API_KEY=... python scripts/evaluate.py          # gerçek model ile
python scripts/evaluate.py --model claude-haiku-4-5      # model A/B
```
