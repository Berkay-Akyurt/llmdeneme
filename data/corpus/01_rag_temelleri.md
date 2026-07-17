# RAG (Retrieval-Augmented Generation) Temelleri

RAG, bir dil modelinin cevabini uretmeden once harici bir bilgi kaynagindan
ilgili belgeleri getirip baglama ekleyen mimaridir. RAG mimarisi halusinasyonu
azaltir cunku model cevabini kendi parametrik hafizasi yerine getirilen
belgelere dayandirir.

Bir RAG hattinin uc ana asamasi vardir: ingestion, retrieval ve generation.
Ingestion asamasinda belgeler okunur, chunk adi verilen kucuk parcalara
bolunur ve indekslenir. Retrieval asamasinda kullanicinin sorusuna en benzer
chunk'lar indeksten getirilir. Generation asamasinda getirilen chunk'lar
prompt icine yerlestirilir ve model cevabi uretir.

Chunk boyutu kritik bir tasarim kararidir. Cok kucuk chunk'lar baglami
parcalayip anlami kaybettirir; cok buyuk chunk'lar ise token maliyetini
artirir ve alakasiz metni prompt'a tasir. Pratikte 500 ile 1500 karakter
arasi chunk boyutu ve paragraf sinirlarina saygili bolme iyi bir baslangictir.

Retrieval icin iki ana yaklasim vardir: leksik arama ve semantik arama.
BM25 gibi leksik yontemler kelime eslesmesine dayanir, hizli ve ucuzdur,
harici servis gerektirmez. Semantik arama ise embedding vektorleri uzerinden
kosinus benzerligi hesaplar ve es anlamli ifadeleri yakalayabilir. Uretim
sistemlerinde ikisini birlestiren hibrit arama yaygindir.

RAG kalitesini olcmek icin retrieval ve generation ayri ayri degerlendirilir.
Retrieval icin hit rate ve MRR (Mean Reciprocal Rank) metrikleri kullanilir;
generation icin cevabin baglama sadakati (faithfulness) ve dogrulugu olculur.
