# LLM Degerlendirme (Evals)

LLM tabanli bir sistemin kalitesi olculmeden iyilestirilemez. Degerlendirme
(eval), sistemin cikislarinin onceden tanimlanmis beklentilerle sistematik
olarak karsilastirilmasidir. Golden set, dogru cevaplari onceden bilinen
soru-cevap ciftlerinden olusan referans veri setidir.

Uc temel degerlendirme yaklasimi vardir. Birincisi kural tabanli kontroller:
anahtar kelime eslesmesi, regex, tam eslesme ve JSON sema dogrulamasi gibi
deterministik testler. Ikincisi istatistiksel metrikler: BLEU, ROUGE ve
embedding benzerligi. Ucuncusu LLM-as-judge: guclu bir modelin, uretilen
cevabi bir degerlendirme talimatiyla puanlamasidir.

Anahtar kelime kapsami (keyword coverage) ucuz ve deterministik bir vekil
metriktir: beklenen ifadelerin cevapta gecme orani hesaplanir. Hizli geri
bildirim dongusu saglar ama es anlamli ifadeleri yakalayamaz; bu yuzden
kritik sistemlerde LLM-as-judge ile birlikte kullanilir.

LLM-as-judge yaklasiminda degerlendirici modele net bir rubrik verilmelidir:
hangi kriterlere gore, hangi olcekle puanlayacagi acikca tanimlanir. Rubrik
olmadan judge puanlari tutarsiz olur. Judge maliyeti dusurmek icin daha ucuz
bir model degerlendirici olarak kullanilabilir ama executor'dan zayif bir
judge guvenilir degildir.

Regresyon testleri her degisiklikten sonra ayni golden set uzerinde kosulur;
boylece prompt veya model degisikliginin kaliteyi dusurup dusurmedigi somut
olarak gorulur. Degerlendirme CI hattina baglanirsa kalite kapisi haline gelir.
