# Agent'lar ve Tool Use

Bir agent, dil modelinin bir hedefe ulasmak icin arac (tool) cagrilarini
kendi karariyla zincirledigi sistemdir. Workflow'dan farki kontrol akisidir:
workflow'da adimlari kod belirler, agent'ta ise model hangi araci ne zaman
cagiracagina kendisi karar verir.

Tool use dongusu su sekilde isler: model bir tool_use blogu uretir, uygulama
araci calistirir, sonucu tool_result olarak modele geri gonderir ve model
ya yeni bir arac cagirir ya da nihai cevabi uretir. Dongu stop_reason
end_turn olana kadar devam eder.

Arac tanimlari JSON Schema ile yapilir: her aracin adi, aciklamasi ve girdi
semasi bulunur. Aciklama alani kritiktir cunku model araci ne zaman
cagiracagina bu aciklamaya bakarak karar verir. Aracin ne zaman kullanilmasi
gerektigini aciklamada belirtmek cagri isabetini artirir.

Her gorev icin agent kurmak gerekmez. Tek LLM cagrisiyla cozulen isler
(siniflandirma, ozetleme, cikarim) icin agent kurmak maliyeti ve gecikmeyi
gereksiz artirir. Agent'a ancak gorev cok adimli, onceden tam olarak
tanimlanamayan ve arac kullanimi gerektiren bir yapidaysa gecilmelidir.

Guvenlik acisindan geri donusu zor araclar (e-posta gonderme, veri silme,
odeme) insan onayi arkasina alinmalidir. Arac girdileri her zaman dogrulanmali,
dosya yollari sabit bir kok dizine hapsedilmeli ve komut calistiran araclar
izole ortamda kosulmalidir.
