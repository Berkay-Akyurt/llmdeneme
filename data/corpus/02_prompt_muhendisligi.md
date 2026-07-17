# Prompt Muhendisligi

Prompt muhendisligi, bir dil modelinden istenen davranisi elde etmek icin
girdinin sistematik olarak tasarlanmasidir. Iyi bir prompt acik bir rol
tanimi, net kisitlar ve beklenen cikti formatini icerir.

Sistem promptu modelin genel davranisini belirler: kimlik, uslup, yasaklar
ve cikti kurallari sistem promptunda yer alir. Kullanici mesaji ise gorevin
kendisini ve degisken icerigi tasir. Sabit talimatlarin sistem promptunda,
degisken icerigin kullanici mesajinda tutulmasi prompt caching verimliligini
de artirir.

Few-shot ornekleme, modele istenen girdi-cikti bicimini gosteren birkac
ornek vermektir ve ozellikle siniflandirma ile bicim donusumu gorevlerinde
dogrulugu belirgin sekilde yukseltir. Zero-shot ise ornek vermeden yalnizca
talimatla calismaktir.

Halusinasyonu azaltmanin en etkili prompt teknigi, modele "bilmiyorsan
bilmiyorum de" iznini acikca vermektir. RAG sistemlerinde buna ek olarak
modelden cevabini yalnizca verilen baglama dayandirmasi ve kaynak gostermesi
istenir.

Yapilandirilmis cikti gerektiginde JSON semasi tanimlamak serbest metinden
daha guvenilirdir. Claude API tarafinda output_config.format parametresi ile
sema zorunlu kilinabilir; boylece cikti her zaman gecerli JSON olur ve
ayristirma hatalari ortadan kalkar.
