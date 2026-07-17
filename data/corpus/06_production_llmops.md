# Production'da LLM Sistemleri (LLMOps)

Bir LLM uygulamasini uretime tasimak, calisan bir prototipin cok otesinde
disiplin gerektirir: gozlemlenebilirlik, maliyet kontrolu, guvenilirlik ve
surekli degerlendirme.

Gozlemlenebilirlik icin her istekte gecikme, girdi ve cikti token sayisi,
maliyet, model adi ve stop_reason loglanmalidir. Yapilandirilmis loglar
(JSON) merkezi bir sistemde toplanirsa maliyet ve kalite trendleri panolarda
izlenebilir.

Maliyet kontrolunun en etkili araci prompt caching'dir: sabit sistem promptu
ve degismeyen baglam cache breakpoint ile isaretlenir, tekrarlanan isteklerde
girdi maliyeti onemli olcude duser. Ikinci arac dogru model secimidir: her
istegi en guclu modele gondermek yerine basit istekleri ucuz modele
yonlendiren model routing uygulanir. Gecikmeye duyarli olmayan toplu isler
Batch API ile yari fiyatina kosulabilir.

Guvenilirlik icin hiz limiti (429) ve sunucu hatalari (5xx) ussel geri
cekilme ile yeniden denenmelidir. Zaman asimlari acikca ayarlanmali, uzun
ciktilar streaming ile alinmalidir. Saglayici kesintisine karsi fallback
model tanimlanmasi kritik sistemlerde standarttir.

Dagitim oncesi her degisiklik golden set uzerinde regresyon degerlendirmesinden
gecmelidir. Uretimde ise ornekleme ile canli trafik kalitesi izlenir ve
kullanici geri bildirimi degerlendirme setine geri beslenir. Prompt'lar ve
konfigurasyonlar versiyon kontrolunde tutulur; boylece kalite dususu yasanan
degisiklik geri alinabilir.
