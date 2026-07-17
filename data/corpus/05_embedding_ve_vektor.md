# Embedding ve Vektor Aramasi

Embedding, bir metnin anlamini sabit boyutlu bir sayi vektorune donusturen
temsildir. Anlamca yakin metinlerin vektorleri vektor uzayinda birbirine
yakin durur; bu yakinlik genellikle kosinus benzerligi ile olculur.

Vektor veritabani, milyonlarca embedding uzerinde yaklasik en yakin komsu
(ANN) aramasini dusuk gecikmeyle yapan ozel depodur. HNSW ve IVF en yaygin
indeks yapilaridir. Kucuk korpuslarda (birkac bin chunk) vektor veritabanina
gerek yoktur; bellek ici dizi taramasi yeterlidir.

Leksik arama ile semantik arama birbirini tamamlar. BM25 nadir terimlerde ve
tam eslesmede (hata kodu, fonksiyon adi, ozel isim) gucludur; embedding ise
es anlamli ve farkli ifade edilmis sorgularda gucludur. Hibrit aramada iki
skorun agirlikli birlesimi ya da Reciprocal Rank Fusion kullanilir.

Embedding modeli degistiginde tum korpusun yeniden indekslenmesi gerekir
cunku farkli modellerin vektor uzaylari uyumsuzdur. Bu, embedding tabanli
sistemlerde model degisikliginin gizli operasyonel maliyetidir.

Reranking, ilk aramadan donen aday listesinin daha guclu (ama daha yavas)
bir modelle yeniden siralanmasidir. Iki asamali mimari — hizli geniz arama
arti hassas reranking — dogrulukla gecikme arasinda iyi bir denge kurar.
