# Ek çalışma: 2 sınıf (Low ve Medium+High)

Ana çalışma (repo kökündeki notebook'lar) verinin tamamıyla ve 3 sınıfla yapıldı. Bu klasör ondan bağımsız, küçük bir deneme: aynı soruyu iki sınıfla sorduk. Ana çalışmanın hiçbir dosyası değişmedi.

- **Veri:** Sınıf oranları korunarak seçilen 100 bin bina (80 bin train, 20 bin test).
- **Hedef:** Low (az hasar, %9,6) ve Medium+High (orta ya da ağır hasar, %90,4). Oran 1'e 9,4, yani ödevin 1:3 şartını sağlıyor.
- 01-03 3 sınıflı hazırlıkla aynı; Medium ve High 04 ve 05'te veri okunurken birleştiriliyor.

| Test (20 bin bina) | macro-F1 | ROC-AUC | Low F1 |
|---|---|---|---|
| Perceptron | 0,750 | 0,914 | 0,540 |
| LightGBM | 0,786 | 0,931 | 0,616 |
| TabNet | 0,775 | 0,924 | 0,598 |

**Sonuç:** Macro-F1, aynı binalardaki 3 sınıflı denemeye göre yükseliyor (LightGBM 0,693 → 0,786), ama artış sınıfları birleştirmekten geliyor. Az hasar gören binaları bulma başarısı neredeyse aynı kalıyor (Low F1 0,611 → 0,616).

Veri ve büyük model dosyaları repoda yok. Çalıştırmak için ham veriyi bu klasörün içine `data/raw/deprem_nepal_2015.csv` olarak koyup 01'den başlamak gerekiyor.
