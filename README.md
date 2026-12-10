# Cat Adoption Prediction

Hayvan barınağına giren kedilerin barınaktan nasıl çıkacağını, **barınağa girdikleri anda bilinen bilgilerle** tahmin ediyoruz.

Data Science dersi, Tabular Data Classification projesi. Teslim: **17.12.2026**. 
[`docs/Tabular_Data_Classification_Project_HW.pdf`](docs/Tabular_Data_Classification_Project_HW.pdf)

## Ekip

| Kişi | Rol | Kodda yaptığı | Sunumda yaptığı |
|---|---|---|---|
| Zeynep Yüksel | Öğrenci 1: Veri ve kalite | Veri temizleme, kalite kontrolleri, eksik veri doldurma (MVI), ölçekleme, sentetik veri üretimi ve kalite ölçümü | Sözlü sunumun tamamı |
| Efe Körün | Öğrenci 2: Klasik ve ağaç tabanlı modeller | Perceptron, LightGBM, Optuna ile hiperparametre ayarı, cross-validation | Ön işleme, MVI, Perceptron ve LightGBM kodunu satır satır anlatır |
| Şaide Yiğitalp | Öğrenci 3: TabNet ve analiz | TabNet, zorunlu 6 grafiğin üretilmesi, modellerin karşılaştırılması | TabNet kodunu, grafik kodlarını ve karşılaştırmayı anlatır |

Not: Efe, Zeynep'in yazdığı ön işleme ve MVI kodunu da sunumda anlatacak. O yüzden 01 ve 02 numaralı notebook'lar birlikte gözden geçirilecek.

## Veri

1. **Ana veri:** Austin Animal Center'ın giriş ve çıkış kayıtları, Austin belediyesinin açık veri portalından: [Intakes](https://data.austintexas.gov/d/wter-evkm) ve [Outcomes](https://data.austintexas.gov/d/9t4d-g238). Ekim 2013 - Mayıs 2025 arası. Sadece kedileri alıyoruz: 69.324 giriş ve 69.399 çıkış kaydı. 01'de bunları eşleştiriyoruz; temizlik sonrası 68.502 kayıt kalıyor.

   Başlangıçta Kaggle'daki hazır sürümü ([Austin Animal Center Shelter Intakes and Outcomes](https://www.kaggle.com/datasets/aaronschlegel/austin-animal-center-shelter-intakes-and-outcomes)) kullandık. O sürüm aynı tabloların 2013-2018 arasını kapsıyor (29.500 kedi). Portal verisi 2,3 kat daha büyük. Eşleştirme yöntemimizi Kaggle sürümüyle karşılaştırdık; çakışan dönemde sonuçlar birebir aynı.
2. **Özellik fikirleri için:** [meooowww](https://www.kaggle.com/datasets/ollieboettcher/meooowww). [meooowww](https://www.kaggle.com/datasets/ollieboettcher/meooowww). Aynı barınağın sadece kedileri içeren, özellik mühendisliği yapılmış bir sürümü. Buradaki cins ve renk ayrıştırma fikrini (`breed1/2`, `color1/2`, `coat_pattern`) aldık, ama bu özellikleri ana veriden kendi kodumuzla türetiyoruz.

İkinci veri setini doğrudan kullanmama sebebimiz: barınağa giriş bilgileri (giriş türü, sağlık durumu) onda yok, ayrıca sonucu ele veren sütunlar içeriyor. Kısa bir denemede, sonucu ele veren sütunlar çıkarıldığında ana veri macro-F1 0,46, ikinci veri 0,35 verdi.

### Tahmin edilen değer (`outcome_type`)

| Sınıf | Ham sonuçlar | Kedi sayısı | Oran |
|---|---|---|---|
| Adoption | Adoption | 35.433 | %51,7 |
| Transfer | Transfer | 26.308 | %38,4 |
| Death | Euthanasia, Died, Disposal | 3.663 | %5,3 |
| Return to Owner | Return to Owner, Rto-Adopt | 3.098 | %4,5 |

Sonucu belirsiz olan (`Missing`, `Relocate`) 57 kedi veriden çıkarıldı.

Sadece "sahiplenildi mi, sahiplenilmedi mi" diye sorsaydık oran neredeyse 1:1 olurdu ve ödevin dengesizlik şartını sağlamazdı. İlk denemelerde 6 sınıf kullandık. Ama Euthanasia ile Died kapıda ayırt edilemiyordu: ikisi de hasta ya da yaralı gelen kedilerde çok daha sık görülüyor. Died'ın F1'i 0,11'de kalıyordu. Bu yüzden ikisini "Death" (barınaktan canlı çıkamadı) olarak birleştirdik.

### Kullanmadığımız sütunlar

Model, kedi barınağa girdiği anda tahmin yapıyor. O anda bilinemeyecek her bilgi modele kopya çektirir (data leakage).

Bu yüzden şunları atıyoruz:

- `name`: kedinin veritabanındaki **son** ismi. Yıldızlı isimleri ("\*Luna") barınak, kedi içerideyken, sahiplendirmeye karar verince veriyor. Bu isimdeki sokak kedilerinin %74'ü sahiplenilmiş, isimsizlerin %22'si; yani sonucu ele veriyor. Yıldızsız isim ise sahibinin verdiği isim ve kapıda biliniyor (formda, tasmada ya da çipte). Onu `has_owner_name` (0/1) olarak kullanıyoruz.
- `outcome_subtype`: sonucun alt türü. "Partner" yazıyorsa sonuç her zaman Transfer.
- `sex_upon_outcome`: kediler genelde sahiplenmeden önce kısırlaştırılıyor. Bunun yerine `sex_upon_intake` kullanıyoruz.
- `outcome_datetime` ve ondan hesaplanan kalma süresi
- `age_upon_outcome`

Çıkış zamanı ve kalma süresi **bu** kalış için sızıntı. Ama aynı kedinin **önceki** kalışı giriş anında zaten bitmiş ve biliniyor. "Barınak geçmişi" özellikleri buradan türetiliyor: önceki kalışın sonucu ve süresi, aynı anda aynı adresten gelen kedi sayısı (yavru grubu), barınak doluluğu, son 7 günde gelen kedi sayısı, son 14 günde barınaktan çıkan kedilerin sonuç oranları, aynı adresten daha önce gelen kedi sayısı ve bu kedilerin sonuç oranları. Hepsinde sadece kedinin girişinden önce biten çıkışlar sayılıyor.

### Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # GPU yoksa
pip install -r requirements.txt
```

### Veriyi indirme

Veri dosyaları repoya eklenmiyor. Portaldan sadece kedileri indirin (yaklaşık 23 MB):

```bash
curl -o data/raw/austin_cat_intakes.csv "https://data.austintexas.gov/resource/wter-evkm.csv?animal_type=Cat&\$limit=500000"
curl -o data/raw/austin_cat_outcomes.csv "https://data.austintexas.gov/resource/9t4d-g238.csv?animal_type=Cat&\$limit=500000"
```

## Sonuçlar (test seti)

| Model | macro-F1 | weighted-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Referans: hep en sık sınıf | 0,170 | 0,353 | 0,500 | 0,250 |
| Referans: rastgele | 0,250 | 0,424 | 0,501 | 0,251 |
| Perceptron | 0,502 | 0,600 | 0,696 | 0,428 |
| **LightGBM + Optuna + eşik ayarı** | **0,640** | **0,757** | **0,895** | **0,678** |
| TabNet + eşik ayarı | 0,581 | 0,687 | 0,843 | 0,596 |

LightGBM sınıf bazında F1: Adoption 0,82, Transfer 0,74, Return to Owner 0,56, Death 0,44. TabNet: 0,76, 0,64, 0,51, 0,40. Eşleştirilmiş bootstrap'e göre bütün model farkları anlamlı. Ayrıntılar ve yorumlar 04, 05 ve 06'da.

## Ödev şartları ve nasıl karşılıyoruz

| Şart | Bizde |
|---|---|
| En az 20.000 satır | 68.502 kayıt |
| En az 20 özellik, en az %30'u kategorik | 36 özellik, 14'ü kategorik (%39) |
| En az %5 eksik veri | Kullandığımız özelliklerde doğal eksik neredeyse yok (sadece 125 kedinin yaşı geçersiz). MAR yöntemiyle toplam %6,4'e çıkardık |
| Basit doldurmanın gelişmiş yöntemle karşılaştırılması | Medyan/mod, KNN ve MICE. MICE 16 sütunun 13'ünde en iyi doldurmayı yaptı; model skorunda üç yöntem eşit, gerçeğe en yakın dolduran MICE seçildi |
| İkiliyse en az 1:3 dengesizlik, değilse en az 3 sınıf | 4 sınıf (en büyük / en küçük = 11:1) |
| 2 farklı sentetik veri yöntemi | SMOTENC ve CTGAN |
| Sentetik veri kalitesi | KS testi, Wasserstein mesafesi, korelasyon farkı, TSTR ve TRTR |
| Model 1 | Perceptron |
| Model 2 | LightGBM + Optuna |
| Model 3 (opsiyonel) | TabNet |
| Metrikler | Macro/weighted F1, ROC-AUC, PR-AUC (accuracy değil) |

### Zorunlu 6 grafik

1. Eksik veri ısı haritası ve dendrogramı (`missingno`)
2. Gerçek ve sentetik veri dağılımlarının karşılaştırması (KDE)
3. Korelasyon farkı ısı haritası: |Corr_gerçek - Corr_sentetik|
4. TabNet attention maskeleri ve LightGBM özellik önemleri
5. Tüm modellerin ROC ve Precision-Recall eğrileri
6. Normalize edilmiş confusion matrix'ler, yan yana

## Proje akışı

| Notebook | Ne yapıyor | Kim |
|---|---|---|
| `01_data_cleaning.ipynb` | Giriş ve çıkış kayıtlarını yükleyip eşleştirme, kalite kontrolleri, sağlık kodlarını yıllar arasında uyumlaştırma (tekrar eden satırlar, geçersiz değerler), barınak geçmişi özellikleri, sonucu ele veren sütunları atma, cins/renk özelliklerini türetme, hedefi 4 sınıfa indirme, %6 eksik veri ekleme, missingno grafiği | Zeynep |
| `02_preprocessing_mvi.ipynb` | Train/test ayrımı, medyan/mod ile KNN ve MICE karşılaştırması, kategorik kodlama ve ölçekleme (sadece train'e fit), mutual information ile özelliklerin taşıdığı bilgi | Zeynep |
| `03_synthetic_data.ipynb` | Train setinden SMOTENC ve CTGAN ile sentetik veri üretimi, KS/Wasserstein, KDE ve korelasyon farkı grafikleri, TSTR/TRTR | Zeynep |
| `04_perceptron_lightgbm.ipynb` | Perceptron (öğrenme oranı ve ayar taraması, epoch takibi), LightGBM'in XGBoost ve CatBoost ile karşılaştırılması, LightGBM + Optuna (5 katlı gruplu CV), karar eşiği ayarı, class_weight / SMOTENC / CTGAN karşılaştırması, test sonuçları, özellik önemleri | Efe |
| `05_tabnet.ipynb` | TabNet eğitimi, attention maskeleri | Şaide |
| `06_evaluation.ipynb` | Tüm modellerin karşılaştırılması, ROC/PR eğrileri, confusion matrix'ler | Şaide |

Kural: test seti en başta ayrılır ve sadece en sonda kullanılır. Eksik veri doldurma, ölçekleme ve sentetik veri üretimi sadece train seti üzerinde yapılır.

## Ortak kurallar

Herkesin notebook'u bu kurallara uyar:

- **Rastgelelik:** Her yerde `RANDOM_STATE = 42`.
- **Test seti:** 02'nin ayırdığı `test_imputed.csv` sadece final tahminde, bir kez kullanılır. Model seçimi ve ayarı train üzerinde cross-validation ile yapılır.
- **Val seti:** 03, train'i fit (%80) ve val (%20) olarak ayırdı (`train_split.csv`). Gerçek, SMOTENC ve CTGAN ile eğitilen modeller hep bu val setinde karşılaştırılır.
- **Sadece train'e fit:** Imputer, encoder, scaler ve sentetik veri üreticileri sadece train verisinden öğrenir.
- **Sentetik veri:** Sadece train'den üretilir. Artırılmış veriyle cross-validation yapılırsa SMOTE sadece eğitim katlarına uygulanır (`imblearn` Pipeline). Aksi halde sentetik örnekler doğrulama katındaki gerçek kedilerden türeyebilir ve skoru şişirir.
- **Metrikler:** Ana metrikler macro-F1 ve PR-AUC. Weighted-F1 ve ROC-AUC da raporlanır, accuracy sadece bilgi amaçlı. Hepsi `src/evaluation.py` içindeki `evaluate` fonksiyonuyla hesaplanır.
- **Tahmin dosyaları:** Her model test tahminlerini `src.evaluation.save_predictions` ile `models/preds/{model}.csv` olarak kaydeder. Kolonlar: `animal_id, y_true, y_pred` ve her sınıf için bir `score_{sınıf}` kolonu. 06'daki grafikler bu dosyaları okur.
- **Notebook çıktıları** silinmeden commit edilir.

```python
from src.evaluation import evaluate, save_predictions

scores = model.predict_proba(X_test)        # Perceptron'da: model.decision_function(X_test)
evaluate(y_test, model.predict(X_test), scores, model.classes_)
save_predictions("lgbm", test["animal_id"], y_test, model.predict(X_test), scores, model.classes_)
```

## Yol haritası

- [x] Veri seti seçimi ve karşılaştırması
- [x] Hedef sınıfların ve atılacak sütunların belirlenmesi
- [x] Repo kurulumu
- [x] `01_data_cleaning.ipynb` (grupça gözden geçirilecek)
- [x] `02_preprocessing_mvi.ipynb` (grupça gözden geçirilecek)
- [x] `03_synthetic_data.ipynb` (grupça gözden geçirilecek)
- [x] `04_perceptron_lightgbm.ipynb`
- [x] `05_tabnet.ipynb`
- [x] `06_evaluation.ipynb`
- [ ] Sunum slaytları (Zeynep)
- [ ] Kod savunması provası (Efe, Şaide)
- [ ] Son kontrol: PEP-8, notebook'ların baştan sona hatasız çalışması

## Klasör yapısı

```
data/raw/          indirilen ham CSV'ler (repoda yok)
data/processed/    notebook'ların ürettiği temiz veri (repoda yok, 01 çalıştırılınca oluşur)
figures/           notebook'ların ürettiği grafikler
reports/           sonuç tabloları (sentetik veri kalitesi, TSTR/TRTR, model karşılaştırmaları, test metrikleri)
notebooks/         01'den 06'ya notebook'lar
src/               notebook'ların ortak kullandığı kod (sütun listeleri, imputer, kodlama, sentetik veri, metrikler)
models/preds/      her modelin test tahminleri (ortak format)
docs/              ödev metni ve grup bilgisi
```
