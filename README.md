# Earthquake Building Damage Prediction

2015'te Nepal'de olan Gorkha depreminde binaların ne kadar hasar gördüğünü, binanın yeri ve yapısıyla ilgili bilgilerden tahmin ediyoruz.

**Araştırma sorusu:** Deprem sonrası mühendisler her binayı gezemiyorsa, hangi binalara önce gidileceğini yapısal bilgilerden güvenilir biçimde öncelik sıralayabilir miyiz?

Senaryo: Deprem olmadan önce de bilinen bina bilgileri (kat sayısı, yaş, malzeme, bölge) modele giriyor. Model her bina için hasar sınıfını tahmin ediyor. Ekipler önce Severe çıkan binalara gidiyor.

Data Science dersi, Tabular Data Classification projesi. Teslim: **17.12.2026**.

- Ödev metni: [`docs/Tabular_Data_Classification_Project_HW.pdf`](docs/Tabular_Data_Classification_Project_HW.pdf)
- Sunum: [`slides/presentation.pptx`](slides/presentation.pptx)

## Ekip

| Kişi | Rol | Kodda yaptığı | Sunumda yaptığı |
|---|---|---|---|
| Zeynep Yüksel | Öğrenci 1: Veri ve kalite | Veri temizleme, missing value imputation, scaling, sentetik veri | Sözlü sunumun tamamı |
| Efe Körün | Öğrenci 2: Klasik ve ağaç tabanlı modeller | Perceptron, LightGBM, Optuna, cross-validation | Preprocessing, imputation, Perceptron ve LightGBM kodunu anlatır |
| Şaide Yiğitalp | Öğrenci 3: TabNet ve analiz | TabNet, zorunlu grafikler, modellerin karşılaştırılması | TabNet, grafik ve karşılaştırma kodunu anlatır |

## Veri

Veri DrivenData'daki [Richter's Predictor](https://www.drivendata.org/competitions/57/nepal-earthquake/) yarışmasından geliyor. 260.601 binanın hepsini kullanıyoruz.

| Sınıf | Anlamı | Bina sayısı | Oran |
|---|---|---|---|
| Low | Az hasar | 25.124 | %9,6 |
| Medium | Orta hasar | 148.259 | %56,9 |
| Severe | Neredeyse tamamen yıkılma | 87.218 | %33,5 |

## Sonuçlar

Test set'te 52.121 bina var.

| Model | macro-F1 | weighted-F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Hep en sık sınıf | 0,242 | 0,413 | 0,500 | 0,333 |
| Rastgele | 0,330 | 0,443 | 0,498 | 0,333 |
| Perceptron | 0,680 | 0,715 | 0,851 | 0,731 |
| TabNet | 0,696 | 0,733 | 0,870 | 0,754 |
| **LightGBM** | **0,713** | **0,745** | **0,883** | **0,782** |

### Üç aşama

| Aşama | Test binası | LightGBM macro-F1 | LightGBM ROC-AUC | Perceptron macro-F1 |
|---|---|---|---|---|
| 1) 100 bin bina | 20.000 | 0,693 | 0,868 | 0,666 |
| 2) 100 bin bina + 260 bin binadan bölge bilgisi | 20.000 | 0,703 | 0,878 | 0,677 |
| 3) 260 bin bina | 52.121 | 0,713 | 0,883 | 0,680 |

Üçüncü aşamanın test set'i ilk ikisinden farklı, bu yüzden son artış aynı binalarda ölçülmedi.

## Ödev şartları

| Şart | Bizde |
|---|---|
| En az 20.000 satır | 260.601 bina |
| En az 20 feature, en az %30'u categorical | 38 feature, %87'si categorical |
| En az %5 missing value | MAR mekanizmasıyla %6,35 |
| Gelişmiş imputation ile basit yöntemin karşılaştırılması | Simple, KNN ve MICE. MICE seçildi |
| En az 3 sınıf ya da 1:3 dengesizlik | 3 sınıf |
| 2 sentetik veri yöntemi | SMOTENC ve CTGAN |
| Sentetik veri kalitesi | KS, Wasserstein, korelasyon farkı, TSTR ve TRTR |
| Modeller | Perceptron, LightGBM + Optuna, TabNet |
| Metrikler | Macro/weighted F1, ROC-AUC, PR-AUC |

Zorunlu 6 grafik `figures/` klasöründe:

1. Missing value heatmap'i ve dendrogramı: `01_missing_heatmap.png`, `01_missing_dendrogram.png`
2. Gerçek ve sentetik dağılımlar: `03_real_vs_synthetic.png`
3. Korelasyon farkı: `03_corr_diff.png`
4. TabNet mask'leri ve LightGBM feature importance: `05_fig4a_importance.png`, `05_fig4b_masks.png`, `05_fig4c_mask_by_class.png`
5. ROC ve precision-recall eğrileri: `06_fig5_roc_pr.png`
6. Confusion matrix'ler: `06_fig6_confusion.png`

## Notebook'lar

Notebook'lar sırayla çalıştırılmalı.

| Notebook | Ne yapıyor |
|---|---|
| `01_data_cleaning.ipynb` | Kalite kontrolleri ve missing value ekleme |
| `02_preprocessing_mvi.ipynb` | Train/test ayrımı, bölge feature'ları, imputation karşılaştırması, encoding ve scaling |
| `03_synthetic_data.ipynb` | SMOTENC ve CTGAN, kalite ölçümü, TSTR/TRTR |
| `04_perceptron_lightgbm.ipynb` | Perceptron, kütüphane karşılaştırması, LightGBM + Optuna, threshold tuning |
| `05_tabnet.ipynb` | TabNet eğitimi ve attention mask'ler |
| `06_evaluation.ipynb` | Üç modelin karşılaştırılması |

## Kurulum

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # ekran kartı yoksa
pip install -r requirements.txt
```

Veri dosyaları repoda yok. DrivenData'ya ücretsiz üye olup `train_values.csv` ve `train_labels.csv` dosyalarını indirin ve `data/raw/` klasörüne koyun.

Ekran kartı zorunlu değil ama KNN imputation ve CTGAN'ı çok hızlandırıyor. CTGAN eğitimi ekran kartında 41 dakika, Optuna araması 51 dakika sürdü.

## Ortak kurallar

- Her yerde `RANDOM_STATE = 42` kullanıyoruz.
- Ayarları test set'e bakarak seçmiyoruz. Seçimler validation set'te ya da cross-validation ile yapılıyor.
- Imputer, encoder, scaler ve sentetik veri üreticileri sadece eğitim verisine `fit` ediliyor.
- Her model test tahminlerini `models/preds/` klasörüne aynı formatta kaydediyor: `building_id`, `y_true`, `y_pred` ve her sınıf için `score_*`.

## Klasör yapısı

```
data/raw/          indirilen veri, repoda yok
data/processed/    notebook'ların ürettiği veri, repoda yok
docs/              ödev metni ve grup bilgisi
figures/           grafikler
models/            model ayarları ve test tahminleri
notebooks/         01'den 06'ya notebook'lar
reports/           sonuç tabloları
slides/            sunum
src/               notebook'ların ortak kullandığı kod
```
