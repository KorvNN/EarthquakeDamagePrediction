"""SMOTENC ve CTGAN ile sentetik veri üretme, sonra kalitesini ölçme."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance

from src.preprocessing import (
    AREA_SHARE_FEATURES, AREA_SUMMARY_FEATURES, BINARY_FEATURES, CATEGORICAL_FEATURES, FEATURES,
    NUMERIC_FEATURES, TARGET,
)

# Kalite ölçümünde sayı gibi karşılaştırılanlar (KS, Wasserstein)
CONTINUOUS_FEATURES = [c for c in NUMERIC_FEATURES if c not in BINARY_FEATURES]
# Kalite ölçümünde kategori gibi karşılaştırılanlar (TVD). 0/1 sütunlar sayı
# gibi duruyor ama kategori olarak vermezsek SMOTENC 0,4 gibi değerler üretiyor.
DISCRETE_FEATURES = CATEGORICAL_FEATURES + BINARY_FEATURES


def target_counts(y, share=0.25, max_factor=10):
    """Her sınıf kaç örneğe çıkarılacak.

    Küçük sınıfları en büyük sınıfın `share` oranına çıkarıyoruz, ama en fazla
    kendi boyutunun `max_factor` katına. 50 binadan 2000 bina üretmek aynı 50
    binayı tekrar tekrar kopyalamak gibi olur. Büyük sınıflara dokunmuyoruz.
    """
    counts = pd.Series(y).value_counts()
    goal = int(counts.max() * share)
    return {cls: max(n, min(goal, n * max_factor)) for cls, n in counts.items()}


def fix_types(df):
    """Üretilen satırlardaki saçma değerleri düzeltir.

    Sayıları verideki biçime getiriyor: kat sayısı ve yükseklik tam sayı, yaş
    5'in katı. Değerleri geçerli aralığa çekiyor. Her bölge seviyesindeki üç
    hasar oranının toplamı 1 olmalı, SMOTENC ve CTGAN bunları ayrı ayrı
    ürettiği için toplam 1'den sapabiliyor, yeniden ölçekliyoruz. Bölge
    özetlerinde oranları 0 ile 1 arasına çekiyor, sayıları yuvarlıyoruz.
    """
    df = df.copy()
    df["age"] = (df["age"].clip(lower=0) / 5).round() * 5
    df["count_floors_pre_eq"] = df["count_floors_pre_eq"].round().clip(1, 9)
    df["height_percentage"] = df["height_percentage"].round().clip(lower=2)
    df["area_percentage"] = df["area_percentage"].round().clip(lower=1)
    df["count_families"] = df["count_families"].round().clip(lower=0)
    for level in (2, 3):
        cols = [c for c in AREA_SHARE_FEATURES if c.startswith(f"geo{level}_")]
        shares = df[cols].clip(lower=0)
        df[cols] = shares.div(shares.sum(axis=1).replace(0, 1), axis=0).round(4)
    for col in AREA_SUMMARY_FEATURES:
        if col.endswith("_ratio"):
            df[col] = df[col].clip(0, 1)
        else:
            df[col] = df[col].clip(lower=1 if col.endswith("n_buildings") else 0).round()
    return df


def smote_oversample(train, counts, k_neighbors=5, random_state=42):
    """SMOTENC ile küçük sınıfları `counts`'taki sayılara çıkarır.

    Gerçek ve sentetik satırları birlikte döndürüyor, `is_synthetic` hangisi
    olduğunu söylüyor.
    """
    discrete = DISCRETE_FEATURES
    smote = SMOTENC(
        categorical_features=[FEATURES.index(c) for c in discrete],
        sampling_strategy=counts,
        k_neighbors=k_neighbors,
        random_state=random_state,
    )
    X = train[FEATURES].copy()
    X[discrete] = X[discrete].astype(str)
    X_res, y_res = smote.fit_resample(X, train[TARGET])

    # fit_resample önce gerçek satırları, sonra sentetikleri veriyor
    synthetic = X_res.iloc[len(train):].copy()
    for col in BINARY_FEATURES:
        synthetic[col] = synthetic[col].astype(float).astype(int)
    for col in NUMERIC_FEATURES:
        synthetic[col] = synthetic[col].astype(float)
    synthetic[TARGET] = y_res.iloc[len(train):].to_numpy()
    synthetic = fix_types(synthetic)
    synthetic["is_synthetic"] = 1

    real = train[FEATURES + [TARGET]].copy()
    real["is_synthetic"] = 0
    return pd.concat([real, synthetic], ignore_index=True)


def ctgan_metadata(df):
    """CTGAN'a hangi sütun kategori, hangisi sayı onu söylüyoruz."""
    from sdv.metadata import Metadata

    metadata = Metadata.detect_from_dataframes({"buildings": df}, infer_keys=None)
    for col in DISCRETE_FEATURES + [TARGET]:
        metadata.update_column(col, sdtype="categorical")
    for col in CONTINUOUS_FEATURES:
        metadata.update_column(col, sdtype="numerical")
    return metadata


# ------------------------------------------------------------ kalite ölçümü

def match_class_mix(real, reference, random_state=42):
    """Gerçek veriden, `reference` ile aynı sınıf oranlarında örnek çeker.

    Sentetik satırlar en çok küçük sınıflardan üretildiği için sınıf oranları
    gerçek veriden farklı. Doğrudan karşılaştırırsak sentetik verinin kalitesini
    değil bu farkı ölçmüş oluruz. O yüzden gerçek veriden her sınıftan
    sentetikteki kadar satır çekip öyle karşılaştırıyoruz.
    """
    parts = []
    for cls, n in reference[TARGET].value_counts().items():
        pool = real[real[TARGET] == cls]
        parts.append(pool.sample(n, replace=len(pool) < n, random_state=random_state))
    return pd.concat(parts, ignore_index=True)


def _as_category(series):
    """Metne çevirir. Önce float yapıyoruz ki 1 ile 1.0 aynı kategori sayılsın."""
    if pd.api.types.is_numeric_dtype(series):
        series = series.astype(float)
    return series.astype(str)


def fidelity_table(real, synthetic):
    """Her sütunda gerçek ve sentetik veri ne kadar farklı. Hepsinde küçük iyi.

    Sayı sütunları:
      KS: iki dağılım arasındaki en büyük fark (0-1).
      Wasserstein: birini diğerine çevirmek için değerleri ortalama ne kadar
      kaydırmak gerekiyor. Sütunlar kıyaslanabilsin diye standart sapmaya bölüyoruz.
    Kategori sütunları:
      TVD: kategori oranlarının farklarının toplamının yarısı (0-1).
      0 ise oranlar birebir aynı.
    """
    rows = []
    for col in CONTINUOUS_FEATURES:
        r = real[col].astype(float)
        s = synthetic[col].astype(float)
        scale = r.std() or 1.0
        rows.append({
            "sütun": col, "tür": "sayısal",
            "ks": ks_2samp(r, s).statistic,
            "wasserstein": wasserstein_distance(r / scale, s / scale),
            "tvd": np.nan,
        })
    for col in DISCRETE_FEATURES:
        p = _as_category(real[col]).value_counts(normalize=True)
        q = _as_category(synthetic[col]).value_counts(normalize=True)
        tvd = 0.5 * p.subtract(q, fill_value=0).abs().sum()
        rows.append({"sütun": col, "tür": "kategorik", "ks": np.nan,
                     "wasserstein": np.nan, "tvd": tvd})
    return pd.DataFrame(rows).set_index("sütun")


def _cramers_v(x, y):
    table = pd.crosstab(x, y).to_numpy()
    n = table.sum()
    expected = table.sum(1, keepdims=True) * table.sum(0, keepdims=True) / n
    chi2 = ((table - expected) ** 2 / np.where(expected == 0, 1, expected)).sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0


def _correlation_ratio(categories, values):
    values = values.astype(float)
    means = values.groupby(categories).mean()
    sizes = values.groupby(categories).size()
    between = (sizes * (means - values.mean()) ** 2).sum()
    total = ((values - values.mean()) ** 2).sum()
    return float(np.sqrt(between / total)) if total > 0 else 0.0


def association_matrix(df, columns=None):
    """Sütunlar arası ilişki, 0 (ilişki yok) ile 1 arası.

    Kategorilerde normal korelasyon çalışmıyor (temel tipi "r" ile "w" arasında
    sıra yok). O yüzden sütun türüne göre farklı ölçü kullanıyoruz:
      sayı - sayı:           |Pearson korelasyonu|
      kategori - kategori:   Cramér's V
      kategori - sayı:       correlation ratio (eta)
    """
    columns = columns or (FEATURES + [TARGET])
    discrete = set(DISCRETE_FEATURES + [TARGET])
    data = df[columns]
    matrix = pd.DataFrame(np.eye(len(columns)), index=columns, columns=columns)
    for i, a in enumerate(columns):
        for b in columns[i + 1:]:
            if a in discrete and b in discrete:
                v = _cramers_v(data[a].astype(str), data[b].astype(str))
            elif a in discrete:
                v = _correlation_ratio(data[a].astype(str), data[b])
            elif b in discrete:
                v = _correlation_ratio(data[b].astype(str), data[a])
            else:
                v = abs(data[a].astype(float).corr(data[b].astype(float)))
            matrix.loc[a, b] = matrix.loc[b, a] = 0.0 if np.isnan(v) else v
    return matrix
