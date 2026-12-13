"""03 için: SMOTENC ve CTGAN ile sentetik veri üretme, sonra kalitesini ölçme."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance

from src.preprocessing import (
    BINARY_FEATURES, CATEGORICAL_FEATURES, DERIVED_FEATURES, FEATURES, NUMERIC_FEATURES,
    REGION_FEATURES, SECONDARY_USE, TARGET, add_derived_features,
)

# Kalite ölçümünde sayı gibi karşılaştırılanlar (KS, Wasserstein)
CONTINUOUS_FEATURES = [c for c in NUMERIC_FEATURES if c not in BINARY_FEATURES]
# Kalite ölçümünde kategori gibi karşılaştırılanlar (TVD). 0/1 sütunlar da burada:
# sayı gibi duruyorlar ama kategori olarak vermezsek SMOTENC "0,4 ahşap" gibi değerler üretiyor.
DISCRETE_FEATURES = CATEGORICAL_FEATURES + BINARY_FEATURES
# CTGAN'a türetilmiş sütunları vermiyoruz, üretimden sonra yeniden hesaplanıyorlar
CTGAN_COLUMNS = [c for c in FEATURES if c not in DERIVED_FEATURES] + [TARGET]


def target_counts(y, share=0.25, max_factor=10):
    """Her sınıf kaç örneğe çıkarılacak.

    Küçük sınıfları en büyük sınıfın `share` oranına çıkarıyoruz, ama en fazla
    kendi boyutunun `max_factor` katına. Büyük sınıflara dokunmuyoruz.
    """
    counts = pd.Series(y).value_counts()
    goal = int(counts.max() * share)
    return {cls: max(n, min(goal, n * max_factor)) for cls, n in counts.items()}


def fix_types(df):
    """Üretilen satırlardaki saçma değerleri düzeltir.

    Tam sayıları yuvarlıyor, değerleri geçerli aralığa çekiyor. Yaş veride hep
    5'in katı. Türetilmiş 4 sütunu (malzeme sayısı, çamur esaslı, betonarme,
    kat başına yükseklik) yeniden hesaplıyor; SMOTENC ve CTGAN her sütunu ayrı
    ürettiği için "betonarme ama is_rc = 0" gibi çelişkiler çıkabiliyor.
    `has_secondary_use` da aynı şekilde: herhangi bir ikincil kullanım varsa 1.
    """
    df = df.copy()
    df["age"] = (df["age"].astype(float).clip(0, 200) / 5).round() * 5
    df["area_percentage"] = df["area_percentage"].astype(float).round().clip(1, 100)
    df["height_percentage"] = df["height_percentage"].astype(float).round().clip(1, 40)
    df["count_floors_pre_eq"] = df["count_floors_pre_eq"].astype(float).round().clip(1, 9)
    df["count_families"] = df["count_families"].astype(float).round().clip(0, 9)
    for col in REGION_FEATURES:
        df[col] = df[col].astype(float).clip(0, 1).round(4)
    for col in BINARY_FEATURES:
        if col in df:
            df[col] = df[col].astype(float).round().clip(0, 1).astype(int)
    specific = [c for c in SECONDARY_USE if c != "has_secondary_use"]
    df["has_secondary_use"] = df[specific].max(axis=1)
    df = add_derived_features(df)
    df[["n_superstructure", "is_mud_based", "is_rc"]] = df[["n_superstructure", "is_mud_based", "is_rc"]].astype(int)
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
    synthetic["geo_level_1_id"] = synthetic["geo_level_1_id"].astype(int)
    synthetic[TARGET] = y_res.iloc[len(train):].to_numpy()
    synthetic = fix_types(synthetic)
    synthetic["is_synthetic"] = 1

    real = train[FEATURES + [TARGET]].copy()
    real["is_synthetic"] = 0
    return pd.concat([real, synthetic[FEATURES + [TARGET, "is_synthetic"]]], ignore_index=True)


def ctgan_metadata(df):
    """CTGAN'a hangi sütun kategori, hangisi sayı onu söylüyoruz."""
    from sdv.metadata import Metadata

    metadata = Metadata.detect_from_dataframes({"quakes": df}, infer_keys=None)
    for col in DISCRETE_FEATURES + [TARGET]:
        if col in df:
            metadata.update_column(col, sdtype="categorical")
    for col in CONTINUOUS_FEATURES:
        if col in df:
            metadata.update_column(col, sdtype="numerical")
    return metadata


# ------------------------------------------------------------ kalite ölçümü

def match_class_mix(real, reference, random_state=42):
    """Gerçek veriden, `reference` ile aynı sınıf oranlarında örnek çeker.

    Sentetik satırlar sadece küçük sınıftan üretildiği için sınıf oranları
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

    Kategorilerde normal korelasyon çalışmıyor (çatı tipi "n" ile "q" arasında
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
