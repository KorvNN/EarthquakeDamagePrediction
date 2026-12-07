"""Sentetik veri üretimi (SMOTENC, CTGAN) ve kalite ölçümü için ortak araçlar."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from scipy.stats import ks_2samp, wasserstein_distance

from src.preprocessing import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET, age_to_group

# Sayısal görünen ama aslında kategori olan 0/1 sütunlar. SMOTENC bunları
# kategorik olarak işlemezse "0,4 melez" gibi değerler üretir.
BINARY_FEATURES = ["is_weekend", "is_mix", "is_domestic", "has_owner_name"]
# Tam sayı olması gereken sayısal sütunlar. Üretimden sonra yuvarlanır.
INTEGER_FEATURES = ["dob_month", "intake_year", "intake_month", "intake_hour", "intake_number",
                    "days_since_prev", "litter_size", "occupancy", "intakes_7d", "loc_prev_count"]
# Kalite ölçümünde sayısal kabul edilen sütunlar (KS ve Wasserstein bunlarda).
CONTINUOUS_FEATURES = [c for c in NUMERIC_FEATURES if c not in BINARY_FEATURES]
# Kalite ölçümünde kategorik kabul edilen sütunlar (TVD bunlarda).
DISCRETE_FEATURES = CATEGORICAL_FEATURES + BINARY_FEATURES


def target_counts(y, share=0.25, max_factor=10):
    """Her sınıfın artırma sonrası hedef sayısı.

    Azınlık sınıfları en büyük sınıfın `share` oranına çıkarılır, ama hiçbir
    sınıf kendi boyutunun `max_factor` katından fazla büyütülmez. Örneğin
    50 örneklik bir sınıftan 2000 örnek üretmek, aynı 50 kediyi sürekli
    tekrar etmek gibi olur. Zaten büyük olan sınıflara dokunulmaz.
    """
    counts = pd.Series(y).value_counts()
    goal = int(counts.max() * share)
    return {cls: max(n, min(goal, n * max_factor)) for cls, n in counts.items()}


def fix_types(df):
    """Üretilen satırları geçerli hale getirir.

    Tam sayı sütunlar yuvarlanır ve gerçek verideki aralığa sıkıştırılır.
    `age_group`, `is_weekend` ve `is_domestic` başka sütunlardan türetildiği
    için yeniden hesaplanır. Böylece "yaş 5 yıl ama grup kitten" ya da
    "cins Siamese ama is_domestic=1" gibi çelişkiler oluşmaz. (SMOTENC her
    kategorik sütunu ayrı ayrı doldurduğu için bu çelişkileri üretebiliyor.)
    İlk kez gelen kedilerde önceki kalış sütunları -1 yapılır.
    """
    df = df.copy()
    df["age_days"] = df["age_days"].clip(lower=0).round()
    df["dob_month"] = df["dob_month"].round().clip(1, 12)
    df["intake_month"] = df["intake_month"].round().clip(1, 12)
    df["intake_hour"] = df["intake_hour"].round().clip(0, 23)
    df["intake_year"] = df["intake_year"].round()
    df["intake_number"] = df["intake_number"].round().clip(lower=1)
    df["litter_size"] = df["litter_size"].round().clip(lower=1)
    for col in ["occupancy", "intakes_7d", "loc_prev_count"]:
        df[col] = df[col].round().clip(lower=0)
    df["days_since_prev"] = df["days_since_prev"].round().clip(lower=-1)
    df["prev_stay_days"] = df["prev_stay_days"].clip(lower=-1).round(1)
    # İlk kez gelen kedinin önceki kalışı yok: -1 (01'deki kural)
    first = df["prev_outcome"] == "first_visit"
    df.loc[first, ["days_since_prev", "prev_stay_days"]] = -1
    df["age_group"] = age_to_group(df["age_days"])
    df["is_weekend"] = df["intake_weekday"].isin(["Saturday", "Sunday"]).astype(int)
    df["is_domestic"] = df["breed1"].astype(str).str.startswith("Domestic").astype(int)
    return df


def smote_oversample(train, counts, k_neighbors=5, random_state=42):
    """SMOTENC ile azınlık sınıflarını `counts`'taki sayılara çıkarır.

    Dönen tablo: gerçek satırlar + sentetik satırlar. `is_synthetic` kolonu
    hangisinin hangisi olduğunu gösterir.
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

    # fit_resample önce gerçek satırları, sonra sentetikleri döndürür
    synthetic = X_res.iloc[len(train):].copy()
    for col in BINARY_FEATURES:
        synthetic[col] = synthetic[col].astype(float).astype(int)
    synthetic[TARGET] = y_res.iloc[len(train):].to_numpy()
    synthetic = fix_types(synthetic)
    synthetic["is_synthetic"] = 1

    real = train[FEATURES + [TARGET]].copy()
    real["is_synthetic"] = 0
    return pd.concat([real, synthetic], ignore_index=True)


def ctgan_metadata(df):
    """CTGAN'a hangi sütunun kategorik, hangisinin sayısal olduğunu söyler."""
    from sdv.metadata import Metadata

    metadata = Metadata.detect_from_dataframes({"cats": df}, infer_keys=None)
    for col in DISCRETE_FEATURES + [TARGET, "dob_month", "intake_month",
                                    "intake_year", "intake_number"]:
        metadata.update_column(col, sdtype="categorical")
    for col in ["age_days", "intake_hour", "days_since_prev", "prev_stay_days",
                "litter_size", "occupancy", "intakes_7d", "loc_prev_count"]:
        metadata.update_column(col, sdtype="numerical")
    return metadata


# ------------------------------------------------------------ kalite ölçümü

def match_class_mix(real, reference, random_state=42):
    """Gerçek satırlardan, `reference` ile aynı sınıf karışımına sahip bir örneklem.

    Sentetik azınlık satırlarının çoğu Died sınıfından, gerçek azınlık
    satırlarının çoğu ise Euthanasia ve RTO'dan. Doğrudan karşılaştırırsak
    "sentetik veri kötü" değil "sınıf karışımı farklı" sonucunu ölçeriz.
    Bu yüzden gerçek veriden her sınıf için sentetikteki kadar satır
    (gerekirse tekrarlı) çekip öyle karşılaştırıyoruz.
    """
    parts = []
    for cls, n in reference[TARGET].value_counts().items():
        pool = real[real[TARGET] == cls]
        parts.append(pool.sample(n, replace=len(pool) < n, random_state=random_state))
    return pd.concat(parts, ignore_index=True)


def _as_category(series):
    """Kategoriyi metne çevirir. Sayısal sütunlarda 1 ile 1.0 aynı kategori sayılsın diye
    önce ondalıklıya çevrilir."""
    if pd.api.types.is_numeric_dtype(series):
        series = series.astype(float)
    return series.astype(str)


def fidelity_table(real, synthetic):
    """Sütun bazında gerçek ve sentetik dağılımların farkı. Hepsinde küçük iyi.

    Sayısal sütunlar:
      KS istatistiği: iki birikimli dağılım arasındaki en büyük dikey fark (0-1).
      Wasserstein: bir dağılımı diğerine çevirmek için gereken ortalama
      "taşıma" miktarı. Sütunlar karşılaştırılabilsin diye gerçek verinin
      standart sapmasına bölünür.
    Kategorik sütunlar:
      TVD (Total Variation Distance): kategori oranları arasındaki farkların
      toplamının yarısı (0-1). 0 = oranlar birebir aynı.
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
    """Karışık veri için ilişki matrisi. Değerler 0 (ilişki yok) ile 1 arasında.

    Kategorik sütunlarda Pearson korelasyonu anlamsız ("Stray" ile "tabby"
    arasında sayısal bir sıra yok). Bu yüzden sütun türüne göre:
      sayısal - sayısal:     |Pearson korelasyonu|
      kategorik - kategorik: Cramér's V
      kategorik - sayısal:   correlation ratio (eta)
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
