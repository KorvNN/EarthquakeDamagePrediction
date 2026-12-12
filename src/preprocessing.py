"""Sütun listeleri, eksik veri doldurma ve kodlama. Bütün notebook'lar buradan alıyor."""
import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import KNNImputer
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

from src.gpu_knn import GpuKNNImputer

ID_COLUMN = "building_id"
TARGET = "damage"
CLASS_NAMES = {1: "Low", 2: "Medium", 3: "Severe"}

# Harflerle kodlanmış sütunlar ve en büyük bölge
CATEGORICAL_FEATURES = [
    "region", "land_surface_condition", "foundation_type", "roof_type",
    "ground_floor_type", "other_floor_type", "position", "plan_configuration",
    "legal_ownership_status",
]
# Binanın duvarlarında hangi malzemeler var (0/1)
SUPERSTRUCTURE_FEATURES = [
    "has_superstructure_adobe_mud", "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag", "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick", "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber", "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered", "has_superstructure_rc_engineered",
    "has_superstructure_other",
]
# Bina oturmak dışında başka bir şey için de kullanılıyor mu (0/1)
SECONDARY_USE_FEATURES = [
    "has_secondary_use", "has_secondary_use_agriculture", "has_secondary_use_hotel",
    "has_secondary_use_rental", "has_secondary_use_institution", "has_secondary_use_school",
    "has_secondary_use_industry", "has_secondary_use_health_post",
    "has_secondary_use_gov_office", "has_secondary_use_use_police", "has_secondary_use_other",
]
BINARY_FEATURES = SUPERSTRUCTURE_FEATURES + SECONDARY_USE_FEATURES

# Daha küçük iki bölge seviyesi. Bunları doğrudan modele vermiyoruz, bölgedeki
# hasar oranlarına (add_area_shares) ve bölgedeki binaların özetine
# (add_area_summaries) çevirip öyle veriyoruz.
GEO_ID_COLUMNS = ["geo_level_2_id", "geo_level_3_id"]
AREA_SHARE_FEATURES = [f"geo{level}_{cls}_share"
                       for level in (2, 3) for cls in ("low", "medium", "severe")]
AREA_SUMMARY_FEATURES = [f"geo{level}_{name}" for level in (2, 3)
                         for name in ("n_buildings", "median_age", "mud_stone_ratio", "rc_ratio")]
# Binanın kendisinden değil, bulunduğu bölgeden gelen feature'lar
AREA_FEATURES = ["region"] + AREA_SHARE_FEATURES + AREA_SUMMARY_FEATURES

SIZE_FEATURES = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage",
                 "count_families"]
NUMERIC_FEATURES = SIZE_FEATURES + BINARY_FEATURES + AREA_SHARE_FEATURES + AREA_SUMMARY_FEATURES
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES
# Bölge feature'ları eklenmeden önceki feature'lar (veri temizleme aşamasında)
BASE_FEATURES = [c for c in FEATURES
                 if c not in AREA_SHARE_FEATURES and c not in AREA_SUMMARY_FEATURES]

# Bu sütunlarda az görülen kategorileri "Other" altında topluyoruz
RARE_GROUP_COLUMNS = [
    "foundation_type", "ground_floor_type", "other_floor_type", "position",
    "plan_configuration", "legal_ownership_status",
]

# Veriye boşluk eklerken aynı satırda birlikte boşalttığımız sütunlar. MICE'ta
# birini doldururken grubun diğer sütunlarını kullanmıyoruz.
SOURCE_GROUPS = {
    "superstructure": SUPERSTRUCTURE_FEATURES,
    "floors": ["count_floors_pre_eq", "height_percentage"],
    "structure": ["foundation_type", "roof_type", "ground_floor_type", "other_floor_type"],
    "plan": ["area_percentage", "plan_configuration", "position"],
    "age": ["age"],
}


def find_rare_categories(train, columns, min_count=30):
    """Train'de `min_count`'tan az geçen kategorileri bulur."""
    rare = {}
    for col in columns:
        counts = train[col].value_counts()
        rare[col] = counts[counts < min_count].index.tolist()
    return rare


def group_rare_categories(df, rare):
    """Az geçen kategorileri "Other" yapar. Boş hücrelere dokunmaz."""
    df = df.copy()
    for col, values in rare.items():
        df.loc[df[col].isin(values), col] = "Other"
    return df


def _class_shares(reference, keys, column, smoothing):
    """`keys`'teki her bölge için `reference`'taki binaların hasar oranlarını verir."""
    classes = sorted(CLASS_NAMES.values())
    overall = reference[TARGET].value_counts(normalize=True)
    counts = pd.crosstab(reference[column], reference[TARGET]).reindex(columns=classes, fill_value=0)
    n = counts.sum(axis=1)
    result = {}
    for cls in classes:
        share = (counts[cls] + smoothing * overall[cls]) / (n + smoothing)
        result[cls] = keys.map(share).fillna(overall[cls]).to_numpy()
    return result


def add_area_shares(train, test, reference=None, smoothing=20, random_state=42):
    """İki bölge seviyesi için her binaya bölgesindeki hasar oranlarını ekler.

    Örneğin geo3_severe_share, binanın bulunduğu 3. seviye bölgede binaların
    yüzde kaçının ağır hasar aldığını söylüyor. Oranları train'deki binalarla
    varsa `reference`'taki ek binalardan hesaplıyoruz. Verinin tamamıyla
    çalışırken ek bina yok, `reference` boş kalıyor. Bölgede ne kadar çok bina görürsek oran o kadar
    doğru çıkıyor.

    Az binası olan bölgelerin oranını genel orana doğru çekiyoruz: bölgeye
    genel oranda `smoothing` tane hayali bina ekliyoruz gibi düşünülebilir.
    Böylece 2 binalık bir bölgede %100 gibi uç değerler çıkmıyor.

    Train'deki bir binanın oranına kendi hasar notu karışmamalı, yoksa model
    cevabı feature'ın içinde görür. O yüzden train'i 5 parçaya bölüyoruz, her
    parçanın oranlarını diğer 4 parça ve `reference`'tan hesaplıyoruz. Test
    binalarının oranları train'in tamamı ve `reference`'tan geliyor, test
    binalarının hasar notu hiçbir yerde kullanılmıyor.
    """
    train, test = train.copy(), test.copy()
    for level, column in zip((2, 3), GEO_ID_COLUMNS):
        names = {cls: f"geo{level}_{cls.lower()}_share" for cls in sorted(CLASS_NAMES.values())}
        for name in names.values():
            train[name] = 0.0
        folds = KFold(5, shuffle=True, random_state=random_state)
        for other_idx, own_idx in folds.split(train):
            pool = pd.concat([train.iloc[other_idx], reference])
            shares = _class_shares(pool, train[column].iloc[own_idx], column, smoothing)
            for cls, name in names.items():
                train.iloc[own_idx, train.columns.get_loc(name)] = shares[cls]
        shares = _class_shares(pd.concat([train, reference]), test[column], column, smoothing)
        for cls, name in names.items():
            test[name] = shares[cls]
    return train, test


def add_area_summaries(train, test, reference=None):
    """Her binaya bulunduğu bölgedeki binaların özetini ekler.

    İki bölge seviyesi için dört bilgi: bölgede kaç bina var, binaların medyan
    yaşı, yüzde kaçında çamur harçlı taş duvar var ve yüzde kaçı betonarme.
    Bunlar bölgenin yapı stoğunu anlatıyor. Hasar notunu kullanmadıkları için
    data leakage riski yok. Train ve `reference`'taki binalardan hesaplıyoruz.
    Boş hücreleri hesaba katmıyoruz.
    """
    pool = pd.concat([train, reference])
    pool = pool.assign(rc=pool["has_superstructure_rc_engineered"].fillna(0)
                       + pool["has_superstructure_rc_non_engineered"].fillna(0))
    train, test = train.copy(), test.copy()
    for level, column in zip((2, 3), GEO_ID_COLUMNS):
        summary = pool.groupby(column).agg(
            n_buildings=(column, "size"),
            median_age=("age", "median"),
            mud_stone_ratio=("has_superstructure_mud_mortar_stone", "mean"),
            rc_ratio=("rc", "mean"),
        )
        overall = {"n_buildings": 1, "median_age": pool["age"].median(),
                   "mud_stone_ratio": pool["has_superstructure_mud_mortar_stone"].mean(),
                   "rc_ratio": pool["rc"].mean()}
        for name in summary.columns:
            for df in (train, test):
                df[f"geo{level}_{name}"] = df[column].map(summary[name]).fillna(overall[name])
    return train, test


class MixedTypeImputer(BaseEstimator, TransformerMixin):
    """Boş hücreleri doldurur. Kategorik ve sayısal sütunlarla birlikte çalışır.

    method:
        "simple": sayılarda medyan, kategorilerde en sık değer
        "knn":    en çok benzeyen 5 binanın değerine bakar
        "mice":   her boş sütunu diğer sütunlardan tahmin eder, bunu birkaç tur tekrarlar

    Her şeyi sadece train'den öğreniyor. Yaş ve alan sağa çarpık olduğu için
    bunları log ölçeğinde dolduruyoruz.
    """

    LOG_COLUMNS = ["age", "area_percentage"]

    def __init__(self, method="knn", n_neighbors=5, max_iter=5, random_state=42):
        self.method = method
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.random_state = random_state

    # ------------------------------------------------------------ ortak
    def _log_numeric(self, X):
        numeric = X[NUMERIC_FEATURES].astype(float)
        for col in self.LOG_COLUMNS:
            numeric[col] = np.log1p(numeric[col])
        return numeric

    def fit(self, X, y=None):
        self.fill_values_ = {c: X[c].mode().iloc[0] for c in CATEGORICAL_FEATURES}
        self.fill_values_.update({c: X[c].median() for c in NUMERIC_FEATURES})
        self.categories_ = {c: sorted(X[c].dropna().unique()) for c in CATEGORICAL_FEATURES}

        if self.method == "simple":
            pass
        elif self.method == "knn":
            self._fit_knn(X)
        elif self.method == "mice":
            self._fit_mice(X)
        else:
            raise ValueError(f"Bilinmeyen yöntem: {self.method}")
        return self

    def transform(self, X):
        if self.method == "simple":
            out = X.copy()
            for col, value in self.fill_values_.items():
                out[col] = out[col].fillna(value)
        elif self.method == "knn":
            out = self._transform_knn(X)
        else:
            out = self._transform_mice(X)

        # Doldurulan değerler bazen aralık dışına taşıyor ya da küsuratlı
        # çıkıyor, veridekiyle aynı biçime getiriyoruz. Yaş veride 5'er yıl
        # aralıklarla tutuluyor.
        out["age"] = (out["age"].clip(lower=0) / 5).round() * 5
        out["count_floors_pre_eq"] = out["count_floors_pre_eq"].round().clip(1, 9)
        out["height_percentage"] = out["height_percentage"].round().clip(lower=2)
        out["area_percentage"] = out["area_percentage"].round().clip(lower=1)
        out["count_families"] = out["count_families"].round().clip(lower=0)
        for col in BINARY_FEATURES:
            out[col] = out[col].round().clip(0, 1)
        return out

    # ------------------------------------------------------------ KNN
    # KNN sadece sayılarla çalışıyor, o yüzden kategorileri one-hot yapıyoruz.
    # Boş hücre, o sütunun bütün one-hot kolonlarında NaN oluyor. KNN bunları
    # 5 komşunun ortalamasıyla dolduruyor; en yüksek çıkan kolon, komşular
    # arasında en sık görülen kategori oluyor.
    # Sayıları 0-1 arasına çekiyoruz, yoksa yaş (0-200) mesafeyi tek başına belirliyor.

    def _fit_knn(self, X):
        numeric = self._log_numeric(X)
        self.num_min_ = numeric.min()
        self.num_range_ = (numeric.max() - self.num_min_).replace(0, 1)
        # Ekran kartı varsa aynı hesabı orada yapıyoruz, çok daha hızlı
        if torch.cuda.is_available():
            self.knn_ = GpuKNNImputer(n_neighbors=self.n_neighbors)
        else:
            self.knn_ = KNNImputer(n_neighbors=self.n_neighbors)
        self.knn_.fit(self._onehot(X))

    def _onehot(self, X):
        blocks = {}
        for col in CATEGORICAL_FEATURES:
            missing = X[col].isna().to_numpy()
            for value in self.categories_[col]:
                block = (X[col] == value).to_numpy(dtype=float, copy=True)
                block[missing] = np.nan
                blocks[f"{col}={value}"] = block
        numeric = self._log_numeric(X)
        for col in NUMERIC_FEATURES:
            blocks[col] = ((numeric[col] - self.num_min_[col]) / self.num_range_[col]).to_numpy()
        return pd.DataFrame(blocks, index=X.index)

    def _transform_knn(self, X):
        out = X.copy()
        encoded = self._onehot(X)
        filled = pd.DataFrame(self.knn_.transform(encoded), columns=encoded.columns, index=X.index)

        for col in CATEGORICAL_FEATURES:
            missing = X[col].isna()
            if missing.any():
                onehot_cols = [f"{col}={v}" for v in self.categories_[col]]
                best = filled.loc[missing, onehot_cols].to_numpy().argmax(axis=1)
                out.loc[missing, col] = np.array(self.categories_[col], dtype=object)[best]
        for col in NUMERIC_FEATURES:
            missing = X[col].isna()
            if missing.any():
                values = filled.loc[missing, col] * self.num_range_[col] + self.num_min_[col]
                if col in self.LOG_COLUMNS:
                    values = np.expm1(values)
                out.loc[missing, col] = values
        return out

    # ------------------------------------------------------------ MICE
    # 1. Önce bütün boşlukları medyan / en sık değerle geçici olarak dolduruyoruz.
    # 2. Boşluğu olan her sütun için bir model eğitiyoruz: sütunun dolu olduğu
    #    satırlarda, diğer sütunlara bakıp bu sütunu tahmin et. Sonra boş
    #    hücrelere modelin tahminini yazıyoruz. Kategori ve 0/1 sütunlarda
    #    sınıflandırıcı, diğer sayılarda regresyon kullanıyoruz.
    #    Aynı satırda birlikte boşalttığımız sütunları kullanmıyoruz (çatı
    #    tipini doldururken temel tipi gibi): onlar da aynı satırda boş, sadece
    #    birbirlerinin uydurma değerini kopyalarlar.
    # 3. 2. adımı `max_iter` tur tekrarlıyoruz. Her turda diğer sütunlar biraz
    #    daha düzelmiş olduğu için tahminler de iyileşiyor.
    # Model HistGradientBoosting: hızlı ve kategorileri doğrudan alıyor.
    # sklearn'in IterativeImputer'ı kategori tahmin edemediği için döngüyü
    # kendimiz yazdık.

    def _codes(self, X):
        """Her şeyi sayıya çevirir: kategoriler numaraya, yaş ve alan log'a."""
        matrix = self._log_numeric(X)[NUMERIC_FEATURES]
        for col in CATEGORICAL_FEATURES:
            codes = pd.Categorical(X[col], categories=self.categories_[col]).codes
            matrix[col] = np.where(codes >= 0, codes, np.nan)
        return matrix[CATEGORICAL_FEATURES + NUMERIC_FEATURES]

    def _initial_fill(self, matrix):
        start = {}
        for col in CATEGORICAL_FEATURES:
            start[col] = self.categories_[col].index(self.fill_values_[col])
        for col in NUMERIC_FEATURES:
            value = self.fill_values_[col]
            start[col] = np.log1p(value) if col in self.LOG_COLUMNS else value
        return matrix.fillna(start)

    def _make_model(self, target, predictors):
        is_cat = [p in CATEGORICAL_FEATURES for p in predictors]
        params = dict(max_iter=50, categorical_features=is_cat,
                      early_stopping=False, random_state=self.random_state)
        # 0/1 sütunları da sınıflandırıcıyla tahmin ediyoruz, regresyon 0,6 gibi
        # ara değerler veriyor
        if target in CATEGORICAL_FEATURES or target in BINARY_FEATURES:
            return HistGradientBoostingClassifier(**params)
        return HistGradientBoostingRegressor(**params)

    @staticmethod
    def _predictors(col, columns):
        siblings = {col}
        for group in SOURCE_GROUPS.values():
            if col in group:
                siblings.update(group)
        return [c for c in columns if c not in siblings]

    def _fit_mice(self, X):
        matrix = self._codes(X)
        missing = matrix.isna()
        matrix = self._initial_fill(matrix)

        self.mice_columns_ = [c for c in matrix.columns if missing[c].any()]
        self.mice_steps_ = []
        for _ in range(self.max_iter):
            for col in self.mice_columns_:
                predictors = self._predictors(col, matrix.columns)
                observed = ~missing[col]
                model = self._make_model(col, predictors)
                model.fit(matrix.loc[observed, predictors], matrix.loc[observed, col])
                matrix.loc[missing[col], col] = model.predict(matrix.loc[missing[col], predictors])
                self.mice_steps_.append((col, predictors, model))

    def _transform_mice(self, X):
        matrix = self._codes(X)
        missing = matrix.isna()
        matrix = self._initial_fill(matrix)

        # Train'de eğittiğimiz modelleri aynı sırayla uyguluyoruz, yeniden eğitmiyoruz
        for col, predictors, model in self.mice_steps_:
            if missing[col].any():
                matrix.loc[missing[col], col] = model.predict(matrix.loc[missing[col], predictors])

        out = X.copy()
        for col in CATEGORICAL_FEATURES:
            fill = X[col].isna()
            if fill.any():
                codes = matrix.loc[fill, col].astype(int).to_numpy()
                out.loc[fill, col] = np.array(self.categories_[col], dtype=object)[codes]
        for col in NUMERIC_FEATURES:
            fill = X[col].isna()
            if fill.any():
                values = matrix.loc[fill, col]
                if col in self.LOG_COLUMNS:
                    values = np.expm1(values)
                out.loc[fill, col] = values
        return out


def build_model_preprocessor(kind):
    """Modele girmeden önce kodlama ve ölçekleme.

    "linear" (Perceptron): kategoriler one-hot, sayılar RobustScaler.
    "tree" (ağaç modeller): kategoriler numaraya çevrilir, ölçekleme yok.
    """
    if kind == "linear":
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             CATEGORICAL_FEATURES),
            ("num", RobustScaler(), NUMERIC_FEATURES),
        ])
    if kind == "tree":
        return ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ])
    raise ValueError(f"Bilinmeyen tür: {kind}")
