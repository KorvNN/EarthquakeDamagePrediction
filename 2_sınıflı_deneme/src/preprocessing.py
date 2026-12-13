"""Sütun listeleri, bölge kodlama, eksik veri doldurma ve kodlama. Bütün notebook'lar buradan alıyor."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

ID_COLUMN = "building_id"
TARGET = "damage_grade"
CLASSES = ["Low", "Medium+High"]

LETTER_FEATURES = [
    "land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
    "other_floor_type", "position", "plan_configuration", "legal_ownership_status",
]
SUPERSTRUCTURE = [
    "has_superstructure_adobe_mud", "has_superstructure_mud_mortar_stone",
    "has_superstructure_stone_flag", "has_superstructure_cement_mortar_stone",
    "has_superstructure_mud_mortar_brick", "has_superstructure_cement_mortar_brick",
    "has_superstructure_timber", "has_superstructure_bamboo",
    "has_superstructure_rc_non_engineered", "has_superstructure_rc_engineered",
    "has_superstructure_other",
]
SECONDARY_USE = [
    "has_secondary_use", "has_secondary_use_agriculture", "has_secondary_use_hotel",
    "has_secondary_use_rental", "has_secondary_use_institution", "has_secondary_use_school",
    "has_secondary_use_industry", "has_secondary_use_health_post", "has_secondary_use_gov_office",
    "has_secondary_use_use_police", "has_secondary_use_other",
]
MUD_BASED = ["has_superstructure_adobe_mud", "has_superstructure_mud_mortar_stone",
             "has_superstructure_mud_mortar_brick"]
REINFORCED_CONCRETE = ["has_superstructure_rc_non_engineered", "has_superstructure_rc_engineered"]

# 01'de türetilenler. Doldurulmuyor, doldurulan sütunlardan yeniden hesaplanıyor.
DERIVED_FEATURES = ["n_superstructure", "is_mud_based", "is_rc", "height_per_floor"]

# Bölge kodları: geo_level_1 (31 bölge) kategorik kalıyor. Alt seviyeler (1.414 ve
# 11.595 değer) 02'de "bölgedeki hasar oranları"na çevriliyor.
REGION_LEVELS = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
REGION_FEATURES = [f"{level[:-3]}_{name}_share" for level in REGION_LEVELS[1:] for name in ("low", "high")]

CATEGORICAL_FEATURES = LETTER_FEATURES + ["geo_level_1_id"]
BINARY_FEATURES = SUPERSTRUCTURE + SECONDARY_USE + ["is_mud_based", "is_rc"]
NUMERIC_FEATURES = (
    ["age", "area_percentage", "height_percentage", "count_floors_pre_eq", "count_families",
     "n_superstructure", "height_per_floor"]
    + BINARY_FEATURES
    + REGION_FEATURES
)
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Bu sütunlarda az görülen kategorileri "Other" altında topluyoruz
RARE_GROUP_COLUMNS = LETTER_FEATURES

# 01'de birlikte boşalttığımız sütunlar. MICE'ta birini doldururken diğerlerini
# kullanmıyoruz (onlar da aynı satırda boş).
SOURCE_GROUPS = {
    "structure": ["foundation_type", "roof_type", "ground_floor_type", "other_floor_type"],
    "material": SUPERSTRUCTURE,
    "size": ["area_percentage", "height_percentage"],
    "plan": ["position", "plan_configuration"],
}


def add_derived_features(df):
    """01'deki türetilmiş özellikleri yeniden hesaplar."""
    df = df.copy()
    df["n_superstructure"] = df[SUPERSTRUCTURE].sum(axis=1, min_count=len(SUPERSTRUCTURE))
    df["is_mud_based"] = df[MUD_BASED].max(axis=1, skipna=False)
    df["is_rc"] = df[REINFORCED_CONCRETE].max(axis=1, skipna=False)
    df["height_per_floor"] = df["height_percentage"] / df["count_floors_pre_eq"]
    return df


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


# ---------------------------------------------------------------- bölge kodlama
def _region_shares(source, target_rows, smoothing):
    """`source`'taki binalardan her bölgenin Low ve High oranını hesaplar,
    `target_rows`'a yazar. Hiyerarşik: geo_level_2'nin oranı geo_level_1'inkine,
    geo_level_3'ünki geo_level_2'ninkine doğru çekilir. Az binası olan bölge
    üst bölgesinin oranına yakın, çok binası olan kendi oranına yakın kalır.
    """
    result = pd.DataFrame(index=target_rows.index)
    for name, cls in (("low", "Low"), ("high", "High")):
        is_cls = (source[TARGET] == cls).astype(float)
        prior = pd.Series(is_cls.mean(), index=target_rows.index)   # en üstte: bütün train'in oranı
        for level in REGION_LEVELS:
            stats = is_cls.groupby(source[level]).agg(["size", "sum"])
            n = target_rows[level].map(stats["size"]).fillna(0)
            k = target_rows[level].map(stats["sum"]).fillna(0)
            share = (k + smoothing * prior) / (n + smoothing)
            if level != REGION_LEVELS[0]:
                result[f"{level[:-3]}_{name}_share"] = share
            prior = share                                              # bir alt seviyenin önceli
    return result[REGION_FEATURES]


def add_region_features(train, test, n_splits=5, smoothing=20, random_state=42):
    """Bölge kodlarını hasar oranlarına çevirir. Sadece train'in hedefini kullanır.

    Train binaları için oranlar out-of-fold hesaplanıyor: train 5 parçaya
    bölünüyor, her parçanın oranları diğer 4 parçadan geliyor. Böylece bir
    binanın kendi hasarı, kendi özelliğine karışmıyor. Test binaları için
    oranlar train'in tamamından hesaplanıyor.
    """
    train_shares = pd.DataFrame(index=train.index, columns=REGION_FEATURES, dtype=float)
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    for fit_idx, apply_idx in folds.split(train):
        shares = _region_shares(train.iloc[fit_idx], train.iloc[apply_idx], smoothing)
        train_shares.iloc[apply_idx] = shares.to_numpy()
    test_shares = _region_shares(train, test, smoothing)
    train = pd.concat([train.drop(columns=REGION_FEATURES, errors="ignore"), train_shares], axis=1)
    test = pd.concat([test.drop(columns=REGION_FEATURES, errors="ignore"), test_shares], axis=1)
    return train, test


# ---------------------------------------------------------------- doldurma
class MixedTypeImputer(BaseEstimator, TransformerMixin):
    """Boş hücreleri doldurur. Kategorik ve sayısal sütunlarla birlikte çalışır.

    method:
        "simple": sayılarda medyan, kategorilerde ve evet/hayır sütunlarında en sık değer
        "knn":    en çok benzeyen 5 binanın (hiç boşluğu olmayan train binaları arasından) değerine bakar
        "mice":   her boş sütunu diğer sütunlardan tahmin eder, bunu birkaç tur tekrarlar

    Her şeyi sadece train'den öğreniyor. Yaşı, alanı ve yüksekliği log ölçeğinde
    dolduruyoruz (çarpık dağılımlar). Türetilmiş 4 sütunu doldurmuyoruz,
    doldurulan sütunlardan yeniden hesaplıyoruz.
    """

    LOG_COLUMNS = ["age", "area_percentage", "height_percentage"]

    def __init__(self, method="knn", n_neighbors=5, max_iter=5, random_state=42):
        self.method = method
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.random_state = random_state

    # ------------------------------------------------------------ ortak
    @staticmethod
    def _columns():
        cat_cols = list(CATEGORICAL_FEATURES)
        num_cols = [c for c in NUMERIC_FEATURES if c not in DERIVED_FEATURES]
        return cat_cols, num_cols

    @staticmethod
    def _is_binary(col):
        return col in BINARY_FEATURES

    def _log_numeric(self, X):
        _, num_cols = self._columns()
        numeric = X[num_cols].astype(float)
        for col in self.LOG_COLUMNS:
            numeric[col] = np.log1p(numeric[col])
        return numeric

    def fit(self, X, y=None):
        cat_cols, num_cols = self._columns()
        self.fill_values_ = {c: X[c].mode().iloc[0] for c in cat_cols}
        self.fill_values_.update({c: (X[c].mode().iloc[0] if self._is_binary(c) else X[c].median())
                                  for c in num_cols})
        self.categories_ = {c: sorted(X[c].dropna().unique()) for c in cat_cols}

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

        # Doldurulan değerler bazen aralık dışına taşıyor ya da kesirli çıkıyor, düzeltiyoruz
        out["age"] = (out["age"].clip(lower=0) / 5).round() * 5          # yaşlar 5'in katı
        out["area_percentage"] = out["area_percentage"].round().clip(lower=1)
        out["height_percentage"] = out["height_percentage"].round().clip(lower=1)
        for col in BINARY_FEATURES:
            if col in out and col not in DERIVED_FEATURES:
                out[col] = out[col].round().clip(0, 1)

        # Türetilmiş özellikleri doldurulmuş sütunlardan yeniden hesapla
        return add_derived_features(out)

    # ------------------------------------------------------------ KNN
    # KNN sadece sayılarla çalışıyor, o yüzden kategorileri one-hot yapıyoruz.
    # Sayıları 0-1 arasına çekiyoruz, yoksa yaş (0-995) mesafeyi tek başına belirliyor.
    #
    # Komşu havuzu: train'de hiç boş hücresi olmayan binalar. Boş hücresi olan
    # bir bina için mesafe, o binanın DOLU sütunlarıyla hesaplanıyor; en yakın
    # 5 komşunun değerleri boş hücreye yazılıyor (sayıda ortalama, kategoride
    # komşular arasında en sık görülen değer).
    #
    # Hız için aynı sütunları boş olan binaları birlikte işliyoruz (boşluk deseni).
    # sklearn'in KNNImputer'ı her sütun için komşuları ayrı ayrı arıyor; 80 bin
    # binada test setini doldurmak bile 3 dakikadan uzun sürüyordu.

    def _fit_knn(self, X):
        numeric = self._log_numeric(X)
        self.num_min_ = numeric.min()
        self.num_range_ = (numeric.max() - self.num_min_).replace(0, 1)
        encoded = self._onehot(X)
        self.knn_columns_ = encoded.columns
        self.donors_ = encoded[encoded.notna().all(axis=1)].to_numpy()

    def _onehot(self, X):
        cat_cols, num_cols = self._columns()
        blocks = {}
        for col in cat_cols:
            missing = X[col].isna().to_numpy()
            for value in self.categories_[col]:
                block = (X[col] == value).to_numpy(dtype=float, copy=True)
                block[missing] = np.nan
                blocks[f"{col}={value}"] = block
        numeric = self._log_numeric(X)
        for col in num_cols:
            blocks[col] = ((numeric[col] - self.num_min_[col]) / self.num_range_[col]).to_numpy()
        return pd.DataFrame(blocks, index=X.index)

    def _transform_knn(self, X):
        cat_cols, num_cols = self._columns()
        encoded = self._onehot(X)
        values = encoded.to_numpy()
        missing = np.isnan(values)

        patterns, which = np.unique(missing, axis=0, return_inverse=True)
        for k, pattern in enumerate(patterns):
            if not pattern.any():
                continue                                    # boşluğu olmayan binalar
            rows = np.flatnonzero(which.ravel() == k)
            observed = ~pattern
            finder = NearestNeighbors(n_neighbors=self.n_neighbors).fit(self.donors_[:, observed])
            _, neighbours = finder.kneighbors(values[np.ix_(rows, observed)])
            # komşuların boş sütunlardaki değerlerinin ortalaması
            values[np.ix_(rows, pattern)] = self.donors_[:, pattern][neighbours].mean(axis=1)

        filled = pd.DataFrame(values, columns=self.knn_columns_, index=X.index)
        out = X.copy()
        for col in cat_cols:
            fill = X[col].isna()
            if fill.any():
                onehot_cols = [f"{col}={v}" for v in self.categories_[col]]
                best = filled.loc[fill, onehot_cols].to_numpy().argmax(axis=1)
                out.loc[fill, col] = np.array(self.categories_[col], dtype=object)[best]
        for col in num_cols:
            fill = X[col].isna()
            if fill.any():
                restored = filled.loc[fill, col] * self.num_range_[col] + self.num_min_[col]
                if col in self.LOG_COLUMNS:
                    restored = np.expm1(restored)
                out.loc[fill, col] = restored
        return out

    # ------------------------------------------------------------ MICE
    # 1. Önce bütün boşlukları medyan / en sık değerle geçici olarak dolduruyoruz.
    # 2. Boşluğu olan her sütun için bir model eğitiyoruz: sütunun dolu olduğu
    #    satırlarda, diğer sütunlara bakıp bu sütunu tahmin et. Sonra boş
    #    hücrelere modelin tahminini yazıyoruz. Kategori ve evet/hayır sütunlarında
    #    sınıflandırıcı, diğer sayılarda regresyon kullanıyoruz.
    #    Aynı gruptan boşalttığımız sütunları kullanmıyoruz (roof_type'ı doldururken
    #    foundation_type gibi): onlar da aynı satırda boş, sadece birbirlerinin
    #    uydurma değerini kopyalarlar.
    # 3. 2. adımı `max_iter` tur tekrarlıyoruz.
    # Model HistGradientBoosting: hızlı ve kategorileri doğrudan alıyor.
    # sklearn'in IterativeImputer'ı kategori tahmin edemediği için döngüyü
    # kendimiz yazdık.

    def _codes(self, X):
        """Her şeyi sayıya çevirir: kategoriler numaraya, çarpık sütunlar log'a."""
        cat_cols, num_cols = self._columns()
        matrix = self._log_numeric(X)[num_cols]
        for col in cat_cols:
            codes = pd.Categorical(X[col], categories=self.categories_[col]).codes
            matrix[col] = np.where(codes >= 0, codes, np.nan)
        return matrix[cat_cols + num_cols]

    def _initial_fill(self, matrix):
        cat_cols, num_cols = self._columns()
        start = {}
        for col in cat_cols:
            start[col] = self.categories_[col].index(self.fill_values_[col])
        for col in num_cols:
            value = self.fill_values_[col]
            start[col] = np.log1p(value) if col in self.LOG_COLUMNS else value
        return matrix.fillna(start)

    def _make_model(self, target, predictors):
        cat_cols, _ = self._columns()
        is_cat = [p in cat_cols for p in predictors]
        params = dict(max_iter=50, categorical_features=is_cat,
                      early_stopping=False, random_state=self.random_state)
        # Evet/hayır sütunlarını da sınıflandırıcıyla tahmin ediyoruz, regresyon 0,6 gibi
        # ara değerler veriyor
        if target in cat_cols or self._is_binary(target):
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
        cat_cols, num_cols = self._columns()
        matrix = self._codes(X)
        missing = matrix.isna()
        matrix = self._initial_fill(matrix)

        # Train'de eğittiğimiz modelleri aynı sırayla uyguluyoruz, yeniden eğitmiyoruz
        for col, predictors, model in self.mice_steps_:
            if missing[col].any():
                matrix.loc[missing[col], col] = model.predict(matrix.loc[missing[col], predictors])

        out = X.copy()
        for col in cat_cols:
            fill = X[col].isna()
            if fill.any():
                codes = matrix.loc[fill, col].astype(int).to_numpy()
                out.loc[fill, col] = np.array(self.categories_[col], dtype=object)[codes]
        for col in num_cols:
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
