"""Notebook'ların ortak kullandığı sütun listeleri ve ön işleme araçları."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

ID_COLUMN = "animal_id"
TARGET = "outcome"

CATEGORICAL_FEATURES = [
    "intake_type", "intake_condition", "intake_weekday", "age_group",
    "sex", "intact_at_intake",
    "breed1", "breed2", "color1", "color2", "coat_pattern", "found_area",
    "prev_outcome",
]
NUMERIC_FEATURES = [
    "age_days", "dob_month", "intake_year", "intake_month", "intake_hour",
    "intake_number", "is_weekend", "is_mix", "is_domestic", "has_owner_name",
    # barınak geçmişi ve bağlam (01, bölüm 3)
    "days_since_prev", "prev_stay_days", "litter_size", "occupancy",
    "intakes_7d", "loc_prev_count",
]
FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# Nadir kategorilerin toplandığı sütunlar
RARE_GROUP_COLUMNS = [
    "intake_condition", "breed1", "breed2", "color1", "color2", "coat_pattern",
]

# Aynı ham sütundan türetilmiş özellikler. Ham bilgi kaybolunca hepsi birlikte
# eksik olur, bu yüzden MICE'ta birbirlerini tahmin etmek için kullanılmazlar.
SOURCE_GROUPS = {
    "breed": ["breed1", "breed2", "is_mix", "is_domestic"],
    "color": ["color1", "color2", "coat_pattern"],
    "sex": ["sex", "intact_at_intake"],
    "age": ["age_days", "dob_month"],
    "location": ["found_area", "litter_size", "loc_prev_count"],
}

AGE_BINS = [-1, 180, 2 * 365, 10 * 365, np.inf]
AGE_LABELS = ["kitten", "young", "adult", "senior"]


def age_to_group(age_days):
    """Gün cinsinden yaşı 01'deki yaş gruplarına çevirir."""
    return pd.cut(age_days, bins=AGE_BINS, labels=AGE_LABELS).astype(object)


def find_rare_categories(train, columns, min_count=30):
    """Train setinde `min_count`'tan az görülen kategorileri sütun bazında bulur."""
    rare = {}
    for col in columns:
        counts = train[col].value_counts()
        rare[col] = counts[counts < min_count].index.tolist()
    return rare


def group_rare_categories(df, rare):
    """Nadir kategorileri "Other" olarak değiştirir. NaN'lara dokunmaz."""
    df = df.copy()
    for col, values in rare.items():
        df.loc[df[col].isin(values), col] = "Other"
    return df


class MixedTypeImputer(BaseEstimator, TransformerMixin):
    """Kategorik ve sayısal sütunları birlikte dolduran imputer.

    method:
        "simple": sayısal sütunlara medyan, kategoriklere mod (en sık değer)
        "knn":    en benzer `n_neighbors` kediye bakarak doldurur (KNNImputer)
        "mice":   her eksik sütunu diğer sütunlardan tahmin eden modellerle,
                  `max_iter` tur boyunca sırayla doldurur

    Ortak kurallar:
    - Her şey sadece fit'e verilen veriden (train) öğrenilir.
    - Yaş çok çarpık olduğu için logaritmik ölçekte doldurulur. Gün
      cinsinden 3 yavru ve 2 yetişkin komşunun ortalaması anlamsız bir
      "orta yaş" verir. Aynı adresten gelen kedi sayısı da öyle.
    - `age_group` doldurulmaz, doldurulmuş yaştan yeniden hesaplanır.
    """

    LOG_COLUMNS = ["age_days", "loc_prev_count"]
    BINARY_COLUMNS = ["is_mix", "is_domestic"]

    def __init__(self, method="knn", n_neighbors=5, max_iter=5, random_state=42):
        self.method = method
        self.n_neighbors = n_neighbors
        self.max_iter = max_iter
        self.random_state = random_state

    # ------------------------------------------------------------ ortak
    @staticmethod
    def _columns():
        cat_cols = [c for c in CATEGORICAL_FEATURES if c != "age_group"]
        return cat_cols, NUMERIC_FEATURES

    def _log_numeric(self, X):
        numeric = X[NUMERIC_FEATURES].astype(float)
        for col in self.LOG_COLUMNS:
            numeric[col] = np.log1p(numeric[col])
        return numeric

    def fit(self, X, y=None):
        cat_cols, num_cols = self._columns()
        self.fill_values_ = {c: X[c].mode().iloc[0] for c in cat_cols}
        self.fill_values_.update({c: X[c].median() for c in num_cols})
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

        # Doldurulmuş değerleri geçerli aralığa çek
        out["age_days"] = out["age_days"].clip(lower=0)
        out["dob_month"] = out["dob_month"].round().clip(1, 12)
        for col in ["is_mix", "is_domestic"]:
            out[col] = out[col].round().clip(0, 1)
        out["litter_size"] = out["litter_size"].round().clip(lower=1)
        out["loc_prev_count"] = out["loc_prev_count"].round().clip(lower=0)

        # age_group, yaşın kendisinden yeniden hesaplanır
        missing_group = out["age_group"].isna()
        out.loc[missing_group, "age_group"] = age_to_group(out.loc[missing_group, "age_days"])
        return out

    # ------------------------------------------------------------ KNN
    # KNN sayılarla çalışır. Kategorik sütunlar one-hot'a çevrilir:
    # "Stray" -> intake_type=Stray kolonunda 1, diğerlerinde 0. Eksik hücre
    # o sütunun bütün one-hot kolonlarında NaN olur. Doldurulunca her
    # kolonda 5 komşunun ortalaması, yani o kategorinin komşular arasındaki
    # oranı çıkar. En yüksek orana sahip kategori, komşuların en sık değeridir.
    # Sayısal sütunlar 0-1 arasına ölçeklenir, yoksa yaş (0-8000) mesafeyi ezer.

    def _fit_knn(self, X):
        numeric = self._log_numeric(X)
        self.num_min_ = numeric.min()
        self.num_range_ = (numeric.max() - self.num_min_).replace(0, 1)
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors)
        self.knn_.fit(self._onehot(X))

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
        out = X.copy()
        encoded = self._onehot(X)
        filled = pd.DataFrame(self.knn_.transform(encoded), columns=encoded.columns, index=X.index)

        for col in cat_cols:
            missing = X[col].isna()
            if missing.any():
                onehot_cols = [f"{col}={v}" for v in self.categories_[col]]
                best = filled.loc[missing, onehot_cols].to_numpy().argmax(axis=1)
                out.loc[missing, col] = np.array(self.categories_[col], dtype=object)[best]
        for col in num_cols:
            missing = X[col].isna()
            if missing.any():
                values = filled.loc[missing, col] * self.num_range_[col] + self.num_min_[col]
                if col in self.LOG_COLUMNS:
                    values = np.expm1(values)
                out.loc[missing, col] = values
        return out

    # ------------------------------------------------------------ MICE
    # 1. Bütün boşluklar önce basit yöntemle (medyan/mod) geçici doldurulur.
    # 2. Eksik değeri olan her sütun için sırayla bir model eğitilir:
    #    o sütunun dolu olduğu satırlarda, diğer bütün sütunlardan o sütunu
    #    tahmin et. Kategorik ve 0/1 sütunlar için sınıflandırıcı, diğer
    #    sayısal sütunlar için regresyon.
    #    Sonra o sütunun boş hücreleri bu modelin tahminiyle güncellenir.
    #    Tahminde aynı ham sütundan türetilmiş "kardeş" sütunlar kullanılmaz
#    (örneğin breed1 tahmin edilirken is_domestic). Bunlar her zaman birlikte
#    eksik oldukları için birbirlerinin uydurma değerlerinden beslenir ve
#    turlar ilerledikçe hata büyür.
# 3. 2. adım `max_iter` tur tekrarlanır. Her turda tahminler, bir önceki
    #    turda düzelmiş diğer sütunları kullandığı için iyileşir.
    # Model olarak HistGradientBoosting kullanılır: hızlı ve kategorik
    # sütunları doğrudan işleyebiliyor. sklearn'in IterativeImputer'ı sadece
    # regresyon yapabildiği için bu döngüyü kendimiz yazdık.

    def _codes(self, X):
        """Her sütunu sayıya çevirir: kategoriler kod numarasına, yaş log'a."""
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
        # 0/1 sütunlar da sınıflandırıcıyla tahmin edilir; regresyon 0,6 gibi
        # ara değerler üretir ve diğer sütunların tahminini bozar
        if target in cat_cols or target in self.BINARY_COLUMNS:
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

        # Eğitimdeki modelleri aynı sırayla tekrar uygula (yeniden eğitmeden)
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
    """Modele girmeden önceki kodlama ve ölçekleme adımı.

    kind="linear": Perceptron gibi doğrusal modeller için.
        Kategorikler one-hot, sayısallar RobustScaler ile ölçeklenir.
    kind="tree": LightGBM gibi ağaç modelleri için.
        Kategorikler tam sayı koduna çevrilir, ölçekleme yapılmaz.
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
