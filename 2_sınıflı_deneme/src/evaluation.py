"""Metrikler ve tahmin dosyaları. Bütün modeller aynı şekilde ölçülsün diye.

Her model test tahminlerini `save_predictions` ile kaydediyor, 06 da grafikleri
çizerken `load_predictions` ile okuyor.

Dosya: models/preds/{model_adı}.csv
    building_id, y_true, y_pred, score_Low, score_Medium, score_High

`score_*` kolonları modelin her sınıf için verdiği skor. Olasılık veren
modellerde olasılık, Perceptron'da decision_function değeri.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, roc_auc_score,
)

from src.preprocessing import CLASSES, ID_COLUMN

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = ROOT / "models" / "preds"

# Sınıf sırası (src/preprocessing.py'den). Skor kolonları ve grafikler hep bu sırada.
SCORE_COLUMNS = [f"score_{c}" for c in CLASSES]


def one_vs_rest_auc(y_true, scores):
    """Her sınıf için "bu sınıf mı değil mi" diye ROC-AUC ve PR-AUC, sonra ortalaması.

    `scores` kolonları CLASSES sırasında olmalı. sklearn'in hazır fonksiyonu
    olasılık istiyor, Perceptron'un skorları olasılık değil. O yüzden sınıf
    sınıf hesaplıyoruz, sonuç aynı (macro one-vs-rest AUC).
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    roc, pr = [], []
    for i, cls in enumerate(CLASSES):
        is_cls = (y_true == cls).astype(int)
        if is_cls.sum() == 0:
            continue
        roc.append(roc_auc_score(is_cls, scores[:, i]))
        pr.append(average_precision_score(is_cls, scores[:, i]))
    return float(np.mean(roc)), float(np.mean(pr))


def evaluate(y_true, y_pred, scores, model_classes):
    """Dört metrik (macro-F1, weighted-F1, ROC-AUC, PR-AUC) ve accuracy.

    model_classes: skor kolonlarının sınıf sırası. Model için `model.classes_`
    (alfabetik), kayıtlı dosya için `CLASSES`. Zorunlu tuttuk, çünkü sıra
    yanlış olursa AUC hata vermeden yanlış çıkıyor.
    """
    roc_auc, pr_auc = one_vs_rest_auc(y_true, align_scores(scores, model_classes))
    return {
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "accuracy": accuracy_score(y_true, y_pred),
    }


def per_class_f1(y_true, y_pred):
    """Her sınıfın F1 skoru."""
    scores = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return pd.Series(scores, index=CLASSES, name="f1")


def align_scores(scores, model_classes):
    """Skor kolonlarını modelin sırasından CLASSES sırasına çevirir."""
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:  # iki sınıfta Perceptron tek kolon veriyor
        scores = np.column_stack([-scores, scores])
    order = [list(model_classes).index(c) for c in CLASSES]
    return scores[:, order]


def save_predictions(name, ids, y_true, y_pred, scores, model_classes):
    """Test tahminlerini models/preds/{name}.csv dosyasına yazar."""
    scores = align_scores(scores, model_classes)
    preds = pd.DataFrame({
        ID_COLUMN: np.asarray(ids),
        "y_true": np.asarray(y_true),
        "y_pred": np.asarray(y_pred),
    })
    preds[SCORE_COLUMNS] = scores
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS_DIR / f"{name}.csv"
    preds.to_csv(path, index=False)
    return path


def load_predictions(name):
    """Kayıtlı tahminleri okur, kolonlar eksik mi diye bakar."""
    path = PREDICTIONS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} yok: bu modelin tahminleri henüz kaydedilmemiş.")
    preds = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = {ID_COLUMN, "y_true", "y_pred", *SCORE_COLUMNS} - set(preds.columns)
    if missing:
        raise ValueError(f"{path.name} dosyasında eksik kolonlar var: {sorted(missing)}")
    return preds
