"""Bütün modellerin ortak kullandığı metrikler ve tahmin dosyası formatı.

Her model test tahminlerini `save_predictions` ile kaydeder. 06'daki grafikler
(ROC/PR eğrileri, confusion matrix) bu dosyaları `load_predictions` ile okur.
Böylece hangi modelin hangi kodla eğitildiğinden bağımsız olarak hepsi aynı
şekilde değerlendirilir.

Tahmin dosyası: models/preds/{model_adı}.csv
    animal_id, y_true, y_pred, score_Adoption, score_Transfer, ...

`score_*` kolonları her sınıf için modelin skorudur. predict_proba olan
modellerde olasılık, Perceptron gibi olmayanlarda decision_function değeridir.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, roc_auc_score,
)

from src.preprocessing import ID_COLUMN

ROOT = Path(__file__).resolve().parents[1]
PREDICTIONS_DIR = ROOT / "models" / "preds"

# Sınıfların sabit sırası. Skor kolonları ve grafikler hep bu sırayı kullanır.
CLASSES = ["Adoption", "Transfer", "Return to Owner", "Euthanasia", "Died", "Other"]
SCORE_COLUMNS = [f"score_{c}" for c in CLASSES]


def one_vs_rest_auc(y_true, scores):
    """Her sınıf için "bu sınıf mı, değil mi" ROC-AUC ve PR-AUC; sonra ortalama.

    `scores` kolonları CLASSES sırasında olmalı.
    sklearn'in çok sınıflı roc_auc_score'u olasılık ister (satır toplamı 1).
    Perceptron'un skorları olasılık olmadığı için hesabı sınıf sınıf yapıyoruz.
    Bu, macro ortalamalı one-vs-rest AUC ile aynı şey.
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
    """Ana metrikler: macro-F1 ve PR-AUC. Accuracy sadece bilgi amaçlı.

    model_classes: skor kolonlarının sınıf sırası. Modelden geliyorsa
    `model.classes_` (sklearn alfabetik sıralar), kaydedilmiş tahmin
    dosyasından geliyorsa `CLASSES`. Zorunlu, çünkü yanlış sırayla AUC
    hata vermeden yanlış çıkar.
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
    """Her sınıfın F1 skoru, CLASSES sırasıyla."""
    scores = f1_score(y_true, y_pred, labels=CLASSES, average=None, zero_division=0)
    return pd.Series(scores, index=CLASSES, name="f1")


def align_scores(scores, model_classes):
    """Modelin sınıf sırasını (model.classes_) CLASSES sırasına çevirir."""
    scores = np.asarray(scores, dtype=float)
    order = [list(model_classes).index(c) for c in CLASSES]
    return scores[:, order]


def save_predictions(name, ids, y_true, y_pred, scores, model_classes):
    """Test tahminlerini ortak formatta models/preds/{name}.csv olarak kaydeder."""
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
    """Kaydedilmiş tahminleri okur ve formatı kontrol eder."""
    path = PREDICTIONS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path.name} yok: bu modelin tahminleri henüz kaydedilmemiş.")
    preds = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = {ID_COLUMN, "y_true", "y_pred", *SCORE_COLUMNS} - set(preds.columns)
    if missing:
        raise ValueError(f"{path.name} dosyasında eksik kolonlar var: {sorted(missing)}")
    return preds
