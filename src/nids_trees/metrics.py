"""Métriques adaptées aux données déséquilibrées.

L'accuracy seule est trompeuse quand une classe domine ; on rapporte donc
systématiquement macro-F1, balanced accuracy et rappel par classe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def summary(y_true, y_pred) -> dict[str, float]:
    """Métriques globales."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def per_class(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Précision / rappel / F1 / support par classe."""
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    return pd.DataFrame({"precision": p, "recall": r, "f1": f, "support": s}, index=labels)


def binary_rates(y_true_bin, y_pred_bin) -> dict[str, float]:
    """Taux de détection (rappel attaque) et taux de fausses alarmes."""
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    return {
        "detection_rate": tp / (tp + fn) if tp + fn else np.nan,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else np.nan,
        "missed_attack_rate": fn / (tp + fn) if tp + fn else np.nan,
    }


def norm_confusion(y_true, y_pred, labels: list[str]) -> pd.DataFrame:
    """Matrice de confusion normalisée par ligne (= rappel sur la diagonale)."""
    cm = confusion_matrix(y_true, y_pred, labels=labels).astype(float)
    cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    return pd.DataFrame(cm, index=labels, columns=labels)
