"""Метрики качества (выбор обоснован в ПР4) и критерий успеха из паспорта (ПР1)."""

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

MIN_RECALL = 0.70
MIN_PRECISION = 0.35


def compute_metrics(y_true, y_pred):
    """Метрики для положительного класса «уволился» (1)."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def meets_passport(metrics, min_recall=MIN_RECALL, min_precision=MIN_PRECISION):
    """Критерий паспорта: recall >= 0,70 и precision >= 0,35."""
    return metrics["recall"] >= min_recall and metrics["precision"] >= min_precision
