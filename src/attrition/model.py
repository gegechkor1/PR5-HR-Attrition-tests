"""Модель: логистическая регрессия — лучшая модель из ПР4."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .config import MODEL_C, RANDOM_STATE
from .preprocessing import build_preprocessor


def build_model(X_train, C=MODEL_C, random_state=RANDOM_STATE):
    """Пайплайн «предобработка + логистическая регрессия»."""
    return Pipeline([
        ("prep", build_preprocessor(X_train)),
        ("model", LogisticRegression(C=C, class_weight="balanced", max_iter=5000,
                                     random_state=random_state)),
    ])


def train_model(X_train, y_train, **params):
    """Обучает модель на обучающей выборке."""
    return build_model(X_train, **params).fit(X_train, y_train)


def predict(model, X):
    """Метки классов: 0 — останется, 1 — уволится."""
    return model.predict(X)


def predict_risk(model, X):
    """Вероятность увольнения."""
    return model.predict_proba(X)[:, 1]
