"""5. Обучение модели и прогнозирование."""

import numpy as np

from attrition.config import TARGET_MAPPING
from attrition.data import clean_data, load_data, split_features_target
from attrition.model import predict, predict_risk, train_model

ALLOWED_CLASSES = set(TARGET_MAPPING.values())     # {0, 1}


def small_train_and_new_objects(valid_csv):
    X, y = split_features_target(clean_data(load_data(valid_csv)))
    # обучаем на первых 90 строках, прогнозируем 10 новых объектов
    return X.iloc[:90], y.iloc[:90], X.iloc[90:]


def test_predicted_labels_are_allowed_classes(valid_csv):
    X_train, y_train, X_new = small_train_and_new_objects(valid_csv)
    model = train_model(X_train, y_train)
    labels = predict(model, X_new)
    assert len(labels) == len(X_new) == 10
    assert set(labels.tolist()) <= ALLOWED_CLASSES


def test_predicted_risk_is_probability(valid_csv):
    X_train, y_train, X_new = small_train_and_new_objects(valid_csv)
    risk = predict_risk(train_model(X_train, y_train), X_new)
    assert np.isfinite(risk).all()
    assert ((risk >= 0) & (risk <= 1)).all()


def test_model_handles_missing_and_unseen_values(valid_csv):
    """Пропуск в числовом признаке и категория, которой не было в обучении, не ломают прогноз."""
    X_train, y_train, X_new = small_train_and_new_objects(valid_csv)
    model = train_model(X_train, y_train)
    X_new = X_new.copy()
    X_new.iloc[0, X_new.columns.get_loc("NumCompaniesWorked")] = np.nan
    X_train_roles = set(X_train["JobRole"])
    unseen = [r for r in ["Human Resources", "Manager", "Research Director"] if r not in X_train_roles]
    if unseen:
        X_new.iloc[1, X_new.columns.get_loc("JobRole")] = unseen[0]
    assert set(predict(model, X_new).tolist()) <= ALLOWED_CLASSES


def test_training_is_reproducible(valid_csv):
    X_train, y_train, X_new = small_train_and_new_objects(valid_csv)
    first = predict_risk(train_model(X_train, y_train), X_new)
    second = predict_risk(train_model(X_train, y_train), X_new)
    assert np.allclose(first, second)
