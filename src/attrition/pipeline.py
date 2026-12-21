"""Полный пайплайн: загрузка -> проверка -> очистка -> разбиение -> обучение -> прогноз -> метрики."""

import pandas as pd

from .config import RANDOM_STATE, TEST_SIZE
from .data import clean_data, load_data, split_data, split_features_target, validate_data
from .metrics import compute_metrics, meets_passport
from .model import predict, train_model


def run_pipeline(path, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Запускает все этапы на файле path. Возвращает модель, тестовую выборку, прогнозы и метрики."""
    df = load_data(path)
    validate_data(df)
    df = clean_data(df)
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size,
                                                  random_state=random_state)
    model = train_model(X_train, y_train, random_state=random_state)
    predictions = pd.Series(predict(model, X_test), index=X_test.index, name="prediction")
    metrics = compute_metrics(y_test, predictions)
    return {
        "model": model,
        "X_test": X_test,
        "y_test": y_test,
        "predictions": predictions,
        "metrics": metrics,
        "meets_passport": meets_passport(metrics),
    }
